"""训练步骤与每轮验证。导入本模块不训练。"""
from collections import Counter, deque
from pathlib import Path
import random
import tempfile
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from .artifacts import append
from .curriculum import Curriculum, FitSchedule, PHASE_NAMES, gradient_stats
from .data import TrainImages, draw, load_rgb, messages, pixels, reserved, tensor
from .engine import predict, synchronize
from .metrics import loss_terms, psnr, ssim
from .model import area
from .noise import NoiseLayer, jpeg_rgb, sample_noise
from .precheck import precheck_batches, probe_plan


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def updates_per_epoch(data):
    return (len(data["train"])+1)//2


def fit_ids(data, cfg, stage, epoch):
    """重建同一随机流的位置，跳过前序轮次的编号，便于按整轮恢复。"""
    seed = cfg["seed"]
    used = reserved(data).union(*probe_plan(data,seed).values())
    rng = random.Random(f"fit/messages/{seed}")
    # 每阶段预留其最大轮数的编号。即使提前转段，也不会和先前轮次重叠。
    previous = sum(cfg["epochs"][s] for s in "ABC" if s < stage) + max(0,epoch-1)
    skip = previous * 2 * len(data["train"])
    while True:
        uid = draw(rng,used)
        used.add(uid)
        if skip:
            skip -= 1
        else:
            yield uid


def batches(data, cfg, stage, epoch, steps=None):
    if stage == "precheck":
        yield from precheck_batches(data, cfg, steps)
        return
    # Per-epoch streams also allow exact re-creation of message/order after restart.
    seed = cfg["seed"] + {"A":10000,"B":20000,"C":30000}[stage] + epoch
    stream = fit_ids(data,cfg,stage,epoch)
    names = [r["file"] for r in data["train"]]
    random.Random(seed).shuffle(names)
    batch = cfg["batch_size"]
    # 每次读取两张不同原图，每图两份。第 475 张单独组成最后一次更新。
    loader = DataLoader(TrainImages(data,names),batch_size=2,shuffle=False,
                        num_workers=cfg["workers"],pin_memory=cfg["device"].startswith("cuda"),
                        generator=torch.Generator().manual_seed(seed))
    done = 0
    while True:
        for j, images in enumerate(loader):
            files = [name for name in names[2*j:2*j+len(images)] for _ in range(2)]
            ids = [next(stream) for _ in files]
            copies = images.repeat_interleave(2,dim=0)
            for i in range(0,len(files),batch):
                end = min(i+batch,len(files))
                yield copies[i:end],ids[i:end],files[i:end],(end-i)/len(files),end==len(files)
            done += 1
            if steps and done >= steps:
                return
        if steps is None:
            return


class Trainer:
    def __init__(self, model, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg["device"])
        self.amp = self.device.type=="cuda" and cfg["amp"]
        self.model = model.to(self.device)
        self.noise = NoiseLayer().to(self.device)
        self.opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"]["A"],
                                     weight_decay=cfg["weight_decay"])
        self.scaler = torch.amp.GradScaler("cuda",enabled=self.amp)

    def epoch(self, data, stage, epoch, log, steps=None, *, start_updates=0):
        self.model.train()
        if stage == "precheck":
            schedule = Curriculum(self.cfg["precheck_plan"],self.cfg["strength"])
            steps = schedule.limit
        else:
            schedule = FitSchedule(self.cfg,stage,start_updates)
        expected = steps if steps is not None else updates_per_epoch(data)
        seed_all(self.cfg["seed"]+1000*ord(stage[0])+epoch)
        rng = random.Random(self.cfg["seed"]+epoch+5000)
        it = batches(data,self.cfg,stage,epoch,steps)
        self.opt.zero_grad(set_to_none=True)
        seen = updates = 0
        totals = np.zeros(5)
        recent = deque(maxlen=schedule.plan["window"])
        step_sum = np.zeros(5)
        branches = Counter()
        start_step = True
        previous_phase = None
        if self.device.type=="cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        synchronize(self.device)
        start = time.perf_counter()
        for images,ids,names,fraction,update in it:
            if start_step:
                settings = schedule.current()
                if settings.phase != previous_phase:
                    recent.clear()
                    previous_phase = settings.phase
                for g in self.opt.param_groups:
                    g["lr"] = settings.lr
                # 两个累积小批使用同一噪声分支，真实 JPEG 整步只更新解码器。
                branch,param = sample_noise(rng) if stage=="C" else ("clean",0)
                branches[branch] += 1
            start_step = update
            detail = dict(phase=settings.phase,strength=settings.strength,
                          quantization=settings.quantization,mse_weight=settings.mse_weight,
                          ssim_weight=settings.ssim_weight,decoder_only=branch=="jpeg")
            x = images.to(self.device,non_blocking=True).float().div_(255)
            bits = messages(ids,self.device)
            if settings.small:
                x = area(x)
            # Real JPEG: no encoder gradients, including no image-only AdamW step.
            with torch.set_grad_enabled(branch!="jpeg"), torch.autocast(self.device.type,enabled=self.amp):
                marked = settings.embed(self.model,x,bits)
            observed = self.noise(marked,branch,param)
            with torch.autocast(self.device.type,enabled=self.amp):
                logits = self.model.decoder(observed)
            objective,msg,mse,structural = loss_terms(logits,bits,x,marked,stage,
                                                       settings=settings,decoder_only=branch=="jpeg")
            if not torch.isfinite(objective):
                raise FloatingPointError(f"出现非有限损失 {stage} {epoch} {names}")
            self.scaler.scale(objective*fraction).backward()
            if update:
                self.scaler.unscale_(self.opt)
                detail.update(gradient_stats(self.model,schedule.plan["max_grad_norm"]))
                prev_scale = self.scaler.get_scale()
                if not self.amp and not np.isfinite(detail["grad_total"]):
                    raise FloatingPointError(f"梯度溢出 {stage} {epoch}")
                self.scaler.step(self.opt)
                self.scaler.update()
                detail["amp_skipped"] = self.scaler.get_scale() < prev_scale
                self.opt.zero_grad(set_to_none=True)
                updates += 1
            ber = ((logits.detach()>=0)!=bits.bool()).float().mean()
            vals = torch.stack([objective,msg,mse,structural,ber]).detach().cpu().tolist()
            seen += len(ids)
            totals += len(ids)*np.asarray(vals)
            step_sum += fraction*np.asarray(vals)
            if update:
                recent.append(step_sum)
                schedule.advance(float(step_sum[4]), detail["amp_skipped"])
                step_sum = np.zeros(5)
            if stage != "precheck":
                detail["stage_updates"] = schedule.completed
            append(log,dict(stage=stage,epoch=epoch,step=updates if update else updates+1,
                            update=update,files=names,ids=ids,noise=branch,param=param,
                            loss=vals[0],bce=vals[1],mse=vals[2],ssim_loss=vals[3],ber=vals[4],
                            lr=self.opt.param_groups[0]["lr"],scale=self.scaler.get_scale(),**detail))
            changed = settings.phase != schedule.phase
            finished = schedule.status != "running"
            if update and (updates==1 or updates%recent.maxlen==0 or updates==expected or changed or finished):
                avg = np.mean(recent, axis=0)
                title = PHASE_NAMES[settings.phase]
                if stage != "precheck":
                    title = f"{stage} 第{epoch}轮 {title} 阶段已更新={schedule.completed}"
                extra = (f" 强度={settings.strength:.1f} 取整={settings.quantization:.0%}"
                         f" 画质权重={settings.mse_weight:.1f} 消息梯度={detail['grad_message']:.2e}")
                if stage == "C":
                    if branch=="jpeg":
                        extra = f" 强度={settings.strength:g} 真实 JPEG {param}，本步只训练解码器"
                    else:
                        extra += f" SSIM权重={settings.ssim_weight:.3f} 噪声={branch}"
                print(f"{title} step={updates} 最近{len(recent)}步 loss={avg[0]:.6f} "
                      f"BER={avg[4]:.2%}  累计 BER={totals[4]/seen:.2%}{extra}",flush=True)
            if finished:
                break
            if changed:
                print(f"进入阶段：{PHASE_NAMES[schedule.phase]}",flush=True)
        synchronize(self.device)
        elapsed = time.perf_counter()-start
        peak = torch.cuda.max_memory_allocated(self.device)/2**20 if self.device.type=="cuda" else None
        avg = np.mean(recent, axis=0)
        return dict(steps=updates,samples=seen,seconds=elapsed,ms_step=1000*elapsed/updates,
                    peak_allocated_MiB=peak,loss=float(totals[0]/seen),ber=float(totals[4]/seen),
                    recent_steps=len(recent),recent_loss=float(avg[0]),recent_ber=float(avg[4]),
                    branches=dict(branches), **schedule.summary())


@torch.inference_mode()
def validate(model, data, stage, cfg, folder, epoch):
    """A uses unquantized 256px. B and C always read PNG bytes back from disk."""
    model.eval()
    device = torch.device(cfg["device"])
    strength = cfg["fit_plan"]["start_strength"] if stage=="A" else cfg["strength"]
    correct = errors = q70 = count = 0
    qualities = []
    log = folder / f"validation-{stage}-{epoch:02}.jsonl"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for n,rec in enumerate(data["val"],1):
            rgb = load_rgb(Path(data["root"])/rec["file"])
            for offset in range(0,3,cfg["batch_size"]):
                ids = rec["ids"][offset:offset+cfg["batch_size"]]
                x = tensor(rgb,device)[None].expand(len(ids),-1,-1,-1)
                bits = messages(ids,device)
                marked = model.embed(x,bits,strength,stage_a=stage=="A")
                jpeg_scores = None
                if stage=="A":
                    ref = area(x)
                else:
                    ref = x
                    restored = []
                    for img in pixels(marked):
                        path = Path(tmp)/"sample.png"
                        Image.fromarray(img).save(path,compress_level=1)
                        restored.append(load_rgb(path))
                    marked = torch.stack([tensor(a,device) for a in restored])
                    if stage=="C":
                        noisy = torch.stack([tensor(jpeg_rgb(a,70,Path(tmp)/"q70.jpg"),device) for a in restored])
                        jpeg_scores = model.decoder(noisy).cpu().numpy()
                pq = torch.stack([psnr(ref,marked),ssim(ref,marked)],1).cpu().tolist()
                qualities.extend(pq)
                outputs = model.decoder(marked).cpu().numpy()
                for idx,(uid,gt,scores) in enumerate(zip(ids,bits.cpu().numpy(),outputs)):
                    pred = predict(scores)
                    bad = int((gt!=pred.bits).sum())
                    errors += bad
                    correct += int(pred.identifier==uid)
                    count += 1
                    row = dict(file=rec["file"],id=uid,errors=bad,recovered=pred.identifier,
                               scores=scores.tolist(),psnr=pq[idx][0],ssim=pq[idx][1])
                    if jpeg_scores is not None:
                        jp = predict(jpeg_scores[idx])
                        q70 += int(jp.identifier==uid)
                        row.update(jpeg70=jp.identifier,jpeg70_scores=jp.scores.tolist())
                    append(log,row)
            if n%25 == 0 or n==len(data["val"]):
                print(f"{stage} 第{epoch}轮 验证 {n}/{len(data['val'])} 张，已回读 {count} 份",flush=True)
    avg = np.mean(qualities,axis=0)
    return dict(count=count,strength=strength,ber=errors/(count*63),recovery=correct/count,
                jpeg70=q70/count if stage=="C" else None,psnr=float(avg[0]),ssim=float(avg[1]))


def selection(stage, val):
    if stage=="A":
        return (-val["ber"],)
    if stage=="B":
        return (val["recovery"], -val["ber"])
    met = val["psnr"]>=38 and val["ssim"]>=.98 and val["recovery"]>=.98
    return (int(met),val["jpeg70"] if met else val["recovery"],val["recovery"],-val["ber"])
