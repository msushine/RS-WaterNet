"""需显式选择 precheck / benchmark / fit。预检和测速均使用独立的临时训练权重。"""
import argparse
import json
from math import isfinite
from pathlib import Path

import torch

from .artifacts import environment, run_dir, save_state, write_json
from .curriculum import Curriculum, initialize_model, validate_schedule
from .data import DEFAULT_INDEX, ROOT, fingerprint, read_index
from .model import RSWaterNet
from .precheck import print_results, readback
from .training import Trainer, seed_all, selection, updates_per_epoch, validate


def check_config(cfg):
    if (any(type(cfg[k]) is not int or cfg[k]<1 for k in ("batch_size","accumulate"))
            or cfg["batch_size"]*cfg["accumulate"] != 4):
        raise ValueError("本方案要求 batch_size × accumulate = 4")
    if cfg["benchmark_steps"] < 1:
        raise ValueError("测速步数应为正")
    for s,limit in zip("ABC",(15,15,40)):
        if not isfinite(cfg["lr"][s]) or cfg["lr"][s]<=0:
            raise ValueError(f"{s} 的学习率必须为有限正数")
        if not 1 <= cfg["epochs"][s] <= limit:
            raise ValueError(f"{s} 轮次应在 1 到 {limit} 之间")
    if torch.device(cfg["device"]).type=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 不可用，请检查解释器或在配置中选择 cpu")


def fit(trainer,data,cfg,folder,state):
    model = trainer.model
    if state:
        if "stage_updates" not in state or state["config"]!=cfg or state["index_sha256"]!=fingerprint(DEFAULT_INDEX):
            raise ValueError("旧版检查点或续训配置、数据索引已改变，请使用新运行名重新开始")
        if state["status"]!="running":
            raise ValueError("该运行已正常结束或未过阶段门槛，详情见 status.json")
        model.load_state_dict(state["model"])
        trainer.opt.load_state_dict(state["optimizer"])
        trainer.scaler.load_state_dict(state["scaler"])
        stage,epoch,streak,stale,best = (state[k] for k in ("stage","epoch","streak","stale","best"))
        stage_updates = state["stage_updates"]
    else:
        stage,epoch,streak,stale,best = "A",1,0,0,None
        stage_updates = 0
    start = "断点续训" if state else f"新模型 {cfg['fit_plan']['initialization']} 初始化"
    print(f"正式训练 v3 | {start} | {len(data['train'])} 张训练图，每张 2 个编号，"
          f"每轮 {updates_per_epoch(data)} 步 | {len(data['val'])} 张验证图，每张 3 个编号",flush=True)
    print(f"结果目录  {folder}",flush=True)
    while True:
        print(f"开始 {stage} 第 {epoch}/{cfg['epochs'][stage]} 轮，本阶段已更新 {stage_updates} 步",flush=True)
        # Only uncommitted current epoch logs are replaced on restart.
        log = folder / f"steps-{stage}-{epoch:02}.jsonl"
        val_log = folder / f"validation-{stage}-{epoch:02}.jsonl"
        log.write_text("",encoding="utf-8")
        val_log.write_text("",encoding="utf-8")
        train = trainer.epoch(data,stage,epoch,log,start_updates=stage_updates)
        stage_updates = train["stage_updates"]
        ready = train["eligible"]
        val = validate(model,data,stage,cfg,folder,epoch)
        score = selection(stage,val)
        # 过渡尚未完成的验证结果记录在日志中，不参与 B/C 模型选择或早停。
        candidate = stage=="A" or ready
        improved = candidate and (best is None or score>best)
        if improved:
            best,stale = score,0
            save_state(folder/f"best-{stage}.pt",dict(model=model.state_dict(),stage=stage,
                       epoch=epoch,metrics=val,config=cfg,diagnostic=(stage=="C" and score[0]==0)))
        elif candidate:
            stale += 1
        row = dict(stage=stage,epoch=epoch,train=train,val=val,improved=improved)
        write_json(folder/f"metrics-{stage}-{epoch:02}.json",row)
        kind = "浮点" if stage=="A" else "PNG"
        report = (f"{stage} 第{epoch}轮验证 | 强度 {val['strength']:g} | BER {val['ber']:.2%} | "
                  f"{kind} 编号恢复率 {val['recovery']:.2%} | PSNR {val['psnr']:.2f} dB | SSIM {val['ssim']:.4f}")
        if stage=="C":
            report += f" | JPEG 70 恢复率 {val['jpeg70']:.2%}"
        print(report,flush=True)
        if stage=="A":
            streak = streak+1 if ready and val["ber"]<=.05 else 0
            print(f"A 训练窗口{'达标' if ready else '未达标'}，连续通过训练和验证 {streak}/2 轮",flush=True)
        elif stage=="B":
            minimum = cfg["fit_plan"]["transition_steps"]+cfg["fit_plan"]["final_steps"]
            print(f"B 已更新 {stage_updates} 步，至少 {minimum} 步且 PNG 编号恢复率需达到 95%",flush=True)
        passed = (stage=="A" and streak>=2) or (stage=="B" and ready and val["recovery"]>=.95)
        status = "running"
        if passed:
            stage,epoch,streak,stale,best = ("B" if stage=="A" else "C"),1,0,0,None
            stage_updates = 0
        elif stage=="C" and (stale>=cfg["patience"] or epoch>=cfg["epochs"][stage]):
            status = "selected" if best and best[0] else "diagnostic_only"
        elif epoch>=cfg["epochs"][stage]:
            status = f"stopped_at_{stage}"
        else:
            epoch += 1
        progress = dict(status=status,stage=stage,epoch=epoch,stage_updates=stage_updates,
                        streak=streak,stale=stale,best=best)
        save_state(folder/"last.pt",dict(**progress,model=model.state_dict(),config=cfg,
                   optimizer=trainer.opt.state_dict(),scaler=trainer.scaler.state_dict(),
                   index_sha256=fingerprint(DEFAULT_INDEX)))
        write_json(folder/"status.json",progress)
        if status!="running":
            reason = {"selected":"已选出达标的 best-C.pt",
                      "diagnostic_only":"C 阶段未选出合格模型，结果仅供诊断"}.get(
                          status, f"{stage} 阶段达到轮次上限，未通过转段条件")
            print(f"{status}  {reason}，详见 {folder/'status.json'}",flush=True)
            break


def load_config(path, mode, schedule_path=None):
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    check_config(cfg)
    if mode == "precheck":
        schedule_path = schedule_path or ROOT/"configs/precheck.json"
        plan = json.loads(schedule_path.read_text(encoding="utf-8-sig"))
        cfg["precheck_plan"] = plan
        cfg["precheck_steps"] = Curriculum(plan,cfg["strength"]).limit
    else:
        plan = json.loads((ROOT/"configs/fit.json").read_text(encoding="utf-8-sig"))
        plan.update(start_lr=cfg["lr"]["A"],final_lr=cfg["lr"]["B"])
        validate_schedule(plan,cfg["strength"],formal=True)
        cfg["fit_plan"] = plan
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["precheck","benchmark","fit"])
    p.add_argument("--name",required=True,help="runs 下的新目录名；续训时指定原目录名")
    p.add_argument("--config",type=Path,default=ROOT/"configs/train.json")
    p.add_argument("--schedule",type=Path,help="仅供 precheck 使用，默认 configs/precheck.json")
    p.add_argument("--resume",action="store_true",help="从 fit 上一轮完成处恢复")
    args = p.parse_args()
    if args.schedule and args.mode != "precheck":
        p.error("--schedule 只用于预检")
    cfg = load_config(args.config, args.mode, args.schedule)
    data = read_index()
    state = None
    if args.resume:
        if args.mode!="fit" or Path(args.name).name!=args.name or args.name in (".",".."):
            p.error("--resume 只用于已有 fit 运行名")
        folder = ROOT/"runs"/args.name
        if not (folder/"last.pt").is_file():
            p.error("该目录没有 last.pt。请确认运行名，若第一轮尚未完成，请换新名称从头开始")
        state = torch.load(folder/"last.pt",map_location="cpu",weights_only=True)
    else:
        try:
            folder = run_dir(args.name)
        except FileExistsError:
            p.error("运行目录已存在，请使用新名称。有 last.pt 的中断实验可用原配置加 --resume 续训")
    write_json(folder/("resume-environment.json" if state else "environment.json"),environment())
    if state is None:
        write_json(folder/"config.json",cfg)
    seed_all(cfg["seed"])
    model = RSWaterNet()
    if state is None:
        initialize_model(model,cfg["precheck_plan" if args.mode=="precheck" else "fit_plan"])
    trainer = Trainer(model,cfg)
    if args.mode=="fit":
        fit(trainer,data,cfg,folder,state)
        return
    is_pre = args.mode=="precheck"
    stage = "precheck" if is_pre else "C"
    steps = cfg["precheck_steps" if is_pre else "benchmark_steps"]
    if is_pre:
        plan = cfg["precheck_plan"]
        print(f"预检 v3 | 初始权重 {plan['initialization']} | 最多 {steps} 步 | 16 张训练图，每张图反复换编号",flush=True)
        print(f"先做浮点读码，至少 {plan['warmup_min']} 步，连续 {plan['windows_to_pass']} 个 "
              f"{plan['window']} 步窗口 BER ≤ {plan['max_ber']:.0%} 后进入回写。"
              f"最终按强度 {cfg['strength']:g} 另测 48 份 PNG。",flush=True)
    # 测速直接测 C 阶段稳定后的完整损失，避免只测到画质权重的过渡期。
    offset = 0 if is_pre else cfg["fit_plan"]["robust_ramp_steps"]
    stats = trainer.epoch(data,stage,0,folder/"steps.jsonl",steps=steps,start_updates=offset)
    if is_pre:
        write_json(folder/"training.json",stats)
        save_state(folder/"precheck.pt",dict(model=trainer.model.state_dict(),config=cfg,
                                            stage=stage,diagnostic=True))
        if stats["schedule_status"] == "warmup_not_met":
            print("预热未达标，不继续提高难度。接下来只做目标强度下的诊断回读。",flush=True)
        print("已保存预检权重，正在逐份写入并回读 PNG…",flush=True)
        stats.update(readback(trainer.model,data,cfg,folder))
    else:
        stats["approx_C_seconds_per_train_epoch"] = stats["ms_step"]*updates_per_epoch(data)/1000
    write_json(folder/"summary.json",stats)
    if is_pre:
        print_results(stats)
        print(f"详细结果  {folder/'summary.json'}")
    else:
        print(stats)


if __name__=="__main__":
    main()
