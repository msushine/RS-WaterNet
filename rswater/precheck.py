"""预检只用 16 张训练图。每次训练换消息，回读另保留每图 3 个编号。"""
from itertools import combinations
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch

from .artifacts import append, write_json
from .bch import encode
from .data import TrainImages, draw, load_rgb, messages, pixels, reserved, tensor
from .engine import Engine, predict
from .model import quantize


def _fresh(rng, used):
    uid = draw(rng, used)
    used.add(uid)
    return uid


def probe_plan(data, seed):
    """与旧预检选择相同的原图，使用独立随机流生成仅供回读的编号。"""
    names = [r["file"] for r in data["train"]]
    random.Random(seed).shuffle(names)
    if len(set(names[:16])) != 16:
        raise ValueError("预检需要 16 张不同的训练图")
    used = reserved(data)
    rng = random.Random(f"probe/{seed}")
    return {name: [_fresh(rng, used) for _ in range(3)] for name in names[:16]}


def precheck_batches(data, cfg, steps):
    """每次更新两张图，各配两个新编号。低显存模式拆批时保持相同样本序列。"""
    probes = probe_plan(data, cfg["seed"])
    used = reserved(data).union(*probes.values())
    rng = random.Random(f"messages/{cfg['seed']}")
    names = list(probes)
    dataset = TrainImages(data, names)
    cache = {name: dataset[i] for i, name in enumerate(names)}
    batch = cfg["batch_size"]
    if batch * cfg["accumulate"] != 4:
        raise ValueError("预检的有效批量须为 4")
    per_pass = len(names) // 2
    for step in range(steps if steps is not None else per_pass):
        pos = 2 * (step % per_pass)
        if pos == 0:
            rng.shuffle(names)
        pair = [names[pos]] * 2 + [names[pos+1]] * 2
        ids = [_fresh(rng, used) for _ in pair]
        for i in range(0, 4, batch):
            files = pair[i:i+batch]
            images = torch.stack([cache[name] for name in files])
            yield images, ids[i:i+batch], files, batch/4, i+batch == 4


def summarize(rows):
    """逐份检查，并单独统计同一张图能否承载三个不同编号。"""
    groups = {}
    for row in rows:
        groups.setdefault(row["file"], []).append(row)
    if not groups or any(len(g) != 3 or len({r["id"] for r in g}) != 3 for g in groups.values()):
        raise ValueError("每张图必须有三份不同编号的回读记录")
    count = len(rows)
    correct = sum(r["observed"] == r["id"] for r in rows)
    unchanged = sum(r["changed_pixels"] == 0 for r in rows)
    identical = sum(not all(r["distinct_copies"] for r in g) for g in groups.values())
    exact = sum(r["png_exact"] for r in rows)
    good = sum(all(r["observed"] == r["id"] and r["png_exact"] and
                   r["changed_pixels"] > 0 and r["distinct_copies"] for r in g)
               for g in groups.values())
    return dict(
        png_total=count, png_correct=correct, png_unchanged=unchanged,
        distinct_decoded_ids=len({r["observed"] for r in rows if r["observed"] is not None}),
        decode_failures=sum(r["observed"] is None for r in rows),
        png_exact_count=exact, identical_copy_groups=identical,
        png_ber=sum(r["errors"] for r in rows)/(63*count),
        float_ber=sum(r["float_errors"] for r in rows)/(63*count),
        float_correct=sum(r["float_observed"] == r["id"] for r in rows),
        original_matches=sum(r["original_observed"] == r["id"] for r in rows),
        mean_abs_delta_before=sum(r["mean_abs_delta_before"] for r in rows)/count,
        mean_abs_delta_after=sum(r["mean_abs_delta_after"] for r in rows)/count,
        groups_ok=good, groups_total=len(groups), all_passed=good == len(groups),
    )


@torch.inference_mode()
def readback(model, data, cfg, folder):
    """仅给盲解码器输入像素。原图、量化前和磁盘 PNG 分别独立解码。"""
    plan = probe_plan(data, cfg["seed"])
    write_json(folder/"probes.json", plan)
    engine = Engine("v1", cfg["strength"], device=cfg["device"], model=model)
    rows = []
    for number, (name, ids) in enumerate(plan.items()):
        raw = load_rgb(Path(data["root"])/name)
        x = tensor(raw, engine.device)[None]
        original = engine.read(raw).identifier
        copies, group = [], []
        for j, uid in enumerate(ids):
            bits = messages([uid], engine.device)
            floating = model.embed_float(x, bits, engine.strength)
            before = predict(model.decoder(floating)[0].float().cpu().numpy())
            marked = pixels(quantize(floating))[0]
            path = folder/f"sample-{number:02d}-{j+1}-{uid}.png"
            Image.fromarray(marked).save(path, compress_level=1)
            saved = load_rgb(path)
            after = engine.read(saved)
            copies.append(saved)
            expected = encode(uid)
            delta = (floating-x).abs()*255
            group.append(dict(
                file=name, png=path.name, id=uid, observed=after.identifier,
                original_observed=original, float_observed=before.identifier,
                errors=int((after.bits != expected).sum()),
                float_errors=int((before.bits != expected).sum()),
                scores=after.scores.tolist(), png_exact=np.array_equal(marked, saved),
                changed_pixels=int((raw != saved).any(axis=2).sum()),
                mean_abs_delta_before=delta.mean().item(), max_abs_delta_before=delta.max().item(),
                mean_abs_delta_after=float(np.abs(saved.astype(np.int16)-raw).mean()),
                changed_vs_first=int((copies[0] != saved).any(axis=2).sum()),
            ))
        distinct = all(not np.array_equal(a, b) for a,b in combinations(copies, 2))
        for r in group:
            r["distinct_copies"] = distinct
            append(folder/"roundtrip.jsonl", r)
        rows.extend(group)
        if number == 0:
            print("第一张图的三个新编号（写入 → PNG 读回）", flush=True)
            for r in group:
                print(f"  {r['id']} → {r['observed'] or '无法恢复'}，改动 {r['changed_pixels']} 个像素")
    return summarize(rows)


def print_results(stats):
    n = stats["png_total"]
    print(f"预检循环结束，共 {stats['steps']} 步，耗时 {stats['seconds']:.1f} 秒，"
          f"最后 {stats['recent_steps']} 步 BER {stats['recent_ber']:.2%}")
    if "phase_steps" in stats:
        steps = stats["phase_steps"]
        print(f"浮点读码 {steps['message']} 步，回写过渡 {steps['transition']} 步，原尺寸取整 {steps['final']} 步。"
              f"AMP 跳过 {stats['skipped_amp_steps']} 次。回读强度 {stats['evaluation_strength']:g}。")
        if stats["schedule_status"] == "warmup_not_met":
            print("浮点读码未过门槛，以下结果仅用于诊断。")
    print(f"新编号恢复：取整前 {stats['float_correct']}/{n}，PNG 重读 {stats['png_correct']}/{n}")
    print(f"水印平均改动（灰度级）：取整前 {stats['mean_abs_delta_before']:.4f}，"
          f"取整后 {stats['mean_abs_delta_after']:.4f}")
    print(f"PNG 误码率 {stats['png_ber']:.2%}，与原图像素完全相同 {stats['png_unchanged']}/{n} 份")
    print(f"PNG 读出 {stats['distinct_decoded_ids']} 个不同编号，无法译码 {stats['decode_failures']}/{n} 份")
    print(f"同图三份均成功 {stats['groups_ok']}/{stats['groups_total']} 组")
    if stats["all_passed"] and stats.get("schedule_status") == "warmup_not_met":
        print("PNG 回读均正确，但分阶段预检未跑完，请复核训练日志。")
    elif stats["all_passed"]:
        print("预检全部通过。这只说明这 16 张图上的新编号能回读。")
    elif stats["png_exact_count"] != n:
        print("预检未全部通过。PNG 存盘前后像素不一致，请检查读写路径。")
    elif stats["png_unchanged"] == n:
        print("预检失败。所有 PNG 与原图完全相同，取整后没有留下水印。")
    elif stats["identical_copy_groups"]:
        print("预检未全部通过。部分图片换编号后产生了相同的副本。")
    elif stats["distinct_decoded_ids"] == 1 and stats["decode_failures"] == 0:
        print("预检未全部通过。所有副本读出了同一个编号。")
    elif stats["float_correct"] > stats["png_correct"]:
        print("预检未全部通过。取整后恢复数下降，请检查残差大小与量化。")
    else:
        print("预检未全部通过。像素有变化，但新编号未能全部恢复。")
