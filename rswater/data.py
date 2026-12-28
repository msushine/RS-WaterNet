"""按观测日分组。构建索引只列文件名，训练期间不打开测试图。"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .bch import encode

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX = ROOT / "data" / "split.json"
SOURCE = ROOT / "data" / "images"
VAL = {"0220","0314","0410","0509","0510","0613"}
TEST = {"0115","0328","0520","0620","0711","0712"}
SPLITS = ("train", "val", "test")


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def draw(rng, excluded):
    while True:
        value = f"{rng.getrandbits(36):09X}"
        if value not in excluded:
            return value


def build(root=SOURCE, seed=2026):
    root = Path(root).resolve(strict=True)
    out = dict(schema=1, root=str(root), seed=seed, train=[], val=[], test=[])
    days = {}
    for f in sorted(root.glob("*.png")):
        date = datetime.strptime(f.name.split("_")[0], "%Y%m%d").date()
        if date.year != 2021 or not f.is_file():
            raise ValueError(f"非预期数据文件 {f}")
        tag = date.strftime("%m%d")
        split = "val" if tag in VAL else "test" if tag in TEST else "train"
        days[date] = split
        out[split].append(dict(file=f.name, date=date.isoformat()))
    counts, groups = Counter(days.values()), Counter()
    prev = None
    for day, split in sorted(days.items()):
        if prev is None or (day-prev).days > 1:
            groups[split] += 1
        elif days[prev] != split:
            raise ValueError("连续日期跨集合")
        prev = day
    rng, taken = random.Random(seed), set()
    for split, expected in zip(SPLITS, [(475,28,14),(101,6,5),(101,6,5)]):
        actual = len(out[split]), counts[split], groups[split]
        if actual != expected:
            raise ValueError(f"{split} 图数、天数、组数不符 {actual} != {expected}")
        if split == "train":
            continue
        for rec in out[split]:
            ids = []
            for _ in range(4):
                value = draw(rng, taken)
                taken.add(value)
                ids.append(value)
            rec.update(ids=ids[:3], unknown=ids[3])
    return out


def read_index(path=DEFAULT_INDEX):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if data != build(data["root"], data["seed"]):
        raise ValueError("索引与目录或固定消息不符，请核查数据版本")
    return data


def reserved(data):
    return {v for split in ("val","test") for r in data[split] for v in [*r["ids"],r["unknown"]]}


def load_rgb(path):
    with Image.open(path) as img:
        if img.mode not in ("RGB","RGBA") or img.size != (1024,1024):
            raise ValueError(f"需要 1024×1024 RGB(A) 原图 {path}")
        if img.mode == "RGBA" and img.getextrema()[3] != (255,255):
            raise ValueError(f"发现非不透明图像 {path}")
        return np.array(img.convert("RGB"))


def tensor(rgb, device="cpu"):
    return torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2,0,1).float().div_(255)


def pixels(batch):
    return (batch.detach().float().clamp(0,1)*255 + 0.5).floor().byte().permute(0,2,3,1).cpu().numpy()


class TrainImages(Dataset):
    """只提供 train 子集。消息由主进程逐批抽取，避免多进程重复随机流。"""
    def __init__(self, data, names):
        train = {r["file"] for r in data["train"]}
        if not set(names) <= train:
            raise ValueError("禁止在训练中使用保留集")
        self.root, self.names = Path(data["root"]), names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return torch.from_numpy(load_rgb(self.root / self.names[i])).permute(2,0,1)


def messages(ids, device):
    return torch.from_numpy(np.stack([encode(i) for i in ids])).to(device=device,dtype=torch.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()
    manifest = build(args.root)
    if args.root.resolve() in args.out.resolve().parents:
        parser.error("索引不能写入原始数据目录")
    with args.out.open("x", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2, ensure_ascii=False)
    print({s:len(manifest[s]) for s in SPLITS}, "held-out IDs", len(reserved(manifest)), fingerprint(args.out))
