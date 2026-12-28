"""运行目录、原子写文件和可复现记录。"""
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import PIL
from PIL import features
import torch

from .data import ROOT, DEFAULT_INDEX, fingerprint


def run_dir(name):
    if not name or name in {".",".."} or Path(name).name != name or ":" in name:
        raise ValueError("运行名须为单一文件夹名")
    path = ROOT / "runs" / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def sanitize(obj):
    if isinstance(obj, dict):
        return {str(k):sanitize(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None if math.isnan(obj) else ("inf" if obj>0 else "-inf")
    return obj


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(sanitize(data), indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    os.replace(tmp,path)


def append(path, data):
    with Path(path).open("a",encoding="utf-8") as f:
        f.write(json.dumps(sanitize(data),ensure_ascii=False,allow_nan=False)+"\n")


def save_state(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state,tmp)
    os.replace(tmp,path)


def environment():
    return dict(time=datetime.now().astimezone().isoformat(),python=sys.version,
                torch=str(torch.__version__),cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                numpy=np.__version__,pillow=PIL.__version__,jpeg=features.version("jpg"),
                index_sha256=fingerprint(DEFAULT_INDEX),
                sources={p.name:fingerprint(p) for p in sorted((ROOT/"rswater").glob("*.py"))})
