"""项目自检：不训练、不读取验证/测试图、不生成权重。"""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import torch
from PIL import Image

from .artifacts import environment, write_json
from .bch import GENERATOR, encode
from .data import ROOT, read_index, reserved, tensor, load_rgb, messages, SPLITS
from .engine import Engine
from .metrics import psnr, ssim
from .model import RSWaterNet
from .noise import NoiseLayer


@torch.inference_mode()
def check(device):
    data = read_index()
    ids = ["000000001","012345678","ABCDEF012"]
    assert not reserved(data).intersection(ids)
    name = data["train"][0]["file"]
    raw = load_rgb(Path(data["root"])/name)
    image = tensor(raw,device)[None]
    net = RSWaterNet().eval().to(device)
    params = [sum(p.numel() for p in mod.parameters()) for mod in (net.encoder,net.decoder)]
    assert params == [552931,684647]
    branches = NoiseLayer().to(device)
    shapes = {}
    for adaptive in [False,True]:
        marked, logits = net(image,messages(ids[:1],device),adaptive=adaptive)
        assert marked.shape==image.shape and logits.shape==(1,63)
        assert torch.isfinite(logits).all() and (marked-image).abs().max() <= 8.01/255
    for branch,param in [("clean",0),("jpeg",70),("diffjpeg",70),("gaussian",5),("scale",.75)]:
        sample = branches(marked,branch,param)
        assert sample.isfinite().all() and 0<=sample.min()<=sample.max()<=1
        shapes[branch] = list(sample.shape)
    result = dict(environment=environment(),device=device,scope="no training; training split only",
                  splits={k:len(data[k]) for k in SPLITS},reserved_ids=len(reserved(data)),
                  encoder=params[0],decoder=params[1],forward_shapes=shapes,logits=list(logits.shape),
                  bch_generator=hex(GENERATOR),dct_delta=32,source=name,roundtrip=[])
    engine = Engine("dct",32)
    dest = ROOT/"work"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        for uid in ids:
            marked = engine.embed(raw,uid)
            file = Path(tmp)/"copy.png"
            Image.fromarray(marked).save(file)
            saved = load_rgb(file)
            pred = engine.read(saved)
            observed = tensor(saved,device)[None]
            bits = encode(uid)
            row = dict(id=uid,code="".join(map(str,bits)),result=pred.identifier,
                       bit_errors=int((pred.bits!=bits).sum()),ties=pred.ties,
                       png_exact=np.array_equal(saved,marked),psnr=psnr(image,observed).item(),
                       ssim=ssim(image,observed).item())
            print(row)
            assert row["png_exact"] and pred.identifier==uid
            result["roundtrip"].append(row)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.manual_seed(2026)
    report = check(args.device)
    write_json(ROOT/"work"/"selfcheck.json",report)
    print("PASS",report["splits"],report["encoder"]+report["decoder"],"parameters",args.device)
