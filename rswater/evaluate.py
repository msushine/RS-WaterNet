"""验证集扫描、完整对照、配置冻结与独立测试。不会启动训练。"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch

from .artifacts import append, environment, run_dir, write_json
from .bch import encode
from .data import DEFAULT_INDEX, fingerprint, read_index, load_rgb, tensor
from .engine import Engine, timed
from .metrics import psnr, ssim, region_mae
from .noise import CONDITIONS, distort
from .report import summarize, texture_comparison


def experiment_seed(file,uid,condition):
    key = f"2026/{file}/{uid}/{condition}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8],"big")


def query(engine,rgb,rec,uid,kind,condition,registry,tmp):
    seed = experiment_seed(rec["file"],uid,condition)
    image = distort(rgb,condition,seed,tmp/"transfer.jpg")
    pred,ms = timed(engine.device,lambda:engine.read(image))
    direct = f"{int(''.join(map(str,pred.bits[:36])),2):09X}"
    row = dict(file=rec["file"],date=rec["date"],uid=uid,kind=kind,condition=condition,
               seed=seed,decode_ms=ms,ties=pred.ties,direct=direct,
               decoded=pred.identifier,match=pred.identifier if pred.identifier in registry else None,
               corrected=pred.decoded.corrected if pred.decoded else None,
               bit_errors=int((pred.bits!=encode(uid)).sum()) if uid else None)
    return row,dict(scores=pred.scores.tolist(),bits="".join(map(str,pred.bits)))


@torch.inference_mode()
def evaluate(engine, data, split, folder, full=True):
    """通过独立的待检像素调用提取器，正例即便 PNG 自检失败也全部计入。"""
    if split not in ("val","test") or (split=="test" and not full):
        raise ValueError("不允许用测试集调参")
    folder.mkdir(parents=True,exist_ok=False)
    conditions = CONDITIONS if full else ("png","jpeg70")
    registry = {u for r in data[split] for u in r["ids"]}
    assert len(registry)==3*len(data[split])
    assert all(rec["unknown"] not in registry for rec in data[split])
    write_json(folder/"registered.json",sorted(registry))
    rows,images = [],[]
    metric_device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp)
        for i,rec in enumerate(data[split],1):
            source = load_rgb(Path(data["root"])/rec["file"])
            ref = tensor(source,metric_device)[None]
            cases = [("positive",u) for u in rec["ids"]]
            if full:
                cases += [("original",None),("unknown",rec["unknown"])]
            for kind,uid in cases:
                if uid is None:
                    saved = source
                else:
                    marked,ms = timed(engine.device,lambda:engine.embed(source,uid))
                    Image.fromarray(marked).save(tmp/"marked.png",compress_level=1)
                    saved = load_rgb(tmp/"marked.png")
                    if kind=="positive":
                        y = tensor(saved,metric_device)[None]
                        smooth,high = region_mae(ref,y)
                        measured = dict(file=rec["file"],date=rec["date"],uid=uid,encode_ms=ms,
                                        psnr=psnr(ref,y).item(),ssim=ssim(ref,y).item(),
                                        smooth=smooth.item(),textured=high.item())
                        images.append(measured)
                        append(folder/"quality.jsonl",measured)
                for name in conditions:
                    row,raw = query(engine,saved,rec,uid,kind,name,registry,tmp)
                    rows.append(row)
                    append(folder/"queries.jsonl",{**row,**raw})
            if i==1 or i%10==0:
                print(engine.method,engine.strength,split,i,len(data[split]),flush=True)
    report = summarize(rows,images,full)
    assert len(images)==len(registry)
    assert len(rows)==len(data[split])*(5 if full else 3)*len(conditions)
    report.update(method=engine.method,strength=engine.strength,split=split,full=full,
                  weights=engine.version.partition("/")[2],index=fingerprint(DEFAULT_INDEX),
                  queries=len(rows),peak_MiB=torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else None)
    write_json(folder/"summary.json",report)
    return report


def choose(curve):
    valid = [r for r in curve if abs(r["psnr"]-40)<=.5]
    return max(valid,key=lambda r:(r["jpeg70"],-r["strength"])) if valid else None


def sweep(engine, data, folder):
    points = [4,8,12,16,24,32,48,64] if engine.method=="dct" else [2,4,6,8,10,12]
    curve = []
    def measure(s):
        engine.strength = float(s)
        if engine.method=="dct":
            engine.dct.delta = float(s)
        r = evaluate(engine,data,"val",folder/f"strength-{s:g}",full=False)
        curve.append(dict(strength=s,psnr=r["quality"]["psnr"],ssim=r["quality"]["ssim"],
                          png=r["conditions"]["png"]["recovery"],jpeg70=r["conditions"]["jpeg70"]["recovery"]))
        write_json(folder/"curve.json",curve)
    for s in points:
        measure(s)
    if choose(curve) is None:
        for _ in range(4):
            ordered = sorted(curve,key=lambda p:p["strength"])
            pair = next(((x,y) for x,y in zip(ordered,ordered[1:]) if
                         (x["psnr"]-40)*(y["psnr"]-40)<=0),None)
            if not pair:
                break
            measure((pair[0]["strength"]+pair[1]["strength"])/2)
    write_json(folder/"choice.json",{"selected":choose(curve),"curve":curve})
    print("40±0.5 dB selection",choose(curve))


def latency(engine,data,folder):
    rec = data["val"][0]
    rgb = load_rgb(Path(data["root"])/rec["file"])
    enc,dec = [],[]
    if engine.device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(engine.device)
    for i in range(60):
        marked,a = timed(engine.device,lambda:engine.embed(rgb,rec["ids"][i%3]))
        _,b = timed(engine.device,lambda:engine.read(marked))
        if i>=10:
            enc.append(a)
            dec.append(b)
    result = dict(method=engine.method,strength=engine.strength,version=engine.version,
                  warmup=10,n=50,encode_ms=enc,decode_ms=dec,
                  encode_median_p95=np.percentile(enc,[50,95]).tolist(),
                  decode_median_p95=np.percentile(dec,[50,95]).tolist(),
                  peak_MiB=torch.cuda.max_memory_allocated(engine.device)/2**20 if engine.device.type=="cuda" else None)
    write_json(folder/"latency.json",result)
    print(result["encode_median_p95"],result["decode_median_p95"])


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    for mode in ("sweep","validate","latency"):
        p = sub.add_parser(mode)
        p.add_argument("--name",required=True)
        p.add_argument("--method",required=True,choices=["dct","v1","v2"])
        p.add_argument("--checkpoint",type=Path)
        p.add_argument("--device",default="cuda")
        if mode!="sweep":
            p.add_argument("--strength",required=True,type=float)
    p = sub.add_parser("compare")
    p.add_argument("--v1",required=True,type=Path)
    p.add_argument("--v2",required=True,type=Path)
    p.add_argument("--name",required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--validation",required=True,type=Path,help="完整验证运行的目录")
    p.add_argument("--name",required=True)
    p = sub.add_parser("test")
    p.add_argument("--frozen",required=True,type=Path)
    p.add_argument("--name",required=True)
    p.add_argument("--open-test-set",action="store_true",required=True)
    args = parser.parse_args()
    if args.mode=="compare":
        result = texture_comparison(load(args.v1/"summary.json"),load(args.v2/"summary.json"))
        write_json(run_dir(args.name)/"comparison.json",result)
        print(result)
        return
    if args.mode=="freeze":
        report = load(args.validation/"results"/"summary.json")
        spec = load(args.validation/"spec.json")
        if report["split"]!="val" or not report["full"] or spec["mode"]!="validate":
            parser.error("只能冻结完整验证的配置")
        if (report["method"]!=spec["method"] or report["strength"]!=spec["strength"] or
                report["index"]!=fingerprint(DEFAULT_INDEX) or report["weights"]!=spec["version"].split("/",1)[1]):
            parser.error("数据或模型标识不一致")
        spec.update(index_sha256=report["index"],validation_passed=report["passed"],
                    sources=load(args.validation/"environment.json")["sources"],
                    validation_sha256=fingerprint(args.validation/"results"/"summary.json"))
        write_json(run_dir(args.name)/"frozen.json",spec)
        return
    if args.mode=="test":
        spec = load(args.frozen)
        if spec["index_sha256"]!=fingerprint(DEFAULT_INDEX) or spec["mode"]!="validate":
            parser.error("冻结索引或来源不符")
        if spec["sources"]!=environment()["sources"]:
            parser.error("冻结后的源码发生变化，请核对代码版本")
        engine = Engine(spec["method"],spec["strength"],spec["checkpoint"],spec["device"])
        if engine.version!=spec["version"]:
            parser.error("权重发生变化")
    else:
        path = str(args.checkpoint.resolve()) if args.checkpoint else None
        engine = Engine(args.method,getattr(args,"strength",8),path,args.device)
        spec = dict(mode=args.mode,method=args.method,checkpoint=path,strength=engine.strength,
                    device=str(engine.device),version=engine.version)
    data = read_index()
    folder = run_dir(args.name)
    write_json(folder/"spec.json",spec)
    write_json(folder/"environment.json",environment())
    if args.mode=="sweep":
        sweep(engine,data,folder)
    elif args.mode=="latency":
        latency(engine,data,folder)
    else:
        result = evaluate(engine,data,"test" if args.mode=="test" else "val",folder/"results")
        print(result["quality"],result["targets"])


if __name__=="__main__":
    main()
