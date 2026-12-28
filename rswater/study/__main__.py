"""对比和消融的独立入口。没有默认的实验操作。"""
import argparse
import os
from pathlib import Path
import sys

import torch

from ..artifacts import environment, run_dir, write_json
from ..data import ROOT, read_index
from ..evaluate import load
from .pipeline import Pipeline, existing, manifest
from .protocol import GRIDS

DEFAULT = ROOT/"runs"/"v1_run01"/"best-C.pt"


def parse(argv=None):
    parser=argparse.ArgumentParser(description="DCT-QIM、V1、V2 对比与 BCH 消融。默认只使用验证集。")
    sub=parser.add_subparsers(required=True,dest="mode")
    for command,help_text in (
            ("plan","只检查环境、任务和可复用的验证记录"),
            ("run","运行验证集实验，自动出图和汇总"),
            ("report","只读本次缓存重新出图，支持阶段性输出"),
            ("test","按已锁定的匹配组执行独立测试")):
        p=sub.add_parser(command,help=help_text)
        if command in ("plan","run"):
            p.add_argument("--checkpoint",type=Path,help="默认 runs/v1_run01/best-C.pt")
            p.add_argument("--device",choices=("cuda","cpu"))
        if command!="plan":
            p.add_argument("--name",default="compare01",help="runs 下的目录名，默认 compare01")
        if command=="run":
            p.add_argument("--until",choices=("fixed","scan","all"),default="all")
            p.add_argument("--resume",action="store_true",help="核验来源并复用已完成任务")
        if command=="test":
            p.add_argument("--open-test-set",required=True,action="store_true",
                           help="允许读取独立测试图，禁止更换强度和权重")
    args=parser.parse_args(argv)
    name=getattr(args,"name","compare01")
    if (not name or name in (".","..") or Path(name).name!=name or ":" in name
            or name[-1] in " ." or (ROOT/"runs"/name).resolve().parent!=(ROOT/"runs").resolve()):
        parser.error("请使用单个目录名")
    return args


def main(argv=None):
    args=parse(argv)
    folder=ROOT/"runs"/getattr(args,"name","compare01")
    resume=args.mode in ("report","test") or getattr(args,"resume",False)
    if resume and not (folder/"manifest.json").is_file():
        raise ValueError("此目录没有对比实验记录，请核对名称或先运行 study.cmd run")
    if args.mode=="run" and not resume and folder.exists():
        raise ValueError("目录已存在。接着运行请加 --resume，新实验请换 --name")
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"work"/"mpl-cache"))
    from .output import export
    from .figures import setup
    setup()
    if args.mode=="report":
        export(folder)
        return
    previous=load(folder/"manifest.json") if resume else {}
    checkpoint=Path(getattr(args,"checkpoint",None) or previous.get("checkpoint",DEFAULT))
    device=getattr(args,"device",None) or previous.get("device","cuda")
    if not checkpoint.is_file():
        raise ValueError(f"找不到模型 {checkpoint}")
    if device=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 不可用，请检查解释器，或新建实验使用 --device cpu")
    data=read_index()
    env=environment()
    meta=manifest(checkpoint,device,data,env)
    if resume and meta!=previous:
        changed=", ".join(k for k in meta if meta[k]!=previous.get(k))
        raise ValueError(f"运行条件变化，不能混用旧结果。请使用新名称。变化项 {changed}")
    if args.mode=="plan":
        old=existing("val",meta)
        print(f"只检查计划 | {len(data['val'])} 张验证图 | {device} | {checkpoint}")
        print("V1 强度 8", "可复用 val_v1" if old else "将重新验证")
        for method,grid in GRIDS.items():
            print(method,"初始扫描",*grid)
        print("验证集画质匹配、14 种条件、时延、两项消融和图表。未运行实验。")
        return
    if not resume:
        folder=run_dir(args.name)
        write_json(folder/"manifest.json",meta)
        write_json(folder/"environment.json",env)
    flow=Pipeline(folder,data,meta,env)
    print(f"目录  {folder}",flush=True)
    if args.mode=="test":
        if not (folder/"test.json").exists():
            flow.test(args.open_test_set)
        else:
            print("已完成独立测试，仅重建报告")
    elif not (folder/"frozen.json").exists():
        flow.run(args.until)
    else:
        print("已完成验证，仅重建报告")
    export(folder)


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\n已中断。验证使用原命令加 --resume，独立测试重发原命令。已完成的任务保留。")
    except (ValueError,OSError) as e:
        sys.exit(f"未完成  {e}")
