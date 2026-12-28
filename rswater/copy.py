"""本地分发与核验。只返回已通过 PNG 盲解码自检的分发副本。"""
import argparse
import json
from pathlib import Path

from .data import ROOT
from .engine import Engine
from .registry import Registry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["issue","verify"])
    p.add_argument("--file",type=Path,required=True)
    p.add_argument("--recipient")
    p.add_argument("--method",choices=["dct","v1","v2"],required=True)
    p.add_argument("--strength",type=float,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    if args.action=="issue" and not args.recipient:
        p.error("分发时请提供 --recipient")
    engine = Engine(args.method,args.strength,args.checkpoint,args.device)
    reg = Registry(ROOT/"runs"/"distribution")
    if args.action=="issue":
        uid,path = reg.issue(engine,args.file,args.recipient)
        print(uid,path)
    else:
        print(json.dumps(reg.verify(engine,args.file),indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
