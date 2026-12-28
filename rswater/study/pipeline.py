"""按强度、完整评估、测速分别保存进度。已有的训练与评估目录只读。"""
from pathlib import Path
import tempfile
import time

import numpy as np

from ..artifacts import write_json
from ..data import ROOT, DEFAULT_INDEX, fingerprint, load_rgb
from ..engine import Engine
from ..evaluate import evaluate, latency, load
from .protocol import BASE, GRIDS, ablation, calibrate, decide, validate_result


def manifest(checkpoint,device,data,env):
    here = Path(__file__).parent
    return dict(version=1,index=fingerprint(DEFAULT_INDEX),weights=fingerprint(checkpoint),
                checkpoint=str(checkpoint.resolve()),device=device,
                counts={s:len(data[s]) for s in ("val","test")},
                sources=env["sources"],study={p.name:fingerprint(p) for p in here.glob("*.py")
                                              if p.name not in ("figures.py","output.py")},
                runtime={k:env[k] for k in ("python","torch","cuda","numpy","pillow","jpeg","gpu")})


def check_archive(path,split,meta):
    """旧结果只在协议、权重、索引、代码与设备相同时复用。"""
    env=load(path/"environment.json")
    spec=load(path/"spec.json")
    if (spec["mode"]!="validate" or spec["version"]!="v1/"+meta["weights"]
            or spec["device"]!=meta["device"] or spec["method"]!="v1" or spec["strength"]!=BASE
            or env["sources"]!=meta["sources"] or env["index_sha256"]!=meta["index"]
            or any(env.get(k)!=v for k,v in meta["runtime"].items())):
        raise ValueError("历史评估的协议或运行环境不同")
    r=load(path/"results"/"summary.json")
    validate_result(r,"v1",BASE,split,True,meta)
    return r


def existing(split,meta):
    name="val_v1" if split=="val" else "final_v1"
    source=ROOT/"runs"/name
    if not (source/"results/summary.json").exists():
        return None
    try:
        return check_archive(source,split,meta)
    except (OSError,ValueError,KeyError,TypeError) as e:
        print(f"不复用 {name}，{e}",flush=True)
        return None


def task_key(method,strength,scope):
    return f"{scope}-{method}-{strength:.10g}"


class Pipeline:
    def __init__(self,folder,data,meta,env):
        self.folder=folder
        self.data=data
        self.meta=meta
        self.env=env
        self.split="val"
        self.permitted={}
        self.models={}

    def engine(self,m,s):
        key=(m,s)
        if key not in self.models:
            # 每种方法同时只保留最近一个模型，初始化开销不计入时延。
            self.models={k:v for k,v in self.models.items() if k[0]!=m}
            self.models[key]=Engine(m,s,None if m=="dct" else self.meta["checkpoint"],self.meta["device"])
        return self.models[key]

    def status(self,task):
        write_json(self.folder/f"status-{self.split}.json",dict(task=task,split=self.split,
                   updated=time.strftime("%Y-%m-%d %H:%M:%S")))
        print(f"\n[{self.split}] {task}",flush=True)

    def job(self,key,action):
        root=self.folder/"jobs"/key
        root.mkdir(parents=True,exist_ok=True)
        ready=root/"done.json"
        if ready.exists():
            info=load(ready)
            result=root/info["path"]
            if fingerprint(result)!=info["sha256"]:
                raise ValueError(f"{key} 的已完成结果发生变化，请用新名字运行")
            print(f"复用 {key}",flush=True)
            return load(result)
        self.status(key)
        out=Path(tempfile.mkdtemp(prefix="attempt-",dir=root))
        start=time.perf_counter()
        path=action(out)
        value=load(path)
        elapsed=time.perf_counter()-start
        write_json(ready,dict(path=str(path.relative_to(root)),sha256=fingerprint(path),seconds=elapsed))
        print(f"{key} 完成，用时 {elapsed:.1f} 秒",flush=True)
        return value

    def measure(self,m,s,full=True):
        split=self.split
        if split=="test" and (not full or self.permitted.get(m)!=s):
            raise ValueError("独立测试只能使用预先锁定的匹配强度")
        # 扫描与完整验证使用完全相同的正例、失真种子和画质计算。
        scope="scan" if not full else split
        if not full and m in ("v1","v2") and s==BASE:
            return self.measure(m,s,True)
        key=task_key(m,s,scope)
        def execute(out):
            if full and m=="v1" and s==BASE:
                old=existing(split,self.meta)
                if old is not None:
                    print(f"读取已有 {split} V1 强度 8 汇总，不重复推理",flush=True)
                    write_json(out/"archive.json",old)
                    return out/"archive.json"
            eng=self.engine(m,s)
            write_json(out/"environment.json",self.env)
            write_json(out/"spec.json",dict(mode="validate" if full and split=="val" else scope,
                       method=m,checkpoint=None if m=="dct" else self.meta["checkpoint"],
                       strength=s,device=str(eng.device),version=eng.version))
            r=evaluate(eng,self.data,split,out/"results",full=full)
            validate_result(r,m,s,split,full,self.meta)
            return out/"results"/"summary.json"
        r=self.job(key,execute)
        validate_result(r,m,s,split,full,self.meta)
        return r

    def timing(self,m,s):
        def action(out):
            latency(self.engine(m,s),self.data,out)
            return out/"latency.json"
        return self.job(task_key(m,s,"latency"),action)

    def examples(self,chosen):
        """第一张验证图的首个编号，固定样本和显示范围，禁止按测试表现挑图。"""
        out=self.folder/"example.npz"
        rec=self.data["val"][0]
        uid=rec["ids"][0]
        src=load_rgb(Path(self.data["root"])/rec["file"])
        examples={"original":src}
        strengths={"v1":BASE,"v2":BASE,"dct":chosen["matched"].get("dct",32.)}
        for m,s in strengths.items():
            examples[m]=self.engine(m,s).embed(src,uid)
        # 视图保留的是 RGB8 像素。重新出图无需模型、原始数据或再次推理。
        np.savez_compressed(out,**examples)
        return dict(file=rec["file"],uid=uid,strengths=strengths,matched="dct" in chosen["matched"])

    def run(self,until="all"):
        if self.split!="val":
            raise ValueError("测试进程不得用于选择强度")
        self.status("1/4  同强度验证与纠错统计")
        fixed={m:self.measure(m,BASE) for m in ("v1","v2")}
        write_json(self.folder/"fixed.json",fixed)
        if until=="fixed":
            self.status("已完成同强度验证")
            return
        self.status("2/4  扫描强度与匹配画质")
        target=fixed["v1"]["quality"]["psnr"]
        scans={}
        for m in GRIDS:
            scans[m]=calibrate(m,lambda method,s:self.measure(method,s,False),target)
            write_json(self.folder/f"scan-{m}.json",scans[m])
        chosen=decide(scans,fixed)
        write_json(self.folder/"choices.json",chosen)
        print("验证集选择",chosen,flush=True)
        if until=="scan":
            self.status("已完成强度扫描")
            return
        self.status("3/4  完整验证与时延")
        groups={"fixed":fixed}
        for k in ("matched","band40"):
            groups[k]={m:self.measure(m,s) for m,s in chosen[k].items()}
        # 即便两个目标均未命中，也保留 DCT 预设步长的诊断结果，不宣称画质可比。
        if not any("dct" in g for g in groups.values()):
            groups["reference"]={"dct":self.measure("dct",32.)}
        timings={}
        for k,g in groups.items():
            for m,r in g.items():
                key=task_key(m,r["strength"],"latency")
                if key not in timings:
                    timings[key]=self.timing(m,r["strength"])
        self.status("4/4  保存样本与验证集选择")
        example=self.examples(chosen)
        bundle=dict(groups=groups,selection=chosen,scans=scans,timings=timings,
                    texture=ablation(groups),example=example,
                    example_sha256=fingerprint(self.folder/"example.npz"))
        write_json(self.folder/"validation.json",bundle)
        lock=dict(comparison=chosen["matched"],manifest=fingerprint(self.folder/"manifest.json"),
                  validation=fingerprint(self.folder/"validation.json"))
        frozen=self.folder/"frozen.json"
        if frozen.exists() and load(frozen)!=lock:
            raise ValueError("已有锁定结果不一致，请检查存档")
        if not frozen.exists():
            write_json(frozen,lock)
        self.status("验证已完成")

    def test(self,opened=False):
        if not opened:
            raise ValueError("独立测试需要显式 --open-test-set")
        f=self.folder/"frozen.json"
        if not f.is_file():
            raise ValueError("请先完成验证对比")
        lock=load(f)
        if (lock["manifest"]!=fingerprint(self.folder/"manifest.json") or
                lock["validation"]!=fingerprint(self.folder/"validation.json") or
                lock["comparison"]!=load(self.folder/"validation.json")["selection"]["matched"]):
            raise ValueError("冻结的验证结果或运行配置发生变化")
        if len(lock["comparison"])<2:
            raise ValueError("没有与 V1 相近画质的其他方法，保留验证曲线，不开启测试")
        self.permitted=lock["comparison"]
        self.split="test"
        self.status("仅测试已锁定的匹配组")
        result={m:self.measure(m,s) for m,s in self.permitted.items()}
        write_json(self.folder/"test.json",result)
        self.status("独立测试已完成")
