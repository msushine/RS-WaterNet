"""选点只接收验证集报告。保留既定 40 dB 方案，另匹配已定型 V1 的验证画质。"""
from math import isfinite

from ..evaluate import choose
from ..noise import CONDITIONS
from ..report import texture_comparison

GRIDS = {"v1": (2,4,6,8,10,12), "v2": (2,4,6,8,10,12), "dct": (4,8,12,16,24,32,48,64)}
BASE = 8.
TOL = .2
LABEL = {"dct":"DCT-QIM","v1":"V1","v2":"V2"}
NAMES = ("PNG","JPEG 95","JPEG 85","JPEG 70","JPEG 50","JPEG 30",
         "高斯 σ=2","高斯 σ=5","高斯 σ=10","缩放 0.5×","缩放 0.75×",
         "缩放 1.25×","缩放 1.5×","缩放 0.75× + JPEG 70")
CONDITION = dict(zip(CONDITIONS,NAMES,strict=True))


def validate_result(r, method, strength, split, full, manifest):
    if split not in ("val","test") or (split=="test" and not full):
        raise ValueError("扫描仅允许验证集")
    expected = manifest["weights"] if method!="dct" else "1"
    names = set(CONDITIONS if full else ("png","jpeg70"))
    n = manifest["counts"][split]
    if (r["method"]!=method or r["strength"]!=strength or r["split"]!=split or
            r["full"] is not full or r["index"]!=manifest["index"] or r["weights"]!=expected or
            set(r["conditions"])!=names or r["queries"]!=len(names)*n*(5 if full else 3)):
        raise ValueError(f"{method} {strength:g} 的数据、权重或评估范围不匹配")
    for c,m in r["conditions"].items():
        if (m["n"]!=n*3 or m["bits"]!=n*3*63 or m["correct"]+m["wrong"]+m["rejected"]!=m["n"]
                or (full and any(m[k]["n"]!=n for k in ("unknown","original")))):
            raise ValueError(f"{method} {c} 样本数量不完整")


def point(r):
    if r["split"]!="val":
        raise ValueError("不能依据测试集选择强度")
    q, c = r["quality"],r["conditions"]
    return dict(strength=r["strength"],psnr=float(q["psnr"]),ssim=q["ssim"],
                png=c["png"]["recovery"],jpeg70=c["jpeg70"]["recovery"])


def nearest(curve,target):
    valid = [p for p in curve if abs(p["psnr"]-target)<=TOL+1e-12]
    return min(valid,key=lambda p:(abs(p["psnr"]-target),p["strength"]),default=None)


def calibrate(method,measure,target):
    """40 dB 按既定 JPEG 70 优先规则确定。第二个目标只看与 V1 的画质差。"""
    if not isfinite(target):
        raise ValueError("V1 参考 PSNR 无效")
    points = {}
    def add(x):
        p = point(measure(method,x))
        if p["strength"]!=x:
            raise ValueError("测量强度与扫描计划不一致")
        points[x]=p

    def refine(goal,pick,limit):
        for _ in range(limit):
            if pick(list(points.values())) is not None:
                break
            xs = sorted(points)
            pair = next(((a,b) for a,b in zip(xs,xs[1:])
                         if (points[a]["psnr"]-goal)*(points[b]["psnr"]-goal)<0),None)
            if not pair:
                break
            add(sum(pair)/2)
        return pick(list(points.values()))

    for x in GRIDS[method]:
        add(x)
    primary = refine(40.,choose,4)
    matched = refine(target,lambda ps:nearest(ps,target),6)
    return dict(curve=[points[x] for x in sorted(points)],selected40=primary,matched=matched)


def decide(scans,fixed):
    if any(r["split"]!="val" or r["strength"]!=BASE for r in fixed.values()):
        raise ValueError("仅能从强度 8 的验证结果确定参考点")
    def group(key):
        return {m:s[key]["strength"] for m,s in scans.items() if s[key] is not None}
    matched = group("matched")
    matched["v1"] = BASE
    return dict(target=fixed["v1"]["quality"]["psnr"],matched=matched,
                band40=group("selected40"),fixed={"v1":BASE,"v2":BASE})


def ablation(groups):
    a,b = groups["fixed"]["v1"],groups["fixed"]["v2"]
    # 同强度可直接比较改变量。是否采用 V2 只按匹配画质的完整验证结果判断。
    same = dict(psnr_delta=b["quality"]["psnr"]-a["quality"]["psnr"],
                jpeg70_delta_pp=100*(b["conditions"]["jpeg70"]["recovery"]-
                                    a["conditions"]["jpeg70"]["recovery"]))
    pair = groups["matched"]
    matched = texture_comparison(pair["v1"],pair["v2"]) if "v2" in pair else None
    return dict(same_strength=same,matched=matched)


def bch_rows(r):
    """在同一份 63 位硬判结果上直接读出前 36 位或做 BCH 译码。"""
    for name in CONDITIONS:
        x=r["conditions"][name]
        yield dict(split=r["split"],method=r["method"],strength=r["strength"],
                   condition=name,n=x["n"],direct=x["direct_correct"],bch=x["recovered"],
                   direct_pct=x["direct_recovery"]*100,bch_pct=x["recovery"]*100,
                   delta_pp=100*(x["recovered"]-x["direct_correct"])/x["n"],
                   corrected=x["corrected"],miscorrected=x["miscorrected"],
                   rejected_by_decoder=x["decode_reject"],ties=x["tied_queries"])
