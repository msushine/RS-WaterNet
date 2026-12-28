"""按副本、观测日分层汇总。归属、纠错与拒识独立统计。"""
from collections import defaultdict
import math
from statistics import mean


def average(values):
    valid = [v for v in values if v is not None and not math.isnan(v)]
    return mean(valid) if valid else None


def counts(rows):
    pos = [r for r in rows if r["kind"]=="positive"]
    n = len(pos)
    correct = sum(r["match"]==r["uid"] for r in pos)
    wrong = sum(r["match"] is not None and r["match"]!=r["uid"] for r in pos)
    errors = sum(r["bit_errors"] for r in pos)
    recovered = sum(r["decoded"]==r["uid"] for r in pos)
    out = dict(n=n,bit_errors=errors,bits=63*n,ber=errors/(63*n),bit_accuracy=1-errors/(63*n),
               ties=sum(r["ties"] for r in pos),tied_queries=sum(r["ties"]>0 for r in pos),
               direct_correct=sum(r["direct"]==r["uid"] for r in pos),
               recovered=recovered,recovery=recovered/n,correct=correct,wrong=wrong,
               rejected=n-correct-wrong,correct_rate=correct/n,wrong_rate=wrong/n,
               reject_rate=(n-correct-wrong)/n,
               corrected=sum(r["bit_errors"]>0 and r["decoded"]==r["uid"] for r in pos),
               miscorrected=sum(r["decoded"] is not None and r["decoded"]!=r["uid"] for r in pos),
               decode_reject=sum(r["decoded"] is None for r in pos),
               mean_decode_ms=average(r["decode_ms"] for r in pos))
    out["direct_recovery"] = out["direct_correct"]/n
    for key in ["original","unknown"]:
        neg = [r for r in rows if r["kind"]==key]
        hits = sum(r["match"] is not None for r in neg)
        out[key] = dict(n=len(neg),false_matches=hits,rate=hits/len(neg) if neg else None)
    return out


def quality(rows):
    out = {key:average(r[key] for r in rows) for key in ("psnr","ssim","encode_ms")}
    for key in ("smooth","textured"):
        by_file = defaultdict(list)
        for row in rows:
            by_file[row["file"]].append(row[key])
        valid = [v for group in by_file.values() if (v:=average(group)) is not None]
        out[key] = average(valid)
        out[key+"_images"] = len(valid)
    return out


def daily_stats(items):
    return dict(mean=mean(items),minimum=min(items),maximum=max(items))


def summarize(records, images, full):
    grouped, daily, daily_quality = defaultdict(list), defaultdict(lambda:defaultdict(list)), defaultdict(list)
    for r in records:
        grouped[r["condition"]].append(r)
        daily[r["date"]][r["condition"]].append(r)
    for r in images:
        daily_quality[r["date"]].append(r)
    q = quality(images)
    metrics = {k:counts(v) for k,v in grouped.items()}
    days = {day:dict(quality=quality(daily_quality[day]),conditions={k:counts(v) for k,v in group.items()})
            for day,group in daily.items()}
    macro = {c:{key:daily_stats([d["conditions"][c][key] for d in days.values()])
                for key in ("ber","recovery","correct_rate","wrong_rate","reject_rate")} for c in metrics}
    for c in metrics:
        for kind in ("unknown","original"):
            if full:
                macro[c][kind+"_false_rate"] = daily_stats([d["conditions"][c][kind]["rate"] for d in days.values()])
    quality_macro = {key:daily_stats([d["quality"][key] for d in days.values()]) for key in ("psnr","ssim")}
    targets = None
    if full:
        targets = dict(psnr=q["psnr"]>=38,ssim=q["ssim"]>=.98,ber=metrics["png"]["ber"]<=.01,
                       recovery=metrics["png"]["recovery"]>=.98,jpeg70=metrics["jpeg70"]["recovery"]>=.90,
                       no_wrong=all(m["wrong"]==0 for m in metrics.values()),
                       no_false_matches=all(m[k]["false_matches"]==0 for m in metrics.values()
                                            for k in ("original","unknown")))
    return dict(quality=q,conditions=metrics,days=days,day_equal=macro,day_quality=quality_macro,
                targets=targets,passed=all(targets.values()) if full else None)


def texture_comparison(v1,v2):
    if v1["split"]!="val" or v2["split"]!="val" or not v1["full"] or not v2["full"]:
        raise ValueError("应使用两次完整验证集结果")
    if v1["method"]!="v1" or v2["method"]!="v2" or v1["weights"]!=v2["weights"] or v1["index"]!=v2["index"]:
        raise ValueError("消融需使用同一权重、同一索引的 V1 和 V2")
    a,b = v1["quality"],v2["quality"]
    gap = abs(a["psnr"]-b["psnr"])
    jpeg_drop = v1["conditions"]["jpeg70"]["recovery"] - v2["conditions"]["jpeg70"]["recovery"]
    enough = (gap<=.2+1e-12 and min(a["smooth_images"],b["smooth_images"])>=30 and
              a["smooth"] is not None and a["smooth"]>0 and b["smooth"] is not None)
    gain = 1-b["smooth"]/a["smooth"] if enough else None
    keep = enough and gain>=.10-1e-12 and jpeg_drop<=.02+1e-12 and v2["passed"]
    return dict(selection="v2" if keep else "v1",evidence_sufficient=enough,psnr_gap=gap,
                smooth_mae_reduction=gain,jpeg70_drop=jpeg_drop,v2_all_targets=v2["passed"])
