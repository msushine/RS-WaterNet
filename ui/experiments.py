"""仅从已有 report 读取汇总，不访问留出集图像和评测入口。"""
import csv
from rswater.study.protocol import CONDITION
from .services import ROOT, load_json, CONDITIONS

REPORT = ROOT / "runs/compare01/report"
if not all((REPORT / name).is_file() for name in ("summary.json", "conditions.csv", "bch.csv")):
    REPORT = ROOT / "results/report"
FIGURES = {p.name for p in REPORT.glob("[0-9][0-9]-*.png")}


def rows(name):
    with (REPORT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def results():
    summary = load_json(REPORT / "summary.json")
    conditions = rows("conditions.csv")
    bch = rows("bch.csv")
    groups = {}
    for split, group in [("val", "匹配 V1 画质"), ("test", "独立测试")]:
        methods = []
        for r in summary["overview"]:
            if r["集合"] != split or r["组别"] != group:
                continue
            name = r["算法"]
            code = name.lower().split("-")[0]
            values = [v for v in conditions if v["集合"] == split and v["组别"] == group and v["算法"] == name]
            by_label = {v["条件"]: v for v in values}
            if len(by_label) != len(CONDITIONS) or len(values) != len(by_label):
                raise ValueError("报告中的失真条件缺失或重复。")
            values_by_code = {key: by_label[CONDITION[key]] for key in CONDITIONS}
            corrections = {v["condition"]: dict(direct=int(v["direct"]), bch=int(v["bch"]), n=int(v["n"]))
                           for v in bch if v["split"] == split and v["method"] == code
                           and float(v["strength"]) == r["强度或步长"]}
            stats = {k: dict(rate=float(v["恢复率_%"]), ber=float(v["误码率_%"]), n=int(v["正例"]),
                             correct=int(v["恢复"]), wrong=int(v["错归属"]), rejected=int(v["拒识"]),
                             negative=int(v["原图误匹配"])+int(v["未登记误匹配"]),
                             neg_total=int(v["原图数"])+int(v["未登记数"]))
                     for k, v in values_by_code.items()}
            methods.append(dict(name=name, strength=r["强度或步长"], psnr=r["PSNR_dB"], ssim=r["SSIM"],
                                failed=r["未达标项"], stats=stats, bch=corrections))
        groups[split] = methods
    return dict(groups=groups, texture=summary["texture"], images=sorted(FIGURES))
