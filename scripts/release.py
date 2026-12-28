"""生成可审阅的源码目录与本机发布件。无 Git 操作，不连接网络。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import model

ROOT = model.ROOT
REPORT = ROOT / "results/report"
ORIGINAL = ROOT / "runs/compare01/report"
TABLES = """summary.json overview.csv conditions.csv bch.csv differences.csv
latency.csv sweep.csv""".split()
PLOTS = """02-jpeg.png 03-conditions.png 04-tradeoff.png 05-bch.png
08-test.png 09-bch-test.png""".split()
FILES = {
    "": """.gitignore .gitattributes README.md requirements.txt requirements-dev.txt
        environment.yml ui.cmd run.cmd study.cmd""",
    ".github/workflows": "checks.yml",
    "configs": "fit.json low-memory.json precheck.json train.json",
    "docs": "可视化系统使用说明.md 工程与发布.md 训练说明.md",
    "pretrained": "manifest.json",
    "rswater": """__init__.py __main__.py artifacts.py bch.py check.py copy.py curriculum.py
        data.py dct.py engine.py evaluate.py metrics.py model.py noise.py precheck.py
        registry.py report.py train.py training.py""",
    "rswater/study": "__init__.py __main__.py figures.py output.py pipeline.py protocol.py",
    "scripts": "__init__.py launch.cmd model.py release.py",
    "tests": """test_core.py test_curriculum.py test_fit.py test_precheck.py test_study.py
        test_portable.py""",
    "ui": "__init__.py app.py checks.py experiments.py lab.py reports.py samples.py services.py trace.py",
    "ui/static": "app.css app.js brand.svg lab.css lab.js",
    "ui/templates": "index.html",
    "results": "SHA256SUMS.txt",
    "results/report": " ".join(TABLES + PLOTS),
}


def snapshot():
    """只从本机归档首次复制数值汇总与统计图，绝不替换已有快照。"""
    if REPORT.parent.exists():
        raise ValueError("results 已存在，请先核查该目录。不会覆盖。")
    summary = json.loads((ORIGINAL / "summary.json").read_text(encoding="utf-8-sig"))
    if (summary["weights"] != model.MANIFEST["sha256"]
            or summary["index"] != model.MANIFEST["index_sha256"]):
        raise ValueError("报告与清单版本不一致。")
    REPORT.mkdir(parents=True)
    for name in TABLES + PLOTS:
        shutil.copyfile(ORIGINAL / name, REPORT / name)
    (REPORT.parent / "SHA256SUMS.txt").write_text(report_hashes(), encoding="ascii", newline="\n")


def report_hashes():
    return "".join(f"{model.checksum(REPORT / name)}  report/{name}\n" for name in TABLES + PLOTS)


def check_reports():
    if report_hashes() != (REPORT.parent / "SHA256SUMS.txt").read_text(encoding="ascii"):
        raise ValueError("公开汇总文件与快照清单不符。")
    if ORIGINAL.is_dir():
        for name in TABLES + PLOTS:
            if model.checksum(ORIGINAL / name) != model.checksum(REPORT / name):
                raise ValueError(f"{name} 与归档不同。")


def file_list():
    for folder, names in FILES.items():
        for name in names.split():
            yield Path(folder) / name
    if (ROOT / "LICENSE").is_file():
        yield Path("LICENSE")


def public_bytes(path):
    src = ROOT / path
    if src.is_symlink() or src.resolve() != src:
        raise ValueError(f"不导出链接文件 {path}")
    raw = src.read_bytes()
    if path.as_posix() == "rswater/data.py":
        # 只在内存中的发布副本替换机器专属默认值，不改动原始源码及换行。
        default = b'SOURCE = ROOT / "data" / "images"'
        if default not in raw.splitlines():
            raw, count = re.subn(rb'(?m)^SOURCE = Path\(r"[A-Za-z]:\\[^"\r\n]+"\)(?=\r?$)',
                                 default, raw)
            if count != 1:
                raise ValueError("请核查数据目录默认值。")
    if path.suffix != ".png":
        text = raw.decode("utf-8-sig")
        if re.search(r"(?i)(?<!\w)[a-z]:[\\/]|/(?:Users|home)/[^/\s]+/|BEGIN (?:RSA |OPENSSH )?PRIVATE KEY", text):
            raise ValueError(f"请检查可能包含本机路径或私钥的文件 {path}")
    return raw


def write_zip(path, entries):
    with ZipFile(path, "x") as archive:
        for key, body in entries.items():
            info = ZipInfo("RS-WaterNet/" + key.as_posix())
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, body, compress_type=ZIP_DEFLATED)


def build(label, with_model=False):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,60}", label) or label.endswith("."):
        raise ValueError("请用字母或数字开头的简短版本号。")
    check_reports()
    payload = {p: public_bytes(p) for p in file_list()}
    weights = None
    if with_model:
        checkpoint = model.locate()
        if not checkpoint:
            raise ValueError("未找到权重，请先执行 python -m scripts.model status")
        weights = checkpoint.read_bytes()
    out = ROOT / "dist" / label
    out.mkdir(parents=True, exist_ok=False)
    for rel, data in payload.items():
        dest = out / "RS-WaterNet" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    write_zip(out / "RS-WaterNet-source.zip", payload)
    if weights:
        name = model.MANIFEST["filename"]
        (out / name).write_bytes(weights)
        model.verify(out / name)
        payload[Path("pretrained") / name] = weights
        write_zip(out / "RS-WaterNet-offline.zip", payload)
    lines = [f"{model.checksum(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file()]
    (out / "SHA256SUMS.txt").write_text("".join(lines), encoding="ascii", newline="\n")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--with-model", action="store_true", help="另存权重和含权重的离线资源包")
    parser.add_argument("--snapshot", action="store_true", help="仅在原始研究目录首次生成公开汇总")
    args = parser.parse_args()
    try:
        if args.snapshot:
            snapshot()
            check_reports()
            print("完成快照", REPORT)
        else:
            print("发布候选目录", build(args.label, args.with_model))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"构建中止  {exc}\n")


if __name__ == "__main__":
    main()
