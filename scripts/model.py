"""RS-WaterNet V1 权重检查和显式导入。只需 Python 标准库。"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "pretrained/manifest.json").read_text(encoding="utf-8"))
PUBLIC = ROOT / "pretrained" / MANIFEST["filename"]
LOCAL = ROOT / "runs/v1_run01/best-C.pt"
LOCK = ROOT / "runs/lock_v1/frozen.json"


def checksum(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path):
    if not path.is_file():
        raise ValueError(f"找不到权重文件 {path}")
    if path.stat().st_size != MANIFEST["bytes"] or checksum(path) != MANIFEST["sha256"]:
        raise ValueError(f"{path} 大小或 SHA-256 不匹配，已拒绝加载。请检查文件或重新获取原权重。")
    return path


def locate():
    """显式指定的文件出错时不能偷偷切换至其他权重。"""
    if LOCK.is_file():
        lock = json.loads(LOCK.read_text(encoding="utf-8-sig"))
        if (lock["version"] != "v1/" + MANIFEST["sha256"]
                or lock["index_sha256"] != MANIFEST["index_sha256"]):
            raise ValueError("项目清单与本机冻结记录不一致，请核对版本。")
    if os.environ.get("RSW_CHECKPOINT"):
        return verify(Path(os.environ["RSW_CHECKPOINT"]).expanduser())
    for path in (LOCAL, PUBLIC):
        if path.exists():
            return verify(path)
    return None


def install(stream, target=None, progress=False):
    """在同一目录中暂存，校验成功后才发布，已有文件一律不覆盖。"""
    if target is None:
        target = PUBLIC
    if target.exists():
        return verify(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    total, size = MANIFEST["bytes"], 0
    out = NamedTemporaryFile(dir=target.parent, suffix=".partial", delete=False)
    partial = Path(out.name)
    try:
        with out:
            while chunk := stream.read(256 * 1024):
                size += len(chunk)
                if size > total:
                    raise ValueError("输入超过预期大小，已中止。")
                out.write(chunk)
                if progress:
                    print(f"\r下载进度 {size / total:5.1%}", end="", file=sys.stderr, flush=True)
        if progress:
            print(file=sys.stderr)
        verify(partial)
        os.link(partial, target)
        return target
    finally:
        partial.unlink(missing_ok=True)


def check_url(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username is not None:
        raise ValueError("请提供不含登录凭据的 HTTPS 权重直链。")


class HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="检查当前权重")
    commands.add_parser("import", help="从本机导入").add_argument("path", type=Path)
    commands.add_parser("fetch", help="从指定的 Release 下载").add_argument("url")
    args = parser.parse_args()
    try:
        if args.command == "status":
            path = locate()
            if path is None:
                print("尚未安装 V1/V2 权重。可运行 DCT-QIM，或用 python -m scripts.model import 文件路径。")
                return
        elif PUBLIC.exists():
            path = verify(PUBLIC)
            print("已有校验通过的权重，保留原文件。")
        elif args.command == "import":
            with args.path.open("rb") as src:
                path = install(src)
        else:
            check_url(args.url)
            with build_opener(HTTPSRedirect()).open(args.url, timeout=30) as src:
                path = install(src, progress=True)
        print(f"V1/V2 校验通过  {path}\nSHA-256  {MANIFEST['sha256']}")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"权重检查失败  {exc}\n")


if __name__ == "__main__":
    main()
