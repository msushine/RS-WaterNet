"""界面使用的本机服务。单个工作线程串行调用，不修改算法及评测配置。"""
from collections import OrderedDict
from contextlib import closing, contextmanager
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from scripts.model import MANIFEST, locate, verify
from .samples import pattern, png
from .trace import trace, word
from rswater.data import ROOT, DEFAULT_INDEX, load_rgb, tensor, fingerprint, read_index
from rswater.engine import Engine
from rswater.evaluate import experiment_seed
from rswater.metrics import psnr, ssim
from rswater.noise import CONDITIONS, distort
from rswater.registry import Registry

DEMO = ROOT / "runs/demo_distribution"
SCRATCH = ROOT / "work/ui_temp"
METHODS = {"v1": 8, "v2": 10, "dct": 19}
SCENES = (280, 140, 20, 220, 340, 420, 180, 260, 380, 40, 320, 100)
LABELS = (
    "PNG 原副本", "JPEG 95", "JPEG 85", "JPEG 70", "JPEG 50", "JPEG 30",
    "高斯噪声 σ=2", "高斯噪声 σ=5", "高斯噪声 σ=10",
    "缩放 0.5×", "缩放 0.75×", "缩放 1.25×", "缩放 1.5×", "缩放 0.75× + JPEG 70",
)
MAX_BYTES = 16 * 1024**2


class InputError(ValueError):
    """可安全显示给用户的错误。"""


def digest(raw):
    return sha256(raw).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def remember(cache, key, value, limit):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)
    return value


def validate(raw, source=False):
    if not 0 < len(raw) <= MAX_BYTES:
        raise InputError("请选择不超过 16 MB 的非空图像。")
    try:
        with Image.open(BytesIO(raw), formats=("PNG", "JPEG")) as im:
            if getattr(im, "n_frames", 1) != 1 or max(im.size) > 4096 or im.width * im.height > 4096**2:
                raise InputError("请使用单帧图像，宽高均不超过 4096 像素。")
            if source and (im.size != (1024, 1024) or im.mode not in ("RGB", "RGBA")):
                raise InputError("嵌入需要 1024 × 1024 的 RGB 或完全不透明的 RGBA 图像。")
            im.load()
            if source and ("A" in im.mode or "transparency" in im.info):
                if im.convert("RGBA").getextrema()[3] != (255, 255):
                    raise InputError("原图包含透明像素，请选择完全不透明的图像。")
            return im.width, im.height
    except InputError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InputError("图片不完整、尺寸异常或格式不支持，请使用 PNG 或 JPEG。") from exc


@contextmanager
def uploaded(upload, source=False):
    raw, filename = upload
    validate(raw, source)
    name = re.split(r"[\\/]", filename)[-1]
    if (not name or len(name) > 130 or re.search(r'[\x00-\x1f<>:"|?*]', name)
            or name.endswith((".", " ")) or Path(name).is_reserved()):
        name = "upload.png" if raw.startswith(b"\x89PNG") else "upload.jpg"
    with TemporaryDirectory(dir=SCRATCH) as folder:
        path = Path(folder) / name
        path.write_bytes(raw)
        yield path


class Reader:
    """复用 Registry.verify 的同一次读码，保留技术详情。"""
    def __init__(self, engine):
        self.engine = engine

    def read(self, rgb):
        self.prediction = self.engine.read(rgb)
        return self.prediction


class WaterService:
    def __init__(self, folder=DEMO, cpu=False):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.registry = Registry(folder)
        self.engines = {}
        self.completed = OrderedDict()
        self.uploads = OrderedDict()
        self.transfers = OrderedDict()
        self.checkpoint = locate()
        self.weights = MANIFEST["sha256"] if self.checkpoint else None
        self.device = "cpu"
        if self.checkpoint:
            if not cpu and torch.cuda.is_available():
                self.device = "cuda"
            try:
                self.engine("v1")
            except RuntimeError:
                if self.device != "cuda":
                    raise
                print("CUDA 初始化失败，尝试使用 CPU 加载已选权重。")
                self.device = "cpu"
                self.engine("v1")
        self.samples = {}
        self.training_sources = {}
        self._prepare_samples()

    def _prepare_samples(self):
        data = None
        if os.environ.get("RSW_INDEX"):
            # 用户主动选择的迁移索引须通过原有分组、文件名和编号校验。
            data = read_index(Path(os.environ["RSW_INDEX"]).expanduser())
        elif DEFAULT_INDEX.is_file() and fingerprint(DEFAULT_INDEX) == MANIFEST["index_sha256"]:
            data = load_json(DEFAULT_INDEX)
        if data:
            root = Path(data["root"])
            self.training_sources = {item["file"]: root / item["file"] for item in data["train"]}
            for i in SCENES:
                path = root / data["train"][i]["file"]
                if path.is_file():
                    self.samples[str(i)] = path
        if not self.samples:
            image = SCRATCH / "synthetic.png"
            raw = png(pattern())
            if not image.is_file() or image.read_bytes() != raw:
                image.write_bytes(raw)
            self.samples["synthetic"] = image
            self.training_sources[image.name] = image

    def engine(self, method):
        if method not in METHODS:
            raise InputError("未知算法，请重新选择。")
        if method not in self.engines:
            if method != "dct":
                if not self.checkpoint:
                    raise InputError("未安装 V1/V2 权重。请按 README 导入并重启，或选择 DCT-QIM。")
                verify(self.checkpoint)
            self.engines[method] = Engine(method, METHODS[method], self.checkpoint, device=self.device)
        return self.engines[method]

    def sample(self, key):
        path = self.samples.get(key)
        if path is None or not path.is_file():
            raise InputError("示例原图不可用，请选择其他训练图或上传本地图像。")
        return path

    def info(self):
        return dict(device=self.device, gpu=torch.cuda.get_device_name(0) if self.device == "cuda" else "",
                    weights=self.weights, neural=bool(self.checkpoint),
                    methods=METHODS if self.checkpoint else {"dct": METHODS["dct"]},
                    conditions=dict(zip(CONDITIONS, LABELS, strict=True)),
                    samples=[dict(key=k, name=p.name) for k, p in self.samples.items()])

    def records(self, uid=None):
        with closing(sqlite3.connect(self.registry.path)) as db:
            db.row_factory = sqlite3.Row
            sql = "SELECT * FROM records WHERE state='active' AND copy_sha IS NOT NULL"
            if uid is not None:
                if not re.fullmatch("[A-F0-9]{9}", uid):
                    raise InputError("编号格式错误。")
                row = db.execute(sql + " AND identifier=?", (uid,)).fetchone()
                if row is None:
                    raise InputError("未找到有效的分发记录。")
                return dict(row)
            return [dict(row) for row in db.execute(sql + " ORDER BY issued_utc DESC")]

    def issue(self, method, recipient, token, sample="", upload=None):
        recipient = recipient.strip()
        if not 1 <= len(recipient) <= 64 or any(ord(x) < 32 for x in recipient):
            raise InputError("请填写 1 到 64 个字符的接收方名称。")
        if not re.fullmatch(r"[a-zA-Z0-9-]{16,64}", token):
            raise InputError("缺少有效的提交标识，请刷新页面。")
        if bool(sample) == bool(upload):
            raise InputError("请选择一张内置样例或上传一张原图。")
        key = (method, recipient, sample, digest(upload[0]) if upload else None)
        if token in self.completed:
            previous, result = self.completed[token]
            if previous != key:
                raise InputError("提交标识已使用，请刷新页面。")
            return result
        engine = self.engine(method)
        if upload:
            with uploaded(upload, True) as path:
                result = self._issue(engine, path, recipient)
            remember(self.uploads, result["record"]["source_sha"], upload[0], 4)
        else:
            result = self._issue(engine, self.sample(sample), recipient)
        remember(self.completed, token, (key, result), 256)
        return result

    def _issue(self, engine, path, recipient):
        start = perf_counter()
        try:
            uid, target = self.registry.issue(engine, path, recipient)
        except ValueError as exc:
            if "盲解码失败" in str(exc):
                raise InputError("PNG 回读未能恢复本次编号，已阻止分发。请重试或更换原图。") from exc
            raise InputError("无法分发，请检查原图格式和接收方。") from exc
        result = dict(record=self.records(uid), target=word(uid), ms=round((perf_counter() - start) * 1000, 1))
        # 副本已成功登记，即使可选的指标计算失败，也应向用户返回原编号。
        try:
            x, y = [tensor(load_rgb(p), "cpu")[None] for p in (path, target)]
            result.update(psnr=round(psnr(x, y).item(), 2) if not torch.equal(x, y) else None,
                          ssim=round(ssim(x, y).item(), 5))
        except (RuntimeError, ValueError, OSError, MemoryError):
            result.update(metrics_error=True)
        return result

    def verify(self, upload, method="auto"):
        if not upload:
            raise InputError("请先选择待检文件。")
        if method not in ("auto", "net", "dct"):
            raise InputError("不支持的解码器。")
        start = perf_counter()
        details, hits = [], []
        with uploaded(upload) as path:
            # V1、V2 的读码器相同。DCT 的步长随登记方案固定。
            decoders = ["v1", "dct"] if self.checkpoint else ["dct"]
            if method != "auto":
                decoders = ["v1" if method == "net" else "dct"]
            for name in decoders:
                reader = Reader(self.engine(name))
                answer = self.registry.verify(reader, path)
                pred = reader.prediction
                detail = dict(decoder=name, bits="".join(map(str, pred.bits)), ties=int(pred.ties),
                              reason=answer.get("reason"), corrected=pred.decoded.corrected if pred.decoded else None)
                if "record" in answer:
                    rec = answer["record"]
                    compatible = (rec["version"] == "dct-qim/1" and rec["strength"] == METHODS["dct"]
                                  if name == "dct" else rec["version"] in ("v1/"+self.weights, "v2/"+self.weights))
                    if compatible:
                        hits.append(answer)
                        detail["matched"] = True
                    else:
                        detail["reason"] = "登记算法与解码器不符"
                details.append(detail)
        if len(hits) == 1:
            answer = hits[0]
        else:
            reason = "多个解码结果冲突，需人工复核。" if hits else "没有获得唯一有效的登记结果。"
            answer = dict(status="无法确认", reason=reason)
        return dict(**answer, details=details, sha=digest(upload[0]), ms=round((perf_counter()-start)*1000, 1))

    def original(self, rec):
        sha = rec["source_sha"]
        if sha in self.uploads:
            return self.uploads[sha]
        # 只从已核对索引的训练子集恢复同名且内容相同的原图，不接受外部路径。
        p = self.training_sources.get(rec["source"])
        if p and p.is_file():
            raw = p.read_bytes()
            if digest(raw) == sha:
                return raw
        raise InputError("原图不在当前缓存中，仍可独立测试水印副本。")

    def preview(self, rec):
        # 浏览器可能按 EXIF 旋转或做颜色管理。对比视图统一使用嵌入器看到的 RGB 像素。
        with Image.open(BytesIO(self.original(rec))) as src:
            rgb = src.convert("RGB")
            rgb.info.clear()
            buf = BytesIO()
            rgb.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()

    def copy(self, rec):
        path = self.registry.folder / (rec["identifier"] + ".png")
        if not path.is_file():
            raise InputError("已登记的副本文件缺失。")
        raw = path.read_bytes()
        if digest(raw) != rec["copy_sha"]:
            raise InputError("副本与登记摘要不符，已停止读取。")
        return raw

    def simulate(self, uid, condition):
        if condition not in CONDITIONS:
            raise InputError("请选择已有的失真条件。")
        rec = self.records(uid)
        raw = self.copy(rec)
        key = uid, condition, rec["copy_sha"]
        if key in self.transfers:
            return self.transfers[key]
        method = rec["version"].split("/")[0].split("-")[0]
        engine = self.engine(method)
        if rec["version"] != engine.version or rec["strength"] != engine.strength:
            raise InputError("当前配置与登记版本不一致。")
        with Image.open(BytesIO(raw)) as im:
            rgb = np.array(im.convert("RGB"))
        seed = experiment_seed(rec["source"], uid, condition)
        if "jpeg" in condition:
            with TemporaryDirectory(dir=SCRATCH) as tmp:
                file = Path(tmp) / "transfer.jpg"
                changed = distort(rgb, condition, seed, file)
                out = file.read_bytes()
        elif condition == "png":
            changed, out = rgb, raw
        else:
            changed = distort(rgb, condition, seed)
            buffer = BytesIO()
            Image.fromarray(changed).save(buffer, format="PNG")
            out = buffer.getvalue()
        pred = engine.read(changed)
        result = dict(condition=condition, width=changed.shape[1], height=changed.shape[0],
                      size=len(out), equal=digest(out) == rec["copy_sha"], **trace(pred, uid))
        return remember(self.transfers, key, (result, out), 16)
