"""单图对照实验。只使用内存中的案例记录，不连接用户分发登记表。"""
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
import re
from secrets import token_hex
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from rswater.data import load_rgb, tensor, fingerprint
from rswater.engine import timed
from rswater.evaluate import experiment_seed
from rswater.metrics import psnr, ssim
from rswater.noise import CONDITIONS, distort
from .services import InputError, METHODS, SCRATCH, remember, uploaded
from .samples import pattern, png
from .trace import trace, word

CASE_ID = "79EA76F2B"
CASE_HASH = "fe344b866f99932e4ac4e83f89a36ab0ab48407a0f50c56ef4d85ceb06ad121a"
CASES = {
    "clean": ("v1", "png"), "compression": ("v1", "jpeg70"),
    "repair": ("v1", "jpeg50"), "limit": ("v1", "jpeg30"),
    "scale": ("dct", "scale0.5"), "negative": ("v1", None),
}
NAMES = {"v1": "V1", "v2": "V2", "dct": "DCT-QIM"}


def transfer(marked, original_bytes, condition, seed):
    if condition == "png":
        return marked, original_bytes
    if "jpeg" in condition:
        with TemporaryDirectory(dir=SCRATCH) as tmp:
            target = Path(tmp) / "transfer.jpg"
            changed = distort(marked, condition, seed, target)
            return changed, target.read_bytes()
    changed = distort(marked, condition, seed)
    return changed, png(changed)


class Lab:
    def __init__(self, service):
        self.service = service
        self.assets = OrderedDict()
        self.snapshots = OrderedDict()
        self.reference = service.training_sources.get("20210420_0030_RGB_1024_seconde.png")

    def example(self):
        if self.reference and self.reference.is_file() and fingerprint(self.reference) == CASE_HASH:
            return load_rgb(self.reference), self.reference.name, "训练样例 · 2021-04-20 00:30"
        return pattern(), "synthetic.png", "合成测试图 · 非遥感观测数据"

    def asset(self, token, part):
        if token not in self.assets or part not in self.assets[token]:
            raise InputError("对照图像已释放，请再次运行。")
        self.assets.move_to_end(token)
        self.snapshots.move_to_end(token)
        return self.assets[token][part]

    def run(self, case="", sample="", upload=None, condition="", uid=""):
        if case:
            if case not in CASES:
                raise InputError("该案例不可用。")
            method, condition = CASES[case]
            methods = [method]
            rgb, filename, title = self.example()
            uid = CASE_ID
        else:
            if condition not in CONDITIONS or (sample and upload):
                raise InputError("请只选择一张原图及一种失真条件。")
            if upload:
                with uploaded(upload, True) as path:
                    rgb, filename, title = load_rgb(path), path.name, path.name
            elif sample:
                p = self.service.sample(sample)
                rgb, filename, title = load_rgb(p), p.name, p.name
            else:
                rgb, filename, title = self.example()
            uid = (uid or CASE_ID).upper()
            if not re.fullmatch("[A-F0-9]{9}", uid):
                raise InputError("请输入 9 位十六进制编号，例如 79EA76F2B。")
            methods = list(METHODS)
        token = token_hex(12)
        assets = {"original": png(rgb)}
        answer = dict(token=token, source=title, condition=condition, uid=uid if condition else None,
                      target=word(uid) if condition else None, rows=[])
        if condition is None:
            # 无水印负例只能与案例记录核对，不能构造 BER。
            for name in ("v1", "dct"):
                pred = self.service.engine(name).read(rgb)
                answer["rows"].append(dict(method=name, matched=pred.identifier == CASE_ID,
                                           identifier=pred.identifier, bits="".join(map(str, pred.bits))))
        else:
            ref = tensor(rgb)[None]
            seed = experiment_seed(filename, uid, condition)
            answer["seed"] = str(seed)
            for name in methods:
                eng = self.service.engine(name)
                marked, enc_ms = timed(eng.device, lambda: eng.embed(rgb, uid))
                mark_file = assets[name] = png(marked)
                with Image.open(BytesIO(mark_file)) as image:
                    saved = np.array(image.convert("RGB"))
                transmitted, assets[name + "-out"] = transfer(saved, mark_file, condition, seed)
                pred, dec_ms = timed(eng.device, lambda: eng.read(transmitted))
                y = tensor(saved)[None]
                score = psnr(ref, y).item()
                result = dict(method=name, label=NAMES[name], strength=eng.strength, device=str(eng.device),
                              encode_ms=round(enc_ms, 2), decode_ms=round(dec_ms, 2),
                              psnr=round(score, 3) if np.isfinite(score) else None,
                              ssim=round(ssim(ref, y).item(), 6),
                              png_ok=eng.read(saved).identifier == uid if condition != "png" else pred.identifier == uid,
                              width=transmitted.shape[1], height=transmitted.shape[0], **trace(pred, uid))
                answer["rows"].append(result)
        remember(self.assets, token, assets, 5)
        remember(self.snapshots, token, answer, 5)
        return answer
