"""统一的无状态算法接口，支持 DCT、V1 和共享权重的 V2。"""
from dataclasses import dataclass
from pathlib import Path
import math
import time

import numpy as np
import torch

from .bch import decode, encode, Decoded
from .data import tensor, pixels, fingerprint
from .dct import DCTQIM
from .model import RSWaterNet


@dataclass
class Prediction:
    scores: np.ndarray
    bits: np.ndarray
    ties: int
    decoded: Decoded | None

    @property
    def identifier(self):
        return self.decoded.identifier if self.decoded else None


def predict(scores, is_dct=False):
    scores = np.asarray(scores)
    if scores.shape != (63,) or not np.isfinite(scores).all():
        raise ValueError("预测分数形状异常或存在非有限值")
    ties = int((scores==0).sum()) if is_dct else 0
    bits = (scores>0 if is_dct else scores>=0).astype(np.uint8)
    return Prediction(scores, bits, ties, None if ties else decode(bits))


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def timed(device, call):
    synchronize(device)
    t0 = time.perf_counter()
    value = call()
    synchronize(device)
    return value, (time.perf_counter()-t0)*1000


class Engine:
    def __init__(self, method, strength, checkpoint=None, device="cpu", model=None):
        if method not in ("dct","v1","v2"):
            raise ValueError(method)
        if not math.isfinite(strength) or strength<=0:
            raise ValueError("请输入有限正强度")
        self.method, self.strength = method, float(strength)
        self.device = torch.device("cpu" if method=="dct" else device)
        self.version = "dct-qim/1"
        if method == "dct":
            self.dct = DCTQIM(strength)
            return
        if model is None:
            if not checkpoint:
                raise ValueError("V1/V2 需要提供已训练的权重")
            state = torch.load(Path(checkpoint),map_location="cpu",weights_only=True)
            model = RSWaterNet()
            model.load_state_dict(state["model"])
            self.version = method+"/"+fingerprint(checkpoint)
        else:
            self.version = method+"/in-memory"
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def embed(self, rgb, identifier):
        if rgb.shape != (1024,1024,3) or rgb.dtype != np.uint8:
            raise ValueError("嵌入接口仅接受 1024×1024 RGB uint8")
        bits = encode(identifier)
        if self.method=="dct":
            return self.dct.embed(rgb,bits)
        msg = torch.from_numpy(bits).to(self.device)[None]
        x = tensor(rgb,self.device)[None]
        return pixels(self.model.embed(x,msg,self.strength,self.method=="v2"))[0]

    @torch.inference_mode()
    def read(self, rgb):
        if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
            raise ValueError("提取接口要求 RGB uint8")
        if self.method=="dct":
            return predict(self.dct.read(rgb),True)
        scores = self.model.decoder(tensor(rgb,self.device)[None])
        return predict(scores[0].float().cpu().numpy())
