"""项目实现 DCT-QIM。利用变换线性性，只计算和回写 (2,1) 一个基的投影。"""
import numpy as np
from PIL import Image

from .bch import as_word

GRID = 128
BLOCKS = 16380
REPEATS = 260
T = (2*np.arange(8)+1)*np.pi/16
BASIS = np.outer(np.cos(2*T), np.cos(T)) / 4


def _coefficients(rgb):
    if rgb.dtype != np.uint8 or rgb.shape != (1024,1024,3):
        raise ValueError("DCT 嵌入要求 uint8 RGB 1024×1024 图像")
    y = rgb @ np.array([0.299, 0.587, 0.114])
    blocks = y.reshape(GRID,8,GRID,8)
    return np.einsum("iajb,ab->ij", blocks, BASIS).reshape(-1)[:BLOCKS]


def nearest(x):
    return np.floor(x + .5)


class DCTQIM:
    def __init__(self, delta=32):
        self.delta = float(delta)
        if not np.isfinite(self.delta) or self.delta <= 0:
            raise ValueError("量化步长必须是有限正数")

    def embed(self, rgb, bits):
        as_word(bits)
        b = np.tile(bits, REPEATS).astype(np.float64)
        x = _coefficients(rgb)
        q = 2 * nearest((x/self.delta-b)/2) + b
        changes = np.zeros(GRID*GRID)
        changes[:BLOCKS] = self.delta*q - x
        # 仅修改全范围 YCbCr 的 Y，保持 Cb/Cr，对 RGB 三通道加同一改变量。
        diff = np.einsum("ij,ab->iajb", changes.reshape(GRID,GRID), BASIS).reshape(1024,1024)
        return nearest(rgb + diff[...,None]).clip(0,255).astype(np.uint8)

    def read(self, rgb):
        if rgb.shape[:2] != (1024,1024):
            rgb = np.asarray(Image.fromarray(rgb).resize((1024,1024), Image.Resampling.BILINEAR))
        parity = nearest(_coefficients(rgb)/self.delta).astype(np.int64) % 2
        votes = parity.reshape(REPEATS,63).sum(axis=0)
        return votes - REPEATS//2  # >0 判 1；0 为平票，BER 按 0 且整条拒识。
