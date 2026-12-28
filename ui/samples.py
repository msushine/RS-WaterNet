"""无观测影像时，生成固定合成测试图。"""
from io import BytesIO

import numpy as np
from PIL import Image


def pattern():
    """固定的 RGB 测试信号。用作缺少原始数据时的可复现替代输入。"""
    rng = np.random.default_rng(20261224)
    y, x = np.mgrid[0:1024, 0:1024] / 1024
    a = .22*np.cos(23*x+13*y) + .33*np.sin(18*y - 4*np.cos(10*x)) + .21*np.sin(15*x-9*y)
    for width, scale in [(12, .15), (48, .06), (168, .025)]:
        noise = rng.normal(size=(width, width)).astype('float32')
        a += scale*np.asarray(Image.fromarray(noise).resize((1024,1024),Image.Resampling.BICUBIC))
    r = (a+.15)*110+39
    g = (a+.11)*86+110
    b = (a+.18)*60+142
    rgb = np.stack([r, g, b], axis=-1).round().clip(0, 255).astype(np.uint8)
    rgb[:, :580] = 0
    return rgb


def png(rgb):
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()
