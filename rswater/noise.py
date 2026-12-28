"""传播失真。训练时按批次抽样，评测只使用真实 RGB8 编解码。"""
from functools import lru_cache
from io import BytesIO
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from .data import pixels, tensor
from .model import quantize


def jpeg_rgb(rgb, quality, file=None):
    target = BytesIO() if file is None else Path(file)
    Image.fromarray(rgb).save(target, format="JPEG", quality=int(quality), subsampling=2)
    if file is None:
        target.seek(0)
    with Image.open(target) as img:
        return np.array(img.convert("RGB"))


@lru_cache(maxsize=100)
def _tables(quality):
    # Use the codec's own luminance/chrominance tables and natural coefficient order.
    stream = BytesIO()
    Image.new("RGB",(16,16)).save(stream, "JPEG", quality=int(quality), subsampling=2)
    stream.seek(0)
    with Image.open(stream) as jpg:
        return torch.tensor([jpg.quantization[0], jpg.quantization[1]],dtype=torch.float32).view(2,8,8)


def _round_ste(x):
    return x + (x.round()-x).detach()


class DiffJPEG(nn.Module):
    """Differentiable 4:2:0 approximation. The real codec is used for evaluation."""
    def __init__(self):
        super().__init__()
        t = torch.arange(8,dtype=torch.float32)
        dct = .5*torch.cos((math.pi/16)*t[:,None]*(2*t+1))
        dct[0].fill_(1/math.sqrt(8))
        self.register_buffer("dct",dct)

    def _channel(self, x, q):
        b,c,h,w = x.shape
        blocks = x.reshape(b,c,h//8,8,w//8,8).transpose(3,4)
        coeff = self.dct @ blocks @ self.dct.T
        restored = self.dct.T @ (_round_ste(coeff/q)*q) @ self.dct
        return restored.transpose(3,4).reshape(b,c,h,w)

    def forward(self, rgb, quality):
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            h,w = rgb.shape[-2:]
            x = F.pad(rgb.float(), (0,(-w)%16,0,(-h)%16), mode="replicate")*255
            r,g,b = x.unbind(1)
            y = .299*r + .587*g + .114*b
            uv = torch.stack([(b-y)/1.772,(r-y)/1.402],dim=1)
            qy, qc = _tables(quality).to(x.device)
            luma = self._channel(y[:,None]-128,qy) + 128
            uv = self._channel(F.avg_pool2d(uv,2),qc)
            cb,cr = F.interpolate(uv,scale_factor=2,mode="bilinear",align_corners=False).chunk(2,1)
            out = torch.cat([luma+1.402*cr,luma-.344136*cb-.714136*cr,luma+1.772*cb],1)
            return quantize(out[:,:,:h,:w]/255)


def sample_noise(rng):
    name = rng.choices(["clean","jpeg","diffjpeg","gaussian","scale"], [25,20,25,15,15])[0]
    if name.endswith("jpeg"):
        return name, rng.randint(50,95)
    if name == "gaussian":
        return name, rng.uniform(1,8)
    if name == "scale":
        return name, rng.uniform(.5,1.5)
    return name, 0


class NoiseLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.diff = DiffJPEG()

    def forward(self, x, name, param=0):
        if name == "clean":
            return x
        if name == "jpeg":
            return torch.stack([tensor(jpeg_rgb(a,param),x.device) for a in pixels(x)])
        if name == "diffjpeg":
            return self.diff(x,param)
        if name == "gaussian":
            return quantize(x + torch.randn_like(x)*(param/255))
        if name == "scale":
            size = [round(v*param) for v in x.shape[-2:]]
            return quantize(F.interpolate(x,size=size,mode="bilinear",align_corners=False,antialias=param<1))
        raise ValueError(name)


CONDITIONS = ("png","jpeg95","jpeg85","jpeg70","jpeg50","jpeg30",
              "gauss2","gauss5","gauss10","scale0.5","scale0.75","scale1.25","scale1.5",
              "scale0.75_jpeg70")


def distort(rgb, name, seed, jpeg_file=None):
    if name not in CONDITIONS:
        raise ValueError(name)
    if name == "png":
        return rgb
    if name.startswith("jpeg"):
        return jpeg_rgb(rgb,int(name[4:]),jpeg_file)
    if name.startswith("gauss"):
        noise = np.random.default_rng(seed).standard_normal(rgb.shape,dtype=np.float32)
        return np.floor(rgb+int(name[5:])*noise+.5).clip(0,255).astype(np.uint8)
    ratio = float(name.split("_")[0][5:])
    size = (round(rgb.shape[1]*ratio),round(rgb.shape[0]*ratio))
    resized = np.array(Image.fromarray(rgb).resize(size,Image.Resampling.BILINEAR))
    return jpeg_rgb(resized,70,jpeg_file) if "_" in name else resized
