"""RS-WaterNet. Encoder predicts a bounded color residual, decoder sees RGB only."""
import torch
from torch import nn
import torch.nn.functional as F


def conv(i, o, stride=1):
    return nn.Conv2d(i, o, 3, stride, 1, bias=True)


def act():
    return nn.LeakyReLU(0.1)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(conv(c,c), act(), conv(c,c))
        self.out = act()

    def forward(self, x):
        return self.out(x+self.body(x))


def up(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def area(x):
    return F.interpolate(x, size=(256,256), mode="area") if x.shape[-2:] != (256,256) else x


class MessageMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(63, 2048)

    def forward(self, bits):
        return up(self.fc(2*bits.float()-1).reshape(-1,8,16,16), (64,64))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(conv(3,32), act(), conv(32,48,2), act(),
                                   conv(48,64,2), act(), ResBlock(64), ResBlock(64))
        self.message = MessageMap()
        self.merge = nn.Sequential(conv(72,64), act(), ResBlock(64), ResBlock(64))
        self.out = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            conv(64,48), act(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            conv(48,32), act(), conv(32,3), nn.Tanh())

    def forward(self, x, bits):
        if x.shape[1:] != (3,256,256) or bits.shape != (x.size(0),63):
            raise ValueError("编码器需要 B×3×256×256 图像与 B×63 消息")
        features = torch.cat([self.image(x), self.message(bits)], dim=1)
        return self.out(self.merge(features))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            conv(3,32,2), act(), conv(32,64,2), act(), ResBlock(64),
            conv(64,96,2), act(), conv(96,128,2), act(), ResBlock(128),
            nn.Conv2d(128,8,1), nn.Flatten(), nn.Linear(2048,63))

    def forward(self, rgb):
        return self.net(area(rgb))


def quantize(x):
    """Forward RGB8 with round-half-up. Identity surrogate in backward."""
    x = x.float().clamp(0,1)
    q = (x*255+.5).floor()/255
    return x + (q-x).detach()


def texture_std(rgb):
    """Population std, reflection boundary, 15x15. Output in 8-bit levels."""
    y = (rgb.float()*rgb.new_tensor([.299,.587,.114],dtype=torch.float32)[None,:,None,None]).sum(1,True)*255
    planes = F.pad(torch.cat([y,y.square()],dim=1), (7,7,7,7), mode="reflect")
    mean, second = F.avg_pool2d(planes,15,1).chunk(2, dim=1)
    return (second-mean.square()).clamp_min(0).sqrt()


def texture_weight(sigma):
    return .5 + .5*((sigma-3)/15).clamp(0,1)


class RSWaterNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def embed_float(self, rgb, bits, strength=8.0, adaptive=False, stage_a=False):
        """取整前的浮点图像，便于比较量化前后的信号。"""
        small = area(rgb)
        residual = self.encoder(small, bits).float()
        if stage_a:
            return (small + (strength/255)*residual).clamp(0,1)
        weight = texture_weight(texture_std(rgb)) if adaptive else 1.
        return (rgb.float() + (strength/255)*weight*up(residual, rgb.shape[-2:])).clamp(0,1)

    def embed(self, rgb, bits, strength=8.0, adaptive=False, stage_a=False):
        image = self.embed_float(rgb, bits, strength, adaptive, stage_a)
        return image if stage_a else quantize(image)

    def forward(self, rgb, bits, strength=8., adaptive=False):
        marked = self.embed(rgb, bits, strength, adaptive)
        return marked, self.decoder(marked)
