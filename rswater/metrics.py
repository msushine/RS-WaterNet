"""图像质量均以 RGB [0,1] 计算，SSIM 仅取窗口完整覆盖的区域。"""
import torch
import torch.nn.functional as F

from .model import texture_std


def ssim(x, y):
    """Per-image RGB SSIM, Gaussian 11x11, sigma=1.5, population moments."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, y = x.float(), y.float()
        g = torch.arange(-5,6,device=x.device,dtype=torch.float32)
        g = torch.softmax(-g.square()/(2*1.5**2), dim=0)
        # Separable convolution; fold channels into batch, no cross-channel smoothing.
        def blur(a):
            b,c,h,w = a.shape
            v = F.conv2d(a.reshape(-1,1,h,w), g.view(1,1,1,11))
            return F.conv2d(v,g.view(1,1,11,1)).view(b,c,h-10,w-10)
        mx, my = blur(x), blur(y)
        vx = (blur(x*x)-mx*mx).clamp_min(0)
        vy = (blur(y*y)-my*my).clamp_min(0)
        cov = blur(x*y)-mx*my
        c1, c2 = .01**2, .03**2
        score = ((2*mx*my+c1)/(mx.square()+my.square()+c1) *
                 (2*cov+c2)/(vx+vy+c2))
        return score.clamp(-1,1).mean((1,2,3))


def psnr(x, y):
    mse = (x.float()-y.float()).square().mean((1,2,3))
    return -10*mse.log10()


def region_mae(x, y):
    sigma = texture_std(x)
    diff = (x-y).abs().mean(1,True)*255
    def means(mask):
        n = mask.sum((1,2,3))
        return ((diff*mask).sum((1,2,3))/n.clamp_min(1)).masked_fill(n==0,float("nan"))
    return means(sigma<=3), means(sigma>=18)


def loss_terms(logits, bits, cover, marked, stage, *, settings=None, decoder_only=False,
               precheck_weight=None):
    """训练传入当步的权重。保留旧接口用于复算历史日志的固定损失。"""
    if decoder_only:
        mse_weight, ssim_weight = 0., 0.
    elif settings is not None:
        mse_weight, ssim_weight = settings.mse_weight, settings.ssim_weight
    elif stage == "precheck":
        if precheck_weight is None:
            raise ValueError("预检必须明确给出当前阶段的画质损失权重")
        mse_weight, ssim_weight = precheck_weight, 0.
    else:
        mse_weight, ssim_weight = (100., 0.) if stage == "A" else (400., .5)
    with torch.autocast(device_type=marked.device.type, enabled=False):
        msg = F.binary_cross_entropy_with_logits(logits.float(),bits.float())
        mse = F.mse_loss(marked.float(),cover.float())
        structural = mse.new_zeros(())
        total = msg if not mse_weight else msg+mse_weight*mse
        if ssim_weight:
            structural = 1-ssim(cover,marked).mean()
            total = total+ssim_weight*structural
    return total, msg, mse, structural
