"""预检和正式训练共用的空间初始化、浮点读码与逐步回写策略。"""
from collections import deque
from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn

from .model import quantize


def validate_schedule(plan, strength, *, formal=False):
    if plan.get("version") != 3 or plan.get("initialization") not in ("spatial", "default"):
        raise ValueError("请使用 v3 配置，初始化选 spatial 或 default")
    extra = "robust_ramp_steps" if formal else "warmup_max"
    for key in ("warmup_min",extra,"window","windows_to_pass","transition_steps","final_steps"):
        if type(plan.get(key)) is not int or plan[key] < 1:
            raise ValueError(f"{key} 应为正整数")
    w = plan["window"]
    if (plan["warmup_min"] % w or plan["warmup_min"] < w*plan["windows_to_pass"] or
            (not formal and (plan["warmup_min"] > plan["warmup_max"] or plan["warmup_max"] % w))):
        raise ValueError("预热上下限需按完整窗口设置，且包含足够的判定窗口")
    if formal:
        for key in ("robust_mse_weight","robust_ssim_weight"):
            if not isfinite(plan[key]) or plan[key] < 0:
                raise ValueError(f"{key} 需为非负有限数")
    for key in ("start_strength","start_lr","final_lr","max_grad_norm","max_ber","final_mse_weight"):
        if not isfinite(plan[key]) or plan[key] < 0 or (key != "final_mse_weight" and plan[key] == 0):
            raise ValueError(f"{key} 超出可用范围")
    if not 0 < strength <= plan["start_strength"] <= 255 or not plan["max_ber"] < .5:
        raise ValueError("检查嵌入强度和误码率门槛")


@torch.no_grad()
def initialize_model(model, plan):
    """仅初始化新模型。编码和读出层各自有可训练的参数，解码端只接收图像。"""
    if plan["initialization"] == "default":
        return
    if plan["initialization"] != "spatial":
        raise ValueError("未知的消息初始化方式")
    # 63 张正交空间模板。每个 2×2 单元符号相反，抵消局部一致的亮度偏移。
    # 每个比特分散在 16×16 网格，模板不含任何样本或分发编号。
    project, readout = model.encoder.message.fc, model.decoder.net[-1]
    q = torch.linalg.qr(torch.randn(64, 63), mode="reduced").Q
    signs = torch.tensor([[1.,-1.],[-1.,1.]])
    basis = torch.einsum("ijk,ab->iajbk", q.reshape(8,8,63), signs).reshape(256,63)/2
    polarity = torch.tensor([1.,-1.]*4)
    layout = (polarity[:,None,None]*basis[None]).reshape(2048,63)
    project.weight.copy_(layout*2)
    project.bias.zero_()
    readout.weight.copy_(layout.T/(8**.5))
    readout.bias.zero_()
    # 维持消息到像素、像素到预测的信号尺度。保留各残差块内部的原初始化。
    for module in (model.encoder.merge[0], *model.encoder.out, *model.decoder.net):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, a=.1, nonlinearity="leaky_relu")
            nn.init.zeros_(module.bias)
    # 第一层对等值灰色平面的响应从零开始，卷积核仍可正常学习。
    first = model.decoder.net[0].weight
    first.sub_(first.mean(dim=(1,2,3), keepdim=True))


initialize_precheck = initialize_model  # 兼容已有的预检调用


@dataclass(frozen=True)
class Settings:
    phase: str
    strength: float
    quantization: float
    mse_weight: float
    lr: float
    ssim_weight: float = 0.

    @property
    def small(self):
        return self.phase == "message"

    def embed(self, model, x, bits):
        if self.small:
            return model.embed(x, bits, self.strength, stage_a=True)
        if self.quantization == 1:
            return model.embed(x, bits, self.strength)
        floating = model.embed_float(x, bits, self.strength)
        return torch.lerp(floating, quantize(floating), self.quantization)


PHASE_NAMES = {"message":"浮点读码", "transition":"回写过渡", "final":"原尺寸取整",
               "robust":"混合失真"}


def v3_settings(p, target, phase, completed=0):
    """completed 是本阶段已完成的步数。第 400 步恰好达到目标强度和完整画质权重。"""
    if phase == "message":
        return Settings(phase,p["start_strength"],0.,0.,p["start_lr"])
    if phase == "transition":
        t = (completed+1)/p["transition_steps"]
        return Settings(phase, p["start_strength"]*(1-t)+target*t,
                        min(1.,2*t), p["final_mse_weight"]*max(0.,2*t-1),
                        p["start_lr"]*(1-t)+p["final_lr"]*t)
    if phase != "final":
        raise ValueError(phase)
    return Settings(phase, target, 1., p["final_mse_weight"], p["final_lr"])


class Curriculum:
    """只在一个完整有效批次结束后推进。判定只用训练编号，回读编号不参与。"""
    def __init__(self, plan, strength):
        validate_schedule(plan, strength)
        self.plan = plan
        self.target = strength
        self.phase = "message"
        self.counts = {name:0 for name in ("message","transition","final")}
        self.window = []
        self.streak = 0
        self.status = "running"
        self.skipped = 0

    @property
    def limit(self):
        return sum(self.plan[k] for k in ("warmup_max","transition_steps","final_steps"))

    def current(self):
        if self.status != "running":
            raise RuntimeError("预检已结束")
        return v3_settings(self.plan,self.target,self.phase,self.counts[self.phase])

    def advance(self, ber, skipped=False):
        p = self.plan
        phase = self.phase
        self.counts[phase] += 1
        self.skipped += int(skipped)
        count = self.counts[phase]
        if phase == "message":
            # 溢出导致 AMP 跳过更新时，该窗口不能用于通过预热。
            self.window.append(None if skipped else ber)
            if len(self.window) == p["window"]:
                ok = None not in self.window and sum(self.window)/len(self.window) <= p["max_ber"]
                self.streak = self.streak+1 if ok else 0
                self.window.clear()
                if count >= p["warmup_min"] and self.streak >= p["windows_to_pass"]:
                    self.phase = "transition"
                elif count >= p["warmup_max"]:
                    self.status = "warmup_not_met"
        elif phase == "transition" and count == p["transition_steps"]:
            self.phase = "final"
        elif phase == "final" and count == p["final_steps"]:
            self.status = "completed"

    def summary(self):
        return dict(schedule_status=self.status, phase_steps=self.counts.copy(),
                    skipped_amp_steps=self.skipped, evaluation_strength=self.target)


class FitSchedule:
    """按成功更新数延续阶段进度。正式训练只在轮末依据独立验证集转阶段。"""
    def __init__(self, cfg, stage, completed=0):
        if stage not in ("A","B","C") or type(completed) is not int or completed < 0:
            raise ValueError("正式训练阶段或已完成步数无效")
        self.plan = cfg["fit_plan"]
        self.target = cfg["strength"]
        self.robust_lr = cfg["lr"]["C"]
        self.stage = stage
        self.completed = completed
        self.skipped = 0
        self.status = "running"
        self.recent = deque(maxlen=self.plan["window"]*self.plan["windows_to_pass"])

    @property
    def phase(self):
        if self.stage == "A":
            return "message"
        if self.stage == "B":
            return "transition" if self.completed < self.plan["transition_steps"] else "final"
        return "robust"

    def current(self):
        p = self.plan
        if self.stage != "C":
            return v3_settings(p,self.target,self.phase,self.completed)
        t = min(1., (self.completed+1)/p["robust_ramp_steps"])
        return Settings("robust", self.target, 1.,
                        (1-t)*p["final_mse_weight"]+t*p["robust_mse_weight"],
                        self.robust_lr, t*p["robust_ssim_weight"])

    def advance(self, ber, skipped=False):
        if skipped:
            self.skipped += 1
            self.recent.clear()
            return
        self.completed += 1
        self.recent.append(ber)

    def summary(self):
        p = self.plan
        if self.stage == "A":
            w = p["window"]
            tail = list(self.recent)
            ready = (self.completed >= p["warmup_min"] and len(tail) == self.recent.maxlen
                     and all(sum(tail[j:j+w])/w <= p["max_ber"] for j in range(0,len(tail),w)))
        elif self.stage == "B":
            ready = self.completed >= p["transition_steps"]+p["final_steps"]
        else:
            ready = self.completed >= p["robust_ramp_steps"]
        return dict(stage_updates=self.completed, eligible=ready, skipped_amp_steps=self.skipped)


def gradient_stats(model, limit):
    """调用者必须先解除 AMP 缩放。记录有效批次反传后的梯度，随后裁剪。"""
    layers = (model.encoder.message.fc, model.encoder.out[-2], model.decoder.net[-1])
    # 真实 JPEG 只训练解码器，编码器的 grad 是 None，保留它以避免 AdamW 修改编码器。
    norms = [m.weight.grad.detach().norm() if m.weight.grad is not None
             else m.weight.new_zeros(()) for m in layers]
    total = torch.nn.utils.clip_grad_norm_(model.parameters(), limit)
    values = torch.stack([*norms,total]).cpu().tolist()
    return dict(zip(("grad_message","grad_residual","grad_decoder","grad_total"), values))
