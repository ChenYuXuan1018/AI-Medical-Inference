# -*- coding: utf-8 -*-
"""
deploy.py —— 端侧部署评估

端侧推理范式：图片 -> 特征提取器(embed) -> 与离线预计算的原型算距离 -> 分类。
因此部署导出的是**特征提取器**（单张图进、特征向量出），而不是依赖支持集/
查询集三参数的整个 episode 模型，避免 TorchScript 动态分支追踪报错。

评估内容：
  1. 统计参数量、FLOPs 估算（按卷积/线性层粗估）；
  2. 单张特征提取耗时(ms)与吞吐(FPS)；
  3. 导出 TorchScript 特征提取器；可选导出 ONNX。
"""

import os
import time

import torch
import torch.nn as nn

import config
from utils import count_parameters, log


class FeatureExtractor(nn.Module):
    """封装模型的 embed 接口为标准单输入/单输出模块，便于端侧导出。"""

    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.calibration = getattr(model, "calibration", None)
        self.use_calibration = getattr(model, "use_calibration", False)

    def forward(self, x):
        feat = self.backbone(x)
        if self.use_calibration and self.calibration is not None:
            feat = self.calibration(feat)
        return feat


def measure_latency(extractor, sample_input, runs=100, warmup=10):
    """测量单张特征提取耗时(ms)与吞吐(FPS)。"""
    extractor.eval()
    with torch.no_grad():
        for _ in range(warmup):
            extractor(sample_input)
        t0 = time.perf_counter()
        for _ in range(runs):
            extractor(sample_input)
        total = time.perf_counter() - t0
    avg_ms = total / runs * 1000.0
    fps = runs / total if total > 0 else 0.0
    return avg_ms, fps


def estimate_flops(extractor, sample_input):
    """粗估算 FLOPs（乘加次数），仅作量级参考。"""
    total = 0
    for m in extractor.modules():
        if isinstance(m, torch.nn.Conv2d):
            out_h = sample_input.shape[-1]
            out_w = sample_input.shape[-1]
            kernel_ops = m.kernel_size[0] * m.kernel_size[1] * m.in_channels
            total += kernel_ops * m.out_channels * out_h * out_w
        elif isinstance(m, torch.nn.Linear):
            total += m.in_features * m.out_features
    return total / 1e6  # MFLOPs


def export_torchscript(extractor, name):
    """导出 TorchScript 特征提取器，供端侧加载。"""
    scripted = torch.jit.script(extractor)
    path = os.path.join(config.CHECKPOINT_DIR, f"{name}_extractor_scripted.pt")
    scripted.save(path)
    return path


def try_export_onnx(extractor, sample_input, name):
    """尝试导出 ONNX（需安装 onnx 包；不可用时跳过）。"""
    try:
        path = os.path.join(config.CHECKPOINT_DIR, f"{name}_extractor.onnx")
        torch.onnx.export(extractor, sample_input, path,
                          input_names=["input"], output_names=["feature"],
                          opset_version=11)
        return path
    except Exception as e:
        log(f"[deploy] ONNX 导出跳过: {e}")
        return None


def deployment_report(model, name, sample_input):
    """生成部署评估报告字典并打印。"""
    extractor = FeatureExtractor(model).to(config.DEVICE).eval()
    params = count_parameters(extractor)
    mflops = estimate_flops(extractor, sample_input)
    avg_ms, fps = measure_latency(extractor, sample_input)

    report = {
        "model": name,
        "params(M)": round(params, 3),
        "MFLOPs": round(mflops, 2),
        "latency(ms)": round(avg_ms, 3),
        "FPS": round(fps, 1),
    }
    log("\n===== 端侧部署评估报告（特征提取器） =====")
    for k, v in report.items():
        log(f"  {k}: {v}")

    script_path = export_torchscript(extractor, name)
    log(f"  TorchScript 特征提取器已导出: {script_path}")
    onnx_path = try_export_onnx(extractor, sample_input, name)
    if onnx_path:
        log(f"  ONNX 特征提取器已导出: {onnx_path}")
    return report
