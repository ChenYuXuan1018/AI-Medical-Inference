# -*- coding: utf-8 -*-
"""
calibration.py —— 特征均值方差校准单元（Feature Distribution Calibration, FDC）

针对小样本条件下“支持集/查询集特征分布漂移、类内方差偏大”的问题，
在主干特征之后插入一个轻量校准模块：
- 先做实例级归一化（单张图即可统计均值/方差，推理期同样生效）；
- 再用可学习的通道级缩放与偏置，恢复必要的判别信息；
- 支持三种模式：
    * "mean_var"：均值 + 方差校准（完整）
    * "mean"   ：仅校准均值（去均值，保留原始方差）
    * "none"    ：不校准（恒等映射；不注册仿射参数，保证与“关闭校准”口径一致）
"""

import torch
import torch.nn as nn


class FeatureCalibration(nn.Module):
    def __init__(self, feat_dim, mode="mean_var", eps=1e-5):
        super().__init__()
        self.mode = mode
        self.eps = eps
        # none 模式为恒等映射，不注册可学习仿射参数，避免空挂参数造成口径偏差
        if mode != "none":
            self.gamma = nn.Parameter(torch.ones(feat_dim))
            self.beta = nn.Parameter(torch.zeros(feat_dim))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)

    def forward(self, x):
        if self.mode == "none":
            return x

        # 实例级统计：沿特征维求均值与标准差
        mean = x.mean(dim=1, keepdim=True)
        if self.mode == "mean_var":
            std = x.std(dim=1, keepdim=True)
            x = (x - mean) / (std + self.eps)
        elif self.mode == "mean":
            # 仅去均值，不缩放方差
            x = x - mean
        else:
            raise ValueError(f"未知校准模式: {self.mode}")

        return self.gamma * x + self.beta
