# -*- coding: utf-8 -*-
"""
losses.py —— 损失函数

- classification_loss：交叉熵分类损失（episode 内查询集分类）。
- distribution_alignment：分布对齐正则项。
  小样本下支持集与查询集存在特征分布漂移；正则项约束两边的
  特征均值与方差（二阶统计量）尽可能接近，缓解域偏移。
  这里用可解释的均值/方差差异，避免引入额外的核方法依赖。
"""

import torch
import torch.nn.functional as F


def classification_loss(logits, targets):
    return F.cross_entropy(logits, targets)


def distribution_alignment(support_feat, query_feat, eps=1e-5):
    """支持集与查询集的二阶分布对齐损失。

    返回: 均值差异 + 方差差异（均为标量）
    """
    s_mean, q_mean = support_feat.mean(dim=0), query_feat.mean(dim=0)
    s_var = support_feat.var(dim=0, unbiased=False)
    q_var = query_feat.var(dim=0, unbiased=False)
    mean_diff = F.mse_loss(s_mean, q_mean)
    var_diff = F.mse_loss(s_var, q_var)
    return mean_diff + var_diff


def total_loss(logits, targets, support_feat, query_feat,
               lambda_align=0.1):
    """总损失 = 分类损失 + λ × 分布对齐正则项。"""
    cls = classification_loss(logits, targets)
    align = distribution_alignment(support_feat, query_feat)
    return cls + lambda_align * align, cls, align
