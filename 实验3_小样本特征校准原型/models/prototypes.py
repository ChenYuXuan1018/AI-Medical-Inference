# -*- coding: utf-8 -*-
"""
prototypes.py —— 原型计算与距离度量

- compute_prototypes：对支持集按类别取平均，得到每类原型（ProtoNet 标准做法）。
- distance_logits：查询特征到原型的负欧氏距离作为分类 logits。

注意（防数据泄露）：
  原型只能由当前 episode 的支持集（support set）计算，严禁使用查询集
  （query set，即待预测的测试样本）特征反哺原型。真实部署时，预测一张
  新图并不能看到其它待预测样本，用 query 计算原型属于小样本学习中的
  数据泄露，会导致评估虚高、结论不可靠。
"""

import torch


def compute_prototypes(support_feat, support_y, n_way):
    """按类别对支持集特征求平均。

    返回: prototypes, shape [n_way, feat_dim]
    """
    feat_dim = support_feat.size(1)
    prototypes = support_feat.new_zeros(n_way, feat_dim)
    for c in range(n_way):
        mask = support_y == c
        if mask.any():
            prototypes[c] = support_feat[mask].mean(dim=0)
    return prototypes


def distance_logits(query_feat, prototypes):
    """查询特征到原型的负欧氏距离作为分类 logits。"""
    dist = torch.cdist(query_feat, prototypes)  # [Nq, n_way]
    return -dist
