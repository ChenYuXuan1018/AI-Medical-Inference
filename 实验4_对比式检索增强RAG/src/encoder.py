# -*- coding: utf-8 -*-
"""对比式语义编码器 + InfoNCE 损失。

设计：字符 n-gram 哈希袋 -> 两层 MLP -> L2 归一化。
中低资源两种文字被投影到同一 128 维单位球面上，
训练目标就是让「同义异语」的文本在这个球面上靠近。
"""
import hashlib

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharNgramEncoder(nn.Module):
    """轻量双塔编码器（无预训练依赖，CPU 可训）。"""

    def __init__(self, n_buckets=16384, emb_dim=128, hidden=256, ngram=(1, 2, 3)):
        super().__init__()
        self.n_buckets = n_buckets
        self.ngram = tuple(ngram)
        # 关键：这里必须是线性投影（不加 GELU / LayerNorm）。
        # 袋向量是词贡献的叠加，只有线性映射才能保持「句向量 ≈ 各词向量之和」，
        # 从而让词级对齐迁移到训练中没见过的主题句子上。
        # 一旦引入非线性归一化，同一个词单独出现和在句子里出现会被编码成
        # 完全不同的方向，未见主题的检索就会退化到随机。
        self.net = nn.Sequential(
            nn.Linear(n_buckets, emb_dim),
        )
        self.hidden = hidden          # 保留参数以兼容旧调用
        self._cache = {}

    def _bag(self, text):
        hit = self._cache.get(text)
        if hit is not None:
            return hit
        vec = torch.zeros(self.n_buckets, dtype=torch.float32)
        t = (text or "").strip()
        if t:
            for n in self.ngram:
                if len(t) < n:
                    continue
                for i in range(len(t) - n + 1):
                    ng = t[i:i + n]
                    h = int(hashlib.md5(ng.encode("utf-8")).hexdigest()[:8], 16)
                    vec[h % self.n_buckets] += 1.0
            vec = torch.log1p(vec)          # 次线性缩放，抑制高频 n-gram 主导
        self._cache[text] = vec
        return vec

    def forward(self, texts):
        bags = torch.stack([self._bag(t) for t in texts], dim=0)
        device = next(self.parameters()).device
        z = self.net(bags.to(device))
        return F.normalize(z, dim=-1)

    def encode(self, texts):
        return self.forward(list(texts))

    @torch.no_grad()
    def encode_np(self, texts):
        return self.encode(texts).cpu()


def info_nce(anchor, positive, temperature=0.07):
    """对称 InfoNCE：批内其他样本自动成为负例。"""
    logits = anchor @ positive.t() / temperature
    labels = torch.arange(anchor.size(0), device=anchor.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))