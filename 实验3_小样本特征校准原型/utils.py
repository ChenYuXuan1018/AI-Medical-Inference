# -*- coding: utf-8 -*-
"""
utils.py —— 通用工具：随机种子、指标统计、日志、张量保存/加载。
"""

import os
import random
import time

import numpy as np
import torch

import config


def set_seed(seed=config.SEED):
    """固定随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def accuracy(logits, targets):
    """top-1 准确率（百分比数值）。"""
    pred = logits.argmax(dim=1)
    return (pred == targets).float().mean().item() * 100.0


class MetricMeter:
    """累计一组 episode 的平均准确率与 95% 置信区间。"""

    def __init__(self):
        self.scores = []

    def add(self, acc):
        self.scores.append(acc)

    def mean(self):
        return float(np.mean(self.scores)) if self.scores else 0.0

    def ci95(self):
        if len(self.scores) < 2:
            return 0.0
        return 1.96 * float(np.std(self.scores, ddof=1)) / np.sqrt(len(self.scores))

    def summary(self):
        return f"{self.mean():.2f} ± {self.ci95():.2f}%"


class Timer:
    """简单计时器，用于端侧推理耗时测算。"""

    def __init__(self):
        self.elapsed = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = (time.perf_counter() - self.start) * 1000.0  # ms


def count_parameters(model):
    """统计可训练参数量（单位：M）。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def save_checkpoint(model, name):
    path = os.path.join(config.CHECKPOINT_DIR, f"{name}.pth")
    torch.save(model.state_dict(), path)
    return path


def load_checkpoint(model, name):
    path = os.path.join(config.CHECKPOINT_DIR, f"{name}.pth")
    model.load_state_dict(torch.load(path, map_location=config.DEVICE))
    return model


def log(msg, verbose=True):
    if verbose:
        print(msg, flush=True)
