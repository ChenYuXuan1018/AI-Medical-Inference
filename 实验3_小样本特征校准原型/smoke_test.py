# -*- coding: utf-8 -*-
"""
smoke_test.py —— 一键自检（最小规模，CPU 几十秒内跑完）

目的：不跑完整训练，只验证「数据采样 → 三种方法前向 → 损失反传 → 评估 → 图表导出」
整条链路是否通畅。适合刚配好环境后先测一遍。

运行（在项目目录下）：
    python smoke_test.py   # 解释器选 ultralytics 环境
"""

import torch

import config
from dataset import build_datasets
from methods import build_method
from losses import classification_loss
from train import evaluate
from utils import set_seed, log, count_parameters

# 自检用极小规模，覆盖 config 默认值即可
EPISODES = 3


def main():
    set_seed(config.SEED)
    train_s, val_s, test_s, source = build_datasets()
    log(f"[1/4] 数据源: {source} | 设定 {config.N_WAY}-way "
        f"{config.N_SHOT}-shot, query={config.N_QUERY}")

    for name in ["baseline", "maml", "calib_proto"]:
        log(f"\n[2/4] 构建并自检方法: {name}")
        model = build_method(name, n_way=config.N_WAY).to(config.DEVICE)
        log(f"      参数量: {count_parameters(model):.3f} M")

        optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)
        for ep in range(1, EPISODES + 1):
            model.train()
            sx, sy, qx, qy = train_s.sample()
            sx, sy, qx, qy = sx.to(config.DEVICE), sy.to(config.DEVICE), \
                              qx.to(config.DEVICE), qy.to(config.DEVICE)
            optimizer.zero_grad()

            inner_model = None
            if name == "maml":
                logits, inner_model = model.fast_adapt(
                    sx, sy, qx, config.INNER_LR, config.INNER_STEPS)
            else:
                logits = model(sx, sy, qx)
            loss = classification_loss(logits, qy)
            if inner_model is not None:
                outer_grads = torch.autograd.grad(
                    loss, list(inner_model.parameters()), allow_unused=True)
                for p, g in zip(model.parameters(), outer_grads):
                    p.grad = None if g is None else g.detach().clone()
            else:
                loss.backward()
            optimizer.step()
            log(f"      episode {ep}: loss={loss.item():.4f}")

        acc = evaluate(model, test_s, episodes=5)
        log(f"      自检评估准确率: {acc:.2f}%（未充分训练，数值仅用于验证链路）")

    log("\n[3/4] 图表导出测试...")
    from visualize import plot_method_comparison, plot_ablation
    plot_method_comparison({"Baseline": 30.0, "MAML": 35.0, "本文方案": 45.0}, show=False)
    plot_ablation({"A 完整方案": 45.0, "B 去校准": 38.0, "C 仅均值": 40.0, "D 恒等": 39.0}, show=False)

    log("[4/4] 全部自检通过 ✅ 可以运行 main.py 做完整实验。")


if __name__ == "__main__":
    main()
