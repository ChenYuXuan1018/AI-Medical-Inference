# -*- coding: utf-8 -*-
"""无头批量跑批：方法对比 + 消融 + 部署，结果落盘到 results/。"""
import os
import json
import matplotlib
matplotlib.use("Agg")  # 无界面后端，不弹窗阻塞

import torch
import config
from dataset import build_datasets
from train import train_method, evaluate_with_ci, evaluate
from ablation import run_ablation
from deploy import deployment_report
from visualize import plot_method_comparison, plot_ablation, plot_training_curve
from utils import set_seed, log


def main():
    set_seed(config.SEED)
    log(f"[设备] {config.DEVICE} | torch {torch.__version__} | cuda={torch.cuda.is_available()}")
    train_s, val_s, test_s, source = build_datasets()
    log(f"[数据] 数据源={source} 设定={config.N_WAY}-way {config.N_SHOT}-shot query={config.N_QUERY}")

    summary = {"device": config.DEVICE, "source": source, "methods": {}, "ablation": {}, "deploy": {}}

    # 1. 三方法对比
    method_names = {
        "baseline": "原型基线(ProtoNet)",
        "maml": "元学习 MAML",
        "calib_proto": "校准+静态原型(本文)",
    }
    results, ci, histories = {}, {}, {}
    for key, label in method_names.items():
        model, history = train_method(key, train_s, val_s, episodes=config.EPISODES)
        acc, half = evaluate_with_ci(model, test_s, episodes=100)
        results[label] = round(acc, 2)
        ci[label] = round(half, 2)
        histories[key] = history
        summary["methods"][label] = {"acc": round(acc, 2), "ci95": round(half, 2)}
        log(f"[对比] {label}: {acc:.2f} ± {half:.2f}%")

    plot_method_comparison(results, ci, show=False)
    plot_training_curve(histories["calib_proto"], show=False)

    # 2. 消融
    log("\n----- 消融实验 -----")
    ablation = run_ablation(train_s, val_s, test_s, episodes=config.EPISODES)
    ablation = {k: round(v, 2) for k, v in ablation.items()}
    summary["ablation"] = ablation
    for k, v in ablation.items():
        log(f"  {k}: {v:.2f}%")
    plot_ablation(ablation, show=False)

    # 3. 部署评估
    from methods import build_method
    dep_model = build_method("calib_proto", n_way=config.N_WAY).to(config.DEVICE)
    sample = torch.randn(1, config.IN_CHANNELS, config.IMG_SIZE, config.IMG_SIZE).to(config.DEVICE)
    report = deployment_report(dep_model, "calib_proto", sample)
    summary["deploy"] = report

    # 落盘指标
    with open(os.path.join(config.RESULT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log("\n[完成] 结果已保存到 results/ 目录")


if __name__ == "__main__":
    main()
