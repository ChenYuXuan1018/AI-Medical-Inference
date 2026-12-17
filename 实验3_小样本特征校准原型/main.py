# -*- coding: utf-8 -*-
import torch
import config
from dataset import build_datasets
from train import train_method, evaluate_with_ci, evaluate
from ablation import run_ablation
from deploy import deployment_report
from visualize import plot_method_comparison, plot_ablation, plot_training_curve
from utils import set_seed, log
from methods import build_method

METHOD_NAMES = {
    "baseline": "原型基线(ProtoNet)",
    "maml": "元学习 MAML",
    "calib_proto": "校准+静态原型(本文)",
}

def _prepare():
    train_s, val_s, test_s, source = build_datasets()
    log(f"[数据] 数据源: {source} | 设定: {config.N_WAY}-way {config.N_SHOT}-shot, query={config.N_QUERY}")
    return train_s, val_s, test_s

def run_method_comparison(train_s, val_s, test_s, episodes=config.EPISODES):
    results, ci, histories = {}, {}, {}
    for key, label in METHOD_NAMES.items():
        model, history = train_method(key, train_s, val_s, episodes=episodes)
        acc, half = evaluate_with_ci(model, test_s, episodes=100)
        results[label], ci[label], histories[key] = acc, half, history
        log(f"[对比] {label}: {acc:.2f} ± {half:.2f}%")
    plot_method_comparison(results, ci)
    if "calib_proto" in histories: plot_training_curve(histories["calib_proto"])
    return results, ci

def run_ablation_study(train_s, val_s, test_s, episodes=config.EPISODES):
    log("\n----- 消融实验 -----")
    results = run_ablation(train_s, val_s, test_s, episodes=episodes)
    for k, v in results.items(): log(f"  {k}: {v:.2f}%")
    plot_ablation(results)
    return results

def run_deployment(train_s, test_s):
    model = build_method("calib_proto", n_way=config.N_WAY).to(config.DEVICE)
    sample = torch.randn(1, config.IN_CHANNELS, config.IMG_SIZE, config.IMG_SIZE).to(config.DEVICE)
    return deployment_report(model, "calib_proto", sample)

def main():
    set_seed(config.SEED)
    train_s, val_s, test_s = _prepare()

    while True:
        print("\n" + "="*54 + "\n   小样本医疗影像推断实验平台\n" + "="*54)
        print("1. 三种方法训练对比\n2. 消融实验\n3. 端侧部署评估\n4. 一键跑完\nexit. 退出")
        choice = input("\n请输入指令 (1/2/3/4/exit): ").strip()
        if not choice: continue

        if choice == "1": run_method_comparison(train_s, val_s, test_s)
        elif choice == "2": run_ablation_study(train_s, val_s, test_s)
        elif choice == "3": run_deployment(train_s, test_s)
        elif choice == "4":
            run_method_comparison(train_s, val_s, test_s)
            run_ablation_study(train_s, val_s, test_s)
            run_deployment(train_s, test_s)
        elif choice.lower() == "exit": break
        else: print("输入无效。")

if __name__ == "__main__":
    main()