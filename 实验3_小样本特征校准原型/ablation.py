# -*- coding: utf-8 -*-
import config
from methods import CalibProtoModel
from train import train_method, evaluate
from utils import set_seed

def _run_config(train_sampler, val_sampler, test_sampler, use_calibration, calibration_mode, episodes=config.EPISODES):
    set_seed(config.SEED)
    model = CalibProtoModel(n_way=config.N_WAY, use_calibration=use_calibration, calibration_mode=calibration_mode).to(config.DEVICE)
    train_method("calib_proto", train_sampler, val_sampler, episodes=episodes, model=model, verbose=False)
    return evaluate(model, test_sampler, episodes=100)

def run_ablation(train_sampler, val_sampler, test_sampler, episodes=config.EPISODES):
    results = {}
    results["A 完整方案(均值+方差校准)"] = _run_config(train_sampler, val_sampler, test_sampler, True, "mean_var", episodes)
    results["B 去校准(仅静态原型)"] = _run_config(train_sampler, val_sampler, test_sampler, False, "none", episodes)
    results["C 校准=仅均值"] = _run_config(train_sampler, val_sampler, test_sampler, True, "mean", episodes)
    results["D 不校准(恒等)"] = _run_config(train_sampler, val_sampler, test_sampler, True, "none", episodes)
    return results