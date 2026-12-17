# -*- coding: utf-8 -*-
import torch
import config
from methods import build_method
from losses import total_loss, classification_loss
from utils import set_seed, accuracy, MetricMeter, log, count_parameters

def _episode_train_step(model, method_name, sx, sy, qx, qy, optimizer):
    optimizer.zero_grad()
    inner_model = None
    if method_name == "maml":
        logits_q, inner_model = model.fast_adapt(sx, sy, qx, config.INNER_LR, config.INNER_STEPS)
        loss = classification_loss(logits_q, qy)
    else:
        logits_q = model(sx, sy, qx)
        s_feat = model.embed(sx) if hasattr(model, "embed") else None
        q_feat = model.embed(qx) if hasattr(model, "embed") else None
        if s_feat is not None and q_feat is not None:
            loss, _, _ = total_loss(logits_q, qy, s_feat, q_feat, config.LAMBDA_ALIGN)
        else:
            loss = classification_loss(logits_q, qy)

    if inner_model is not None:
        # 一阶 MAML：查询损失对克隆参数求梯度，作为元参数的一阶梯度回拷
        outer_grads = torch.autograd.grad(
            loss, list(inner_model.parameters()), allow_unused=True)
        for p, g in zip(model.parameters(), outer_grads):
            p.grad = None if g is None else g.detach().clone()
    else:
        loss.backward()

    optimizer.step()
    return logits_q, loss

def train_method(method_name, train_sampler, val_sampler, episodes=config.EPISODES, model=None, verbose=True):
    set_seed(config.SEED)
    if model is None:
        model = build_method(method_name, n_way=config.N_WAY).to(config.DEVICE)
    else:
        model = model.to(config.DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    history = {"episode": [], "train_acc": [], "val_acc": []}
    best_val = -1.0
    log(f"\n===== 训练方法: {method_name} | 参数量 {count_parameters(model):.3f} M =====", verbose)

    for ep in range(1, episodes + 1):
        model.train()
        sx, sy, qx, qy = train_sampler.sample()
        sx, sy, qx, qy = sx.to(config.DEVICE), sy.to(config.DEVICE), qx.to(config.DEVICE), qy.to(config.DEVICE)
        logits_q, loss = _episode_train_step(model, method_name, sx, sy, qx, qy, optimizer)

        if ep % 50 == 0 or ep == 1:
            acc = accuracy(logits_q, qy)
            history["episode"].append(ep)
            history["train_acc"].append(acc)
            log(f"  [{method_name}] episode {ep}/{episodes}  train_acc={acc:.2f}%  loss={loss.item():.4f}", verbose)

        if ep % config.VAL_EVERY == 0:
            val_acc = evaluate(model, val_sampler, episodes=20, verbose=False)
            history["val_acc"].append(val_acc)
            log(f"  [{method_name}] 验证集准确率: {val_acc:.2f}%", verbose)
            if val_acc > best_val:
                best_val = val_acc

    log(f"===== {method_name} 最佳验证准确率: {best_val:.2f}% =====", verbose)
    return model, history

def evaluate(model, sampler, episodes=200, verbose=False):
    model.eval()
    meter = MetricMeter()
    with torch.no_grad():
        for _ in range(episodes):
            sx, sy, qx, qy = sampler.sample()
            sx, sy, qx, qy = sx.to(config.DEVICE), sy.to(config.DEVICE), qx.to(config.DEVICE), qy.to(config.DEVICE)
            logits = model(sx, sy, qx)
            meter.add(accuracy(logits, qy))
    if verbose: log(f"评估结果: {meter.summary()}")
    return meter.mean()

def evaluate_with_ci(model, sampler, episodes=200):
    model.eval()
    meter = MetricMeter()
    with torch.no_grad():
        for _ in range(episodes):
            sx, sy, qx, qy = sampler.sample()
            sx, sy, qx, qy = sx.to(config.DEVICE), sy.to(config.DEVICE), qx.to(config.DEVICE), qy.to(config.DEVICE)
            logits = model(sx, sy, qx)
            meter.add(accuracy(logits, qy))
    return meter.mean(), meter.ci95()