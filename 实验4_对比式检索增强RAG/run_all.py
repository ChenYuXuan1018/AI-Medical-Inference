# -*- coding: utf-8 -*-
"""一键跑通：训练编码器 -> 四条系统对比 ->（可选）消融 -> 落盘指标/图/案例。

运行：
    python run_all.py                     # 完整跑（约 1 分钟，CPU）
    python run_all.py --seeds 3           # 三种子重复，输出 mean±std
    python run_all.py --ablation          # 追加消融实验（约 +3 分钟）
    python run_all.py --seeds 3 --ablation  # 参赛/答辩用完整版
    python run_all.py --epochs 20         # 快速试跑（数字会偏低，不要用于截图）
"""
import argparse
import json
import os
import random

import numpy as np
import torch

import config as cfg
from src.corpus import build_corpora
from src.train_encoder import train_encoder
from src.systems import run_native, run_mono, run_ours
from src.evaluate import compute_metrics, format_table, aggregate
from src.ablation import run_ablation, format_ablation

SYSTEMS = ["原生 LLM（无检索）", "标准 RAG（理想机翻）",
           "标准 RAG（现实机翻）", "本文框架（对比+校验）"]
OURS = SYSTEMS[3]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _margin(r):
    v = sorted((r.get("sims") or {}).values(), reverse=True)
    return (v[0] - v[1]) if len(v) > 1 else 1.0


def save_figure(results, ablation_rows, path):
    """画对比图；有消融时画左右两个子图。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[跳过绘图] {e}")
        return None

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    if ablation_rows:
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.2))
    else:
        fig, ax0 = plt.subplots(figsize=(9.5, 5.2))
        axes = [ax0]

    # 左图：四条系统对比
    ax = axes[0]
    names = list(results.keys())
    acc = [results[n]["accuracy"] for n in names]
    hal = [results[n]["hallucination"] for n in names]
    rec = [results[n]["recall"] or 0.0 for n in names]
    x = np.arange(len(names))
    w = 0.26
    ax.bar(x - w, acc, w, label="回答准确率")
    ax.bar(x, hal, w, label="幻觉率")
    ax.bar(x + w, rec, w, label="检索召回@k")
    for i, v in enumerate(acc):
        ax.text(i - w, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    for i, v in enumerate(hal):
        ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    for i, v in enumerate(rec):
        ax.text(i + w, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_ylabel("百分比 (%)")
    ax.set_title("低资源场景下四种方案的指标对比")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8, rotation=12)
    ax.set_ylim(0, 112)
    ax.legend(fontsize=8)

    # 右图：消融
    if ablation_rows:
        ax2 = axes[1]
        anames = [r["name"] for r in ablation_rows]
        aacc = [r["accuracy"] for r in ablation_rows]
        ahal = [r["hallucination"] for r in ablation_rows]
        x2 = np.arange(len(anames))
        ax2.bar(x2 - 0.18, aacc, 0.36, label="回答准确率")
        ax2.bar(x2 + 0.18, ahal, 0.36, label="幻觉率")
        for i, v in enumerate(aacc):
            ax2.text(i - 0.18, v + 1, f"{v:.1f}", ha="center", fontsize=8)
        for i, v in enumerate(ahal):
            ax2.text(i + 0.18, v + 1, f"{v:.1f}", ha="center", fontsize=8)
        ax2.set_ylabel("百分比 (%)")
        ax2.set_title("消融实验：逐项拆掉关键部件")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(anames, fontsize=8, rotation=12)
        ax2.set_ylim(0, 112)
        ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    ap.add_argument("--seeds", type=int, default=1, help="重复的随机种子数，>1 时输出 mean±std")
    ap.add_argument("--ablation", action="store_true", help="追加消融实验")
    args = ap.parse_args()

    cfg.EPOCHS = args.epochs
    device = cfg.DEVICE

    print("=" * 62)
    print(" 低资源语言对比式语义约束 RAG 框架")
    print("=" * 62)
    print(f"[环境] device={device} | torch={torch.__version__}")
    print(f"[配置] 训练主题={cfg.N_TRAIN_TOPICS} | epochs={cfg.EPOCHS} | top_k={cfg.TOP_K} "
          f"| 过滤阈值={cfg.FILTER_THRESH} | 字段打分={cfg.USE_SLOT_SCORING} "
          f"| 种子数={args.seeds} | 消融={args.ablation}")

    corpora = build_corpora(cfg.N_TRAIN_TOPICS)
    train_c, test_c, all_c = corpora["train"], corpora["test"], corpora["all"]
    print(f"[语料] 知识库 {len(all_c.docs)} 条文档 | 训练主题 {len(train_c.topics)} "
          f"| 测试主题 {len(test_c.topics)} | 测试问题 {len(test_c.questions)}")

    # ---------- 1. 多种子训练 + 四条系统 ----------
    seeds = [cfg.SEED + 100 * i for i in range(max(1, args.seeds))]
    per_system = {k: [] for k in SYSTEMS}
    last_recs, last_enc = None, None

    for si, sd in enumerate(seeds):
        if len(seeds) > 1:
            print(f"\n----- 随机种子 {sd}（{si + 1}/{len(seeds)}）-----")
        set_seed(sd)
        enc = train_encoder(train_c, cfg, device=device, seed=sd, verbose=(si == 0))
        if si == 0:
            ckpt = os.path.join(cfg.CKPT_DIR, "contrast_encoder.pt")
            torch.save(enc.state_dict(), ckpt)
            print(f"[编码器] 已保存: {ckpt}")

            # 编码器自检：跨语言对齐是否学到（仅首个种子打印）
            from src.retriever import ContrastiveRetriever
            tr_retr = ContrastiveRetriever(train_c.docs, enc, device)
            hit = 0
            for q in train_c.questions:
                docs, _ = tr_retr.retrieve(q["q_low"], cfg.RECALL_N, 1,
                                           cfg.FILTER_THRESH)
                if docs and docs[0]["doc_id"] == q["gold_doc"]:
                    hit += 1
            rate = hit / max(1, len(train_c.questions)) * 100
            print(f"[自检] 训练主题跨语言 Recall@1 = {rate:.1f}%"
                  f"（正常应在 90% 以上；过低说明编码器未学好对齐）")

        qs = test_c.questions
        recs = {}
        recs[SYSTEMS[0]] = run_native(qs, all_c, enc)
        recs[SYSTEMS[1]] = run_mono(qs, all_c, enc, mt_rate=0.0)
        recs[SYSTEMS[2]] = run_mono(qs, all_c, enc, mt_rate=cfg.MT_ERROR_RATE)
        recs[OURS] = run_ours(qs, all_c, enc)

        for k, v in recs.items():
            per_system[k].append(compute_metrics(v, enc, cfg.CONSISTENCY_THRESH))
        last_recs, last_enc = recs, enc

    results = {k: aggregate(v) for k, v in per_system.items()}

    # ---------- 2. 指标表 ----------
    print("\n----- 四条系统对比 -----")
    table = format_table(results, show_std=(len(seeds) > 1))
    print(table)

    # ---------- 3. 一致性校验分支的有效性 ----------
    ours = last_recs[OURS]
    n_bad = sum(1 for r in ours if not r["correct"])
    hit_bad = sum(1 for r in ours if not r["correct"] and _margin(r) < cfg.MIN_MARGIN)
    false_ok = sum(1 for r in ours if r["correct"] and _margin(r) < cfg.MIN_MARGIN)
    print(f"\n----- 校验分支：低置信证据提示（前二名得分差 < {cfg.MIN_MARGIN}）-----")
    print(f"  触发 {hit_bad + false_ok}/{len(ours)} 条 | 命中错例 {hit_bad}/{n_bad} "
          f"| 误报对例 {false_ok}")

    # ---------- 4. 消融（可选）----------
    ablation_rows = []
    if args.ablation:
        print("\n----- 消融实验 -----")
        ablation_rows = run_ablation(corpora, base_encoder=last_enc)
        print(format_ablation(ablation_rows))
        with open(os.path.join(cfg.RESULT_DIR, "ablation.json"), "w",
                  encoding="utf-8") as f:
            json.dump(ablation_rows, f, ensure_ascii=False, indent=2)

    # ---------- 5. 落盘 ----------
    with open(os.path.join(cfg.RESULT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    cases = []
    for k, v in last_recs.items():
        for r in v:
            cases.append({
                "system": k,
                "q_id": r["q_id"],
                "topic": r["topic"],
                "attr": r["attr"],
                "pred": r["pred"],
                "gold": r["gold_answer"],
                "correct": r["correct"],
                "consistency_supported": r["consistency"]["supported"],
                "consistency_score": r["consistency"]["score"],
                "reason": r["consistency"]["reason"],
                "repaired": r["repaired"],
                "retrieved": r["retrieved_ids"],
                "margin": round(_margin(r), 4),
            })
    with open(os.path.join(cfg.RESULT_DIR, "cases.json"), "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)

    img = save_figure(results, ablation_rows,
                      os.path.join(cfg.RESULT_DIR, "comparison.png"))
    print(f"\n[结果] 指标: {os.path.join(cfg.RESULT_DIR, 'metrics.json')}")
    print(f"[结果] 案例: {os.path.join(cfg.RESULT_DIR, 'cases.json')}（全部 {len(cases)} 条）")
    if img:
        print(f"[结果] 图表: {img}")

    # ---------- 6. 定性样例（给报告用）----------
    print("\n----- 本文框架样例（前 3 条）-----")
    for r in last_recs[OURS][:3]:
        print(f"  问题({r['topic']}·{r['attr']}) 预测={r['pred']} "
              f"金标={r['gold_answer']} | 支持度={r['consistency']['score']:.2f} "
              f"| 修正={r['repaired']}")

    bad = [r for r in last_recs[OURS] if not r["correct"]]
    if bad:
        print(f"\n----- 本文框架错误样例（{len(bad)} 条，写局限时用）-----")
        for r in bad:
            print(f"  问题({r['topic']}·{r['attr']}) 预测={r['pred']} "
                  f"金标={r['gold_answer']} | 前二名间隔={_margin(r):.3f}")
    print("\n[完成]")


if __name__ == "__main__":
    main()