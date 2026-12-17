# -*- coding: utf-8 -*-
"""消融实验：逐项拆掉本文方案的关键部件，看指标掉多少。

五行设计：
    完整方案            三项都在
    去字段打分          只比整句相似度（w = 1,0,0）
    去对比重排          只做字面检索，不进共享语义空间
    去硬负例            训练时去掉硬负例目标
    词典不覆盖测试主题    词表只覆盖训练主题，模拟「没有该领域词典」

前四行检验方法内部部件的必要性，最后一行是对「词表泄漏」的诚实性检验。
"""
import config as cfg
from .evaluate import compute_metrics
from .systems import run_ours
from .train_encoder import train_encoder


def _row(name, recs, enc, note=""):
    m = compute_metrics(recs, enc, cfg.CONSISTENCY_THRESH)
    return {
        "name": name,
        "accuracy": m["accuracy"],
        "hallucination": m["hallucination"],
        "recall": m["recall"],
        "note": note,
    }


def run_ablation(corpora, base_encoder=None, verbose=True):
    train_c = corpora["train"]
    test_c = corpora["test"]
    all_c = corpora["all"]
    qs = test_c.questions
    rows = []

    # ---- 主编码器（完整训练配置）----
    if base_encoder is None:
        if verbose:
            print("\n[消融] 训练主编码器 ...")
        base_encoder = train_encoder(train_c, cfg, device=cfg.DEVICE, verbose=False)
    enc = base_encoder

    rows.append(_row("完整方案",
                     run_ours(qs, all_c, enc), enc,
                     "字段打分 + 对比重排 + 硬负例 + 校验"))

    rows.append(_row("去字段打分",
                     run_ours(qs, all_c, enc, slot_weights=(1.0, 0.0, 0.0)), enc,
                     "只比整句相似度"))

    rows.append(_row("去对比重排",
                     run_ours(qs, all_c, enc, retrieval="lexical"), enc,
                     "只做字面检索，不进共享语义空间"))

    if verbose:
        print("[消融] 训练无硬负例编码器 ...")
    enc_nohn = train_encoder(train_c, cfg, device=cfg.DEVICE, verbose=False,
                             use_hard_neg=False)
    rows.append(_row("去硬负例", run_ours(qs, all_c, enc_nohn), enc_nohn,
                     "训练目标去掉硬负例"))

    if verbose:
        print("[消融] 训练词典受限编码器 ...")
    enc_nolex = train_encoder(train_c, cfg, device=cfg.DEVICE, verbose=False,
                              lexicon_all_topics=False)
    rows.append(_row("词典不覆盖测试主题", run_ours(qs, all_c, enc_nolex), enc_nolex,
                     "词表只有训练主题，检验泄漏敏感性"))

    return rows


def format_ablation(rows):
    head = f"{'配置':<20}{'准确率':>10}{'幻觉率':>10}{'召回@k':>10}"
    lines = [head, "-" * len(head)]
    for r in rows:
        rec = "  -   " if r["recall"] is None else f"{r['recall']:.1f}%"
        lines.append(f"{r['name']:<20}{r['accuracy']:>9.1f}%"
                     f"{r['hallucination']:>9.1f}%{rec:>10}")
    return "\n".join(lines)