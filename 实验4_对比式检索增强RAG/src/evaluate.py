# -*- coding: utf-8 -*-
"""指标计算：回答准确率 / 幻觉率 / 检索召回。

幻觉率的判定用**金标文档**做外部客观校验，与各系统自己的检索无关，
这样三条系统在同一把尺子下可比。
"""
import numpy as np

from .consistency import check_consistency


def compute_metrics(records, encoder, thresh=0.60):
    n = len(records)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "hallucination": 0.0, "recall": None}

    correct = [1.0 if r["correct"] else 0.0 for r in records]

    halluc = []
    for r in records:
        gold = [{"zh": r["gold_doc_zh"]}] if r.get("gold_doc_zh") else []
        chk = check_consistency(r["pred"], gold, encoder, thresh)
        halluc.append(0.0 if chk["supported"] else 1.0)

    has_retrieval = any(r["retrieved_ids"] for r in records)
    if has_retrieval:
        hits = [1.0 if r["gold_doc"] in r["retrieved_ids"] else 0.0 for r in records]
        recall = float(np.mean(hits))
    else:
        recall = None

    return {
        "n": n,
        "accuracy": float(np.mean(correct)) * 100.0,
        "hallucination": float(np.mean(halluc)) * 100.0,
        "recall": None if recall is None else recall * 100.0,
    }


def aggregate(metric_list):
    """把多个随机种子的指标聚合成 mean ± std。"""
    if not metric_list:
        return {"n": 0, "accuracy": 0.0, "hallucination": 0.0, "recall": None}
    out = {"n": metric_list[0]["n"]}
    for key in ("accuracy", "hallucination", "recall"):
        vals = [m[key] for m in metric_list if m[key] is not None]
        if vals:
            out[key] = float(np.mean(vals))
            out[key + "_std"] = float(np.std(vals))
        else:
            out[key] = None
    return out


def format_table(results, show_std=True):
    """把 {系统名: 指标dict} 渲染成对齐的文本表（支持 mean±std）。"""
    head = f"{'系统':<22}{'准确率':>16}{'幻觉率':>16}{'召回@k':>16}"
    lines = [head, "-" * len(head)]

    def cell(m, key):
        if m.get(key) is None:
            return "  -  "
        if show_std and m.get(key + "_std"):
            return f"{m[key]:.1f}±{m[key + '_std']:.1f}"
        return f"{m[key]:.1f}%"

    for name, m in results.items():
        lines.append(f"{name:<22}{cell(m, 'accuracy'):>16}"
                     f"{cell(m, 'hallucination'):>16}{cell(m, 'recall'):>16}")
    return "\n".join(lines)