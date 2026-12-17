# -*- coding: utf-8 -*-
"""三条完整流水线：原生 LLM / 标准单语 RAG / 本文框架。"""
import random

import config as cfg
from .generator import ExtractiveGenerator, NativeLLMGenerator, extract_answer
from .retriever import ContrastiveRetriever, MonoRetriever
from .consistency import check_consistency, repair


def _gold_doc(corpus_all, q):
    for d in corpus_all.docs:
        if d["doc_id"] == q["gold_doc"]:
            return d
    return None


def _pack(q, pred, retrieved_docs, cons, repaired, corpus_all):
    """统一封装一条预测记录（幻觉率由 evaluate 用金标文档统一计算）。"""
    gold_doc = _gold_doc(corpus_all, q)
    return {
        "q_id": q["q_id"],
        "topic": q["topic"],
        "attr": q["attr"],
        "pred": pred,
        "gold_answer": q["gold_answer"],
        "gold_doc": q["gold_doc"],
        "retrieved_ids": [d["doc_id"] for d in retrieved_docs],
        "consistency": cons,
        "repaired": repaired,
        "correct": pred.strip() == q["gold_answer"].strip(),
        "gold_doc_zh": gold_doc["zh"] if gold_doc else "",
    }


def run_native(questions, corpus_all, encoder, p_known=None, seed=0):
    """基线①：原生 LLM，完全不做检索。"""
    p_known = cfg.LLM_P_KNOWN if p_known is None else p_known
    gen = NativeLLMGenerator(corpus_all.all_values(), p_known, seed)
    out = []
    for q in questions:
        pred = gen.generate(q["q_zh"], q["gold_answer"])
        cons = check_consistency(pred, [], encoder, cfg.CONSISTENCY_THRESH)
        out.append(_pack(q, pred, [], cons, False, corpus_all))
    return out


def corrupt_zh_query(q_zh, topic, attr, topic_pool, rate, rng):
    """模拟低资源机器翻译的三种典型失效。

    - 实体丢失：只译出属性，主题专有名词被吞掉
    - 属性丢失：只译出主题，属性被吞掉（最致命，检索会命中同主题任意一条）
    - 实体误译：主题译成别的词
    """
    if rng.random() >= rate:
        return q_zh
    r = rng.random()
    if r < 0.40:
        return f"{attr}是什么？"
    if r < 0.80:
        return f"{topic}的是什么？"
    other = rng.choice(topic_pool)
    return f"{other}的{attr}是什么？"


def run_mono(questions, corpus_all, encoder, mt_rate=0.0, seed=1, top_k=1):
    """基线②：标准 RAG —— 机翻后字面检索，无重排、无过滤、无校验。

    注意：机翻质量由 mt_rate 控制。给 mt_rate=0 即「理想机翻」的上界情形，
    这样可以公平地展示：即便机翻完美，缺少校验的分支仍会漏掉幻觉。
    """
    retr = MonoRetriever(corpus_all.docs)
    gen = ExtractiveGenerator()
    rng = random.Random(seed)
    out = []
    for q in questions:
        qz = corrupt_zh_query(q["q_zh"], q["topic"], q["attr"],
                              corpus_all.topics, mt_rate, rng)
        docs = retr.retrieve(qz, top_k=top_k)
        pred = gen.generate(qz, docs)
        cons = check_consistency(pred, docs, encoder, cfg.CONSISTENCY_THRESH)
        out.append(_pack(q, pred, docs, cons, False, corpus_all))
    return out


def run_ours(questions, corpus_all, encoder, cfg_=None,
             retrieval="contrastive", slot_weights=None):
    """本文框架：跨语言对比检索 + 字段感知重排过滤 + 一致性校验。

    retrieval="contrastive" 时用共享语义空间打分；
    retrieval="lexical" 只做字面检索（消融：去对比重排）。
    """
    cfg_ = cfg_ or cfg
    if slot_weights is None:
        slot_weights = cfg_.SLOT_WEIGHTS if cfg_.USE_SLOT_SCORING else (1.0, 0.0, 0.0)

    if retrieval == "lexical":
        lex_retr = MonoRetriever(corpus_all.docs)
    else:
        retr = ContrastiveRetriever(corpus_all.docs, encoder, cfg_.DEVICE,
                                    slot_weights=slot_weights)
    gen = ExtractiveGenerator()
    out = []
    for q in questions:
        if retrieval == "lexical":
            docs = lex_retr.retrieve(q["q_low"], top_k=cfg_.TOP_K)
            sim_map = {}
        else:
            docs, sim_map = retr.retrieve(
                q["q_low"],
                recall_n=cfg_.RECALL_N,
                top_k=cfg_.TOP_K,
                thresh=cfg_.FILTER_THRESH,
            )
        pred = gen.generate(q["q_low"], docs)
        cons = check_consistency(pred, docs, encoder, cfg_.CONSISTENCY_THRESH)
        repaired = False
        if not cons["supported"]:
            pred, cons, repaired = repair(
                pred, docs, encoder, cfg_.CONSISTENCY_THRESH, extractor=extract_answer
            )
        rec = _pack(q, pred, docs, cons, repaired, corpus_all)
        rec["sims"] = sim_map
        out.append(rec)
    return out