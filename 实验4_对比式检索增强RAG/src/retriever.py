# -*- coding: utf-8 -*-
"""检索模块：字面召回（BM25 简化版）+ 对比式重排 + 噪声过滤。

两条检索路线：
- MonoRetriever     ：标准 RAG 做法，机翻后字面检索，取 top-1，不重排不过滤
- ContrastiveRetriever：本文做法，先召回再在共享语义空间里对比重排，阈值过滤噪声
"""
import math

import numpy as np
import torch


def tokenize(text):
    """中文按单字 + 相邻二元组切分，对两种文字都适用。"""
    t = (text or "").strip()
    toks = [ch for ch in t if not ch.isspace()]
    for i in range(len(t) - 1):
        if not (t[i].isspace() or t[i + 1].isspace()):
            toks.append(t[i:i + 2])
    return toks


class BM25:
    """轻量 BM25，用于一阶段字面召回。"""

    def __init__(self, docs_texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs_tokens = [tokenize(t) for t in docs_texts]
        self.N = len(self.docs_tokens)
        self.avgdl = (sum(len(d) for d in self.docs_tokens) / self.N) if self.N else 0.0
        self.tfs = []
        df = {}
        for toks in self.docs_tokens:
            tf = {}
            for w in toks:
                tf[w] = tf.get(w, 0) + 1
            self.tfs.append(tf)
            for w in tf:
                df[w] = df.get(w, 0) + 1
        self.idf = {
            w: math.log(1.0 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()
        }

    def scores(self, query):
        out = np.zeros(self.N, dtype=np.float32)
        for w in tokenize(query):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i in range(self.N):
                f = self.tfs[i].get(w, 0)
                if f == 0:
                    continue
                dl = len(self.docs_tokens[i])
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
                out[i] += idf * f * (self.k1 + 1) / denom
        return out


class MonoRetriever:
    """标准 RAG：先机器翻译成中文，再字面检索，直接取 top-k，无重排与过滤。"""

    def __init__(self, docs):
        self.docs = docs
        self.bm25 = BM25([d["zh"] for d in docs])

    def retrieve(self, q_zh, top_k=1):
        s = self.bm25.scores(q_zh)
        idx = np.argsort(-s)[:top_k]
        return [self.docs[int(i)] for i in idx if s[i] > 0]


class ContrastiveRetriever:
    """本文方案：一阶段召回 -> 字段感知的对比重排 -> 低相似度噪声过滤。

    重排不是拿整句相似度直接排序，而是把查询拆成「主题槽 + 属性槽」，
    分别与文档的主题字段、属性字段比对后加权：
        score = w_full·sim(整句) + w_topic·sim(主题槽) + w_attr·sim(属性槽)
    因为低资源句子模板固定（X的Y是什么？），按「的」切分即可拿到两个槽位。
    这样同属性不同主题、同主题不同属性两类混淆都能被压下去。
    """

    def __init__(self, docs, encoder, device="cpu", slot_weights=(0.5, 0.25, 0.25)):
        self.docs = docs
        self.encoder = encoder
        self.device = device
        self.slot_weights = tuple(slot_weights)
        self.bm25 = BM25([d["zh"] for d in docs])
        with torch.no_grad():
            self.doc_emb = encoder.encode([d["zh"] for d in docs]).cpu()
            self.doc_topic_emb = encoder.encode([d["topic"] for d in docs]).cpu()
            self.doc_attr_emb = encoder.encode([d["attr"] for d in docs]).cpu()

    @staticmethod
    def split_slots(q_low):
        """把「X的Y是什么？」拆成 (X, Y)；拆不出来返回 None。"""
        if "的" not in (q_low or ""):
            return None
        head, rest = q_low.split("的", 1)
        attr = rest.replace("是什么？", "").replace("是什么?", "").strip("？? ")
        if not head or not attr:
            return None
        return head, attr

    def _score(self, q_low):
        """返回全库打分向量。"""
        wf, wt, wa = self.slot_weights
        with torch.no_grad():
            zq = self.encoder.encode([q_low]).cpu()
            sims = torch.matmul(zq, self.doc_emb.t()).squeeze(0)
            slots = self.split_slots(q_low)
            if slots and (wt > 0 or wa > 0):
                head, attr = slots
                zh = self.encoder.encode([head]).cpu()
                za = self.encoder.encode([attr]).cpu()
                sims = (wf * sims
                        + wt * torch.matmul(zh, self.doc_topic_emb.t()).squeeze(0)
                        + wa * torch.matmul(za, self.doc_attr_emb.t()).squeeze(0))
        return sims.numpy()

    def retrieve(self, q_low, recall_n=20, top_k=3, thresh=0.25):
        sims = self._score(q_low)

        # --- 一阶段：字面召回 ∪ 语义召回 ---
        # 跨语言时字面分几乎全是噪声（中低资源只共享「的」「是」这类虚词），
        # 所以不能拿它当硬过滤，只能与语义召回取并集，由二阶段裁决。
        n = len(self.docs)
        k = min(recall_n, n)
        lex = self.bm25.scores(q_low)
        lex_top = np.argsort(-lex)[:k]
        sem_top = np.argsort(-sims)[:k]
        cand = np.unique(np.concatenate([lex_top, sem_top]))

        # --- 二阶段：共享语义空间里的对比式重排 + 噪声过滤 ---
        order = cand[np.argsort(-sims[cand])]
        kept = [int(i) for i in order if sims[i] >= thresh][:top_k]
        if not kept:                       # 全部低于阈值时保底取最高一条
            kept = [int(order[0])] if len(order) else []

        docs_out = [self.docs[i] for i in kept]
        sim_map = {self.docs[i]["doc_id"]: float(sims[i]) for i in kept}
        return docs_out, sim_map