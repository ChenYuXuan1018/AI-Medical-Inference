# -*- coding: utf-8 -*-
"""编码器训练：三个对比目标联合优化。

1) 词级对齐      ：小规模双语词典，先把两种文字的词拉近
2) 文档级平行    ：同义异语的整段文本互为正例
3) 跨语言检索    ：低资源问题 -> 中文金标文档，批内负例
"""
import random

import torch
import torch.nn.functional as F

from .encoder import CharNgramEncoder, info_nce


def _hard_negative_loss(enc, batch, temp):
    """硬负例对比损失：正例 vs 同主题不同属性的干扰文档。

    把「主题相同、属性不同」的文档作为显式负例，
    迫使编码器在属性粒度上区分，而不是只认出主题。
    """
    qs = [b[0] for b in batch]
    pos = [b[1] for b in batch]
    negs = [b[2] for b in batch]

    maxn = max(len(n) for n in negs)
    neg_flat = []
    for n in negs:
        n = list(n)
        n = n + [n[-1]] * (maxn - len(n))     # 数量对齐时重复末条
        neg_flat.extend(n)

    zq = enc(qs)                              # [B, d]
    zp = enc(pos)                             # [B, d]
    zn = enc(neg_flat).reshape(len(qs), maxn, -1)   # [B, N, d]

    s_pos = (zq * zp).sum(-1, keepdim=True)         # [B, 1]
    s_neg = torch.einsum("bd,bnd->bn", zq, zn)      # [B, N]
    logits = torch.cat([s_pos, s_neg], dim=1) / temp
    labels = torch.zeros(len(qs), dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)


def _batches(items, size, shuffle=True, rng=None):
    items = list(items)
    if shuffle:
        rng = rng or random.Random(0)
        rng.shuffle(items)
    for i in range(0, len(items), size):
        yield items[i:i + size]


def train_encoder(corpus_train, cfg, device="cpu", verbose=True,
                  use_hard_neg=True, cross_neg=True, seed=None,
                  lexicon_all_topics=True):
    """联合训练双语对比编码器。

    use_hard_neg       : 是否使用硬负例目标（消融开关）
    cross_neg          : 硬负例是否加入「同属性不同主题」的跨主题干扰（消融开关）
    seed               : 覆盖 cfg.SEED，用于多种子重复实验
    lexicon_all_topics : 词表是否覆盖测试主题（False 即做泄漏敏感性消融）
    """
    _seed = cfg.SEED if seed is None else seed
    torch.manual_seed(_seed)
    random.seed(_seed)
    rng = random.Random(_seed)

    enc = CharNgramEncoder(cfg.N_BUCKETS, cfg.EMB_DIM, cfg.HIDDEN, cfg.NGRAM).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=cfg.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.EPOCHS)

    word_pairs = corpus_train.word_pairs(all_topics=lexicon_all_topics)
    doc_pairs = corpus_train.doc_pairs()
    ret_pairs = corpus_train.retrieval_pairs()
    triples = corpus_train.hard_negative_triples(cross_topic=cross_neg) \
        if use_hard_neg else []

    if verbose:
        print(f"[编码器] 词对 {len(word_pairs)} | 文档对 {len(doc_pairs)} "
              f"| 检索对 {len(ret_pairs)} | 硬负例 {len(triples)} | 训练 {cfg.EPOCHS} 轮")

    enc.train()
    for epoch in range(1, cfg.EPOCHS + 1):
        total, steps = 0.0, 0

        # --- 1) 词级对齐 ---
        for batch in _batches(word_pairs, cfg.BATCH_SIZE, True, rng):
            zh = [b[0] for b in batch]
            low = [b[1] for b in batch]
            if len(set(zh)) < 2:
                continue
            loss = info_nce(enc(low), enc(zh), cfg.TEMPERATURE)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            steps += 1

        # --- 2) 文档级平行 ---
        for batch in _batches(doc_pairs, cfg.BATCH_SIZE, True, rng):
            zh = [b[0] for b in batch]
            low = [b[1] for b in batch]
            if len(set(zh)) < 2:
                continue
            loss = info_nce(enc(low), enc(zh), cfg.TEMPERATURE)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            steps += 1

        # --- 3) 硬负例对比：同主题不同属性（主目标）---
        for batch in _batches(triples, cfg.BATCH_SIZE, True, rng):
            loss = _hard_negative_loss(enc, batch, cfg.TEMPERATURE)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            steps += 1

        # --- 4) 跨语言检索（批内负例，辅助目标）---
        for batch in _batches(ret_pairs, cfg.BATCH_SIZE, True, rng):
            q_low = [b[0] for b in batch]
            d_zh = [b[1] for b in batch]
            if len(set(d_zh)) < 2:
                continue
            loss = info_nce(enc(q_low), enc(d_zh), cfg.TEMPERATURE)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            steps += 1

        sched.step()
        if verbose and (epoch % 10 == 0 or epoch == 1):
            avg = total / max(1, steps)
            print(f"  [编码器] epoch {epoch:3d}/{cfg.EPOCHS}  loss={avg:.4f}")

    enc.eval()
    return enc