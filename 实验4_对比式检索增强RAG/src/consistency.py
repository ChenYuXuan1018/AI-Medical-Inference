# -*- coding: utf-8 -*-
"""事实一致性校验分支（贡献点③）。

对「生成文本」与「检索参考」做语义比对，输出支持度与幻觉提示；
支持度不足时，用语义最贴合的参考段落回填，引导模型修正输出。
"""
import torch


def _support_ratio(answer, passage):
    """答案在参考中的支撑比例（0~1）。

    低资源问答的答案多为短语/数值，中文数值串高度相似
    （「四千七百米」vs「四千四百米」），所以：
    - 精确子串命中 -> 1.0（强证据）
    - 仅字符重合   -> 至多 0.4（弱证据，不足以判为有支撑）
    """
    a = (answer or "").strip()
    p = (passage or "")
    if not a:
        return 0.0
    if a in p:
        return 1.0
    sa = set(ch for ch in a if not ch.isspace())
    sp = set(ch for ch in p if not ch.isspace())
    if not sa:
        return 0.0
    return 0.4 * len(sa & sp) / len(sa)


def check_consistency(answer, passages, encoder, thresh=0.60):
    """返回 {'score','supported','reason'}。

    score = 0.85 × 支撑比例 + 0.15 × 语义相似度（归一化到 0~1）
    """
    if not answer:
        return {"score": 0.0, "supported": False, "reason": "空答案"}
    if not passages:
        return {"score": 0.0, "supported": False, "reason": "无检索参考，无法佐证"}

    texts = [p["zh"] for p in passages]
    with torch.no_grad():
        za = encoder.encode([answer]).cpu()
        zp = encoder.encode(texts).cpu()
    cos = float(torch.matmul(za, zp.t()).max())
    sem = (cos + 1.0) / 2.0                       # 映射到 0~1
    lex = max(_support_ratio(answer, t) for t in texts)

    score = 0.85 * lex + 0.15 * sem
    supported = score >= thresh
    if supported:
        reason = "答案可取到参考中的直接支持"
    elif lex < 0.5:
        reason = "参考中缺乏对应表述，疑似凭空生成"
    else:
        reason = "与参考语义偏离，可能张冠李戴"
    return {"score": round(score, 4), "supported": supported, "reason": reason}


def repair(answer, passages, encoder, thresh=0.60, extractor=None):
    """校验不通过时，用最贴合的参考段落回填并重新校验。

    extractor: 从中文段落中抽取答案跨度的函数，缺省用简单规则。
    """
    report = check_consistency(answer, passages, encoder, thresh)
    if report["supported"] or not passages:
        return answer, report, False

    best, best_sim = None, -1.0
    with torch.no_grad():
        za = encoder.encode([answer or "空"]).cpu()
        for p in passages:
            zp = encoder.encode([p["zh"]]).cpu()
            sim = float(torch.matmul(za, zp.t()))
            if sim > best_sim:
                best_sim, best = sim, p
    if best is None:
        return answer, report, False

    fixed = extractor(best["zh"]) if extractor else best["zh"]
    new_report = check_consistency(fixed, [best], encoder, thresh)
    return fixed, new_report, True