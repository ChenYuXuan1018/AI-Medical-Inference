# -*- coding: utf-8 -*-
"""跑实验前的自检：把「数据泄漏 / 编号错乱 / 映射冲突」这类静默 bug 挡在训练之前。

这些检查不训练模型，1 秒内跑完，但能挡掉三类最容易导致「指标看起来离谱」的问题：
    1) doc_id 在不同子集里重新编号，导致金标对不上
    2) 测试主题的文档混进训练集（泄漏）
    3) 低资源词表映射不唯一，或两种文字存在字面重叠（那跨语言检索就白做了）

用法：
    python selfcheck.py
"""
import sys

import config as cfg
from src.corpus import build_corpora, low_word

FAIL = []
WARN = []


def check(cond, msg):
    if cond:
        print(f"  [通过] {msg}")
    else:
        print(f"  [失败] {msg}")
        FAIL.append(msg)


def warn(cond, msg):
    if not cond:
        print(f"  [警告] {msg}")
        WARN.append(msg)


def main():
    corpora = build_corpora(cfg.N_TRAIN_TOPICS)
    train_c, test_c, all_c = corpora["train"], corpora["test"], corpora["all"]

    print("=" * 58)
    print(" 项目自检")
    print("=" * 58)

    # ---- 1. 编号一致性 ----
    print("\n[1] 文档编号")
    ids = [d["doc_id"] for d in all_c.docs]
    check(len(ids) == len(set(ids)), f"全库 doc_id 唯一（{len(ids)} 条）")

    sub_ids = [d["doc_id"] for d in train_c.docs] + [d["doc_id"] for d in test_c.docs]
    check(len(sub_ids) == len(set(sub_ids)), "训练集与测试集 doc_id 不重叠")

    mismatched = 0
    for d in train_c.docs + test_c.docs:
        twin = next((x for x in all_c.docs
                     if x["topic"] == d["topic"] and x["attr"] == d["attr"]), None)
        if twin is None or twin["doc_id"] != d["doc_id"]:
            mismatched += 1
    check(mismatched == 0, f"同一(主题,属性)在子集与全库中编号一致（错配 {mismatched}）")

    # ---- 2. 划分是否泄漏 ----
    print("\n[2] 训练 / 测试划分")
    tr_topics, te_topics = set(train_c.topics), set(test_c.topics)
    check(not (tr_topics & te_topics),
          f"训练主题与测试主题无交集（{len(tr_topics)} / {len(te_topics)}）")

    tr_texts = set(d["zh"] for d in train_c.docs)
    leak = [d["doc_id"] for d in test_c.docs if d["zh"] in tr_texts]
    check(not leak, f"测试文档原文未出现在训练集（泄漏 {len(leak)} 条）")

    # ---- 3. 跨语言文字是否真的不重叠 ----
    print("\n[3] 双语表示")
    overlap = 0
    for d in all_c.docs:
        # 模板自带的连接词「的」「是」「。」不算泄漏，剥掉后再检查
        body = d["low"].replace("的", "").replace("是", "").replace("。", "")
        if any("\u4e00" <= ch <= "\u9fff" for ch in body):
            overlap += 1
    check(overlap == 0, f"低资源侧不含汉字（{overlap} 条异常）")

    zh_only = sum(1 for d in all_c.docs
                  if any(ch.isascii() and ch.isalpha() for ch in d["zh"]))
    warn(zh_only == 0, f"中文侧混入拉丁字母（{zh_only} 条），会削弱「无字面重叠」的前提")

    mapping = {}
    conflict = 0
    for d in all_c.docs:
        for w in (d["topic"], d["attr"], d["value"]):
            lw = low_word(w)
            if lw in mapping and mapping[lw] != w:
                conflict += 1
            mapping[lw] = w
    check(conflict == 0, f"低资源词映射双向唯一（冲突 {conflict} 处）")

    # ---- 4. 问答对完整性 ----
    print("\n[4] 问答对")
    all_ids = set(d["doc_id"] for d in all_c.docs)
    missing = [q["q_id"] for q in test_c.questions if q["gold_doc"] not in all_ids]
    check(not missing, f"测试问题的金标文档均可在全库定位（缺失 {len(missing)}）")

    bad_ans = [q["q_id"] for q in all_c.questions
               if q["gold_answer"] not in q["gold_doc_zh"]]
    check(not bad_ans, f"金标答案均出现在金标文档中（不匹配 {len(bad_ans)}）")

    dup_val = {}
    for d in all_c.docs:
        dup_val.setdefault(d["value"], []).append(d["doc_id"])
    reused = {v: ids_ for v, ids_ in dup_val.items() if len(ids_) > 2}
    warn(not reused,
         f"{len(reused)} 个答案值被 3 条以上文档共用，幻觉率判定会偏宽松")

    # ---- 5. 规模 ----
    print("\n[5] 规模")
    check(len(all_c.docs) >= 50, f"知识库文档 {len(all_c.docs)} 条")
    check(len(test_c.questions) >= 30, f"测试问题 {len(test_c.questions)} 道")

    print("\n" + "=" * 58)
    if FAIL:
        print(f" 自检未通过：{len(FAIL)} 项失败")
        for m in FAIL:
            print(f"   - {m}")
        return 1
    print(f" 自检通过（警告 {len(WARN)} 项）")
    return 0


if __name__ == "__main__":
    sys.exit(main())