# -*- coding: utf-8 -*-
"""答案生成器。

三种：
- ExtractiveGenerator：从检索到的参考段落中抽取答案跨度（可复现、零成本，用于主实验）
- NativeLLMGenerator  ：模拟「无检索、只凭参数化记忆作答」的原生 LLM
- APIGenerator        ：接真实大模型（可选，需配置 API Key）

抽取式生成是 RAG 的标准范式之一（extractive RAG），
好处是结果完全可复现，且能把「检索质量」与「生成自由度」解耦，
让幻觉归因更清晰。
"""
import json
import random
import urllib.request


def extract_answer(passage_zh):
    """从「X的Y是Z。」中取出 Z。"""
    t = (passage_zh or "").strip().rstrip("。")
    if "是" in t:
        return t.rsplit("是", 1)[1].strip()
    return t


class ExtractiveGenerator:
    """取第一条参考的答案跨度。"""

    def generate(self, question, passages):
        if not passages:
            return ""
        return extract_answer(passages[0]["zh"])


class NativeLLMGenerator:
    """模拟原生 LLM：参数化记忆覆盖有限，未覆盖时输出看似合理的错误答案。

    p_known 模拟模型「记住」该事实的概率；剩余情况下从候选值池随机取，
    这正是 LLM 事实幻觉的典型成因（流畅但无依据）。
    """

    def __init__(self, values, p_known=0.40, seed=0):
        self.values = sorted(set(values))
        self.p_known = p_known
        self.rng = random.Random(seed)

    def generate(self, question, gold_answer=None):
        if gold_answer is not None and self.rng.random() < self.p_known:
            return gold_answer
        return self.rng.choice(self.values) if self.values else ""


class APIGenerator:
    """接 OpenAI 兼容接口，严格依据参考作答。默认不启用。"""

    PROMPT = (
        "你是严谨的问答助手。只能依据下面给出的参考资料回答，"
        "资料中没有的信息必须回答「无法确定」，禁止编造。\n"
        "问题：{q}\n参考资料：\n{ctx}\n请用一句短语作答。"
    )

    def __init__(self, base_url, model, api_key, timeout=30):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def generate(self, question, passages):
        ctx = "\n".join(f"- {p['zh']}" for p in passages) or "（无）"
        payload = {
            "model": self.model,
            "messages": [{"role": "user",
                          "content": self.PROMPT.format(q=question, ctx=ctx)}],
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()