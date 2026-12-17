# -*- coding: utf-8 -*-
"""全局配置：所有可调参数集中在这里，改一处即可复现。"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULT_DIR = os.path.join(BASE_DIR, "results")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
for _d in (DATA_DIR, RESULT_DIR, CKPT_DIR):
    os.makedirs(_d, exist_ok=True)

SEED = 42
DEVICE = "cpu"          # 轻量模型，CPU 即可；有显卡可改 "cuda"

# ---------------- 编码器 ----------------
N_BUCKETS = 16384       # 字符 n-gram 哈希桶数
EMB_DIM = 128           # 共享语义空间维度
NGRAM = (1, 2, 3)
HIDDEN = 256

# ---------------- 检索 ----------------
RECALL_N = 20           # 一阶段字面召回候选数
TOP_K = 3               # 最终送入生成的参考文档数
FILTER_THRESH = 0.25    # 对比重排的噪声过滤阈值（低于此相似度丢弃）
USE_SLOT_SCORING = True # 字段感知重排：整句 + 主题槽 + 属性槽
SLOT_WEIGHTS = (0.5, 0.25, 0.25)   # (整句, 主题槽, 属性槽)

# ---------------- 编码器训练 ----------------
EPOCHS = 80
BATCH_SIZE = 32
LR = 3e-3
TEMPERATURE = 0.07      # InfoNCE 温度系数
N_TRAIN_TOPICS = 16     # 前 16 个主题训练，后 8 个主题测试（跨主题泛化）

# ---------------- 一致性校验 ----------------
CONSISTENCY_THRESH = 0.60   # 支持度低于该值判为幻觉
MIN_MARGIN = 0.02           # 检索前二名得分差低于此值 -> 证据冲突，输出低置信提示

# ---------------- 单语 RAG 基线的机翻噪声 ----------------
# 低资源语言机器翻译的典型失效是「实体丢失 / 实体误译」，
# 这里按该比例模拟，用来体现标准 RAG 直接迁移的真实代价。
MT_ERROR_RATE = 0.45

# ---------------- 原生 LLM 模拟 ----------------
LLM_P_KNOWN = 0.40      # 参数化记忆的覆盖率（模拟 LLM 记住了多少事实）

# ---------------- 可选：接真实大模型（默认关闭） ----------------
USE_REAL_LLM = False
LLM_BASE_URL = "https://api.openai.com/v1"
LLM_MODEL = "gpt-4o-mini"
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")