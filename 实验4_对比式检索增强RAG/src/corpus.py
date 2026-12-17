# -*- coding: utf-8 -*-
"""双语低资源知识库构建。

两种模式
--------
1) synthetic（默认，开箱即用）
   内置 24 个主题的事实库，中文侧是知识库唯一可检索的文本；
   低资源侧由「构造式词表」生成 —— 每个中文词通过哈希映射到一个
   由固定音节表拼出的伪词，双向唯一。两种文字没有任何字面重叠，
   所以跨语言检索必须依赖编码器学到的语义对齐，无法靠字符串匹配蒙对。

2) json（真实数据，见 README）
   从 data/pairs.json 读取 {zh, low} 平行语料，替换掉内置事实库。

重要声明
--------
synthetic 模式用于验证框架链路与方法有效性，其绝对指标不代表真实语言上的表现。
报告与答辩中必须注明「基于构造式平行语料」，结论指向框架正确性。
"""
import hashlib
import random

# ============================================================
# 1. 内置事实库：主题 -> {属性: 取值}
# ============================================================
FACTS = {
    "高原红细胞增多症": {
        "常见诱因": "慢性缺氧",
        "典型症状": "头晕乏力",
        "诊断依据": "血红蛋白升高",
        "防治措施": "缓慢适应海拔",
    },
    "高原肺水肿": {
        "诱发因素": "快速登高",
        "早期表现": "干咳胸闷",
        "急救措施": "立即吸氧",
        "高危人群": "初入高原者",
    },
    "包虫病": {
        "传播途径": "接触犬只",
        "高发地区": "牧区",
        "首选药物": "阿苯达唑",
        "预防措施": "定期驱虫",
    },
    "雪盲症": {
        "主要病因": "紫外线灼伤",
        "典型症状": "畏光流泪",
        "紧急处理": "避光休息",
        "防护手段": "佩戴墨镜",
    },
    "高原脑水肿": {
        "主要诱因": "急性缺氧",
        "首发症状": "剧烈头痛",
        "治疗原则": "尽快下撤",
        "辅助手段": "高压氧舱",
    },
    "藏红花": {
        "主要产地": "克什米尔",
        "采收季节": "秋季",
        "主要成分": "藏红花素",
        "储存要求": "避光干燥",
    },
    "青稞": {
        "适宜海拔": "三千米以上",
        "主要用途": "制作糌粑",
        "生长期": "一百二十天",
        "耐寒特性": "抗低温",
    },
    "冬虫夏草": {
        "生长环境": "高寒草甸",
        "主要产区": "青藏高原",
        "采收时间": "五六月",
        "保存方法": "阴凉干燥",
    },
    "牦牛": {
        "主要分布": "青藏高原",
        "耐寒机制": "厚密长毛",
        "产奶季节": "夏季",
        "主要用途": "驮运与产奶",
    },
    "布达拉宫": {
        "建造年代": "公元七世纪",
        "建筑高度": "一百一十七米",
        "所在城市": "拉萨",
        "建筑风格": "藏式宫堡",
    },
    "纳木错": {
        "湖面海拔": "四千七百米",
        "所属山脉": "念青唐古拉",
        "湖水类型": "咸水湖",
        "最佳季节": "夏季",
    },
    "羊卓雍错": {
        "湖面海拔": "四千四百米",
        "湖水类型": "淡水湖",
        "所在地区": "山南",
        "主要景观": "湖光山色",
    },
    "珠穆朗玛峰": {
        "海拔高度": "八千八百米",
        "所属山脉": "喜马拉雅",
        "最佳登山季": "春季",
        "首登年份": "一九五三年",
    },
    "茶马古道": {
        "起点地区": "云南",
        "主要货物": "茶叶与马匹",
        "历史时期": "唐宋",
        "主要通道": "横断山区",
    },
    "唐卡": {
        "主要材质": "矿物颜料",
        "制作工艺": "手工绘制",
        "常见题材": "宗教人物",
        "保存要求": "防潮避光",
    },
    "藏医药浴": {
        "主要原料": "五味甘露",
        "适应症状": "关节疼痛",
        "疗法类别": "外治疗法",
        "申报年份": "二零一八年",
    },
    "雅鲁藏布江": {
        "发源地区": "喜马拉雅北麓",
        "流经地区": "藏南谷地",
        "主要支流": "拉萨河",
        "出境名称": "布拉马普特拉河",
    },
    "酥油茶": {
        "主要原料": "砖茶与酥油",
        "制作方式": "反复搅打",
        "主要功效": "御寒提神",
        "常见场合": "待客",
    },
    "格萨尔王传": {
        "体裁类别": "英雄史诗",
        "流传地区": "青藏高原",
        "传承方式": "民间说唱",
        "篇幅规模": "百万行",
    },
    "藏历新年": {
        "历法体系": "藏历",
        "主要习俗": "吃切玛",
        "节庆时长": "十五天",
        "常见活动": "赛马",
    },
    "羌塘草原": {
        "所在地区": "藏北",
        "平均海拔": "四千五百米",
        "主要动物": "藏羚羊",
        "气候类型": "高寒气候",
    },
    "藏羚羊": {
        "主要栖息地": "可可西里",
        "迁徙季节": "夏季",
        "保护级别": "国家一级",
        "主要威胁": "栖息地破碎",
    },
    "高山栎": {
        "分布海拔": "三千米上下",
        "主要用途": "薪柴",
        "生长特点": "生长缓慢",
        "生态作用": "水土保持",
    },
    "藏纸": {
        "主要原料": "狼毒草",
        "主要特点": "防虫耐折",
        "产地地区": "尼木",
        "传统用途": "经书书写",
    },
}

# ============================================================
# 2. 构造式低资源词表
# ============================================================
_SYL = ["ka", "lo", "mi", "tu", "ne", "sa", "ri", "po", "da", "gu",
        "ve", "zo", "ha", "ji", "xu", "me", "ni", "bo", "ro", "te"]
_LEX = {}      # 中文词 -> 低资源词
_USED = {}     # 低资源词 -> 中文词（保证映射唯一）


def low_word(zh_word):
    """把中文词映射成唯一的低资源伪词（确定性、可逆、无字面重叠）。"""
    if zh_word in _LEX:
        return _LEX[zh_word]
    base = int(hashlib.md5(("low::" + zh_word).encode("utf-8")).hexdigest(), 16)
    k = 0
    while True:
        h = base + k * 7919
        s = "".join(_SYL[(h // (20 ** i)) % 20] for i in range(3))
        if s not in _USED or _USED[s] == zh_word:
            break
        k += 1
    _LEX[zh_word] = s
    _USED[s] = zh_word
    return s


def make_doc_zh(topic, attr, value):
    return f"{topic}的{attr}是{value}。"


def make_doc_low(topic, attr, value):
    return f"{low_word(topic)}的{low_word(attr)}是{low_word(value)}。"


def make_q_zh(topic, attr):
    return f"{topic}的{attr}是什么？"


def make_q_low(topic, attr):
    return f"{low_word(topic)}的{low_word(attr)}是什么？"


# ============================================================
# 3. 语料对象
# ============================================================
class BilingualCorpus:
    """一个主题划分的平行语料：知识库文档 + 问答对。"""

    def __init__(self, facts=None, topics=None):
        self.facts = facts or FACTS
        self.topics = topics if topics is not None else list(self.facts.keys())

        # 全局稳定编号：不管传入哪些主题，同一 (主题, 属性) 的文档编号永远一致，
        # 避免不同子集各自从 d000 重新编号造成 id 冲突。
        self._global_order = {}
        _i = 0
        for _t, _av in self.facts.items():
            for _a in _av:
                self._global_order[(_t, _a)] = _i
                _i += 1

        self.docs = []
        self.questions = []
        for topic in self.topics:
            for attr, value in self.facts[topic].items():
                doc_id = f"d{self._global_order[(topic, attr)]:03d}"
                self.docs.append({
                    "doc_id": doc_id,
                    "topic": topic,
                    "attr": attr,
                    "value": value,
                    "zh": make_doc_zh(topic, attr, value),
                    "low": make_doc_low(topic, attr, value),
                })
        # 每条事实生成一个低资源语言提问
        doc_map = {(d["topic"], d["attr"]): d for d in self.docs}
        for i, d in enumerate(self.docs):
            self.questions.append({
                "q_id": f"q{i:03d}",
                "topic": d["topic"],
                "attr": d["attr"],
                "q_zh": make_q_zh(d["topic"], d["attr"]),
                "q_low": make_q_low(d["topic"], d["attr"]),
                "gold_doc": d["doc_id"],
                "gold_doc_zh": d["zh"],
                "gold_answer": d["value"],
            })
        self._doc_map = doc_map

    def __len__(self):
        return len(self.docs)

    # ---- 供训练使用 ----
    def doc_pairs(self):
        """文档级平行对 (中文, 低资源)。"""
        return [(d["zh"], d["low"]) for d in self.docs]

    def question_pairs(self):
        """查询级平行对 (低资源问题, 中文问题)。"""
        return [(q["q_low"], q["q_zh"]) for q in self.questions]

    def retrieval_pairs(self):
        """跨语言检索对 (低资源问题, 中文金标文档)。"""
        return [(q["q_low"], q["gold_doc_zh"]) for q in self.questions]

    def hard_negative_triples(self, cross_topic=False):
        """硬负例三元组：(低资源问题, 金标文档, [干扰文档])。

        两类干扰，难度依次升高：
        - 同主题不同属性：共享主题词，只能靠属性区分
        - 同属性不同主题（cross_topic=True）：只差主题词，
          正好对应「测试主题没见过的词」这一失效模式
        """
        by_topic = {}
        by_attr = {}
        for d in self.docs:
            by_topic.setdefault(d["topic"], []).append(d)
            by_attr.setdefault(d["attr"], []).append(d)

        triples = []
        for q in self.questions:
            gold = self._doc_map[(q["topic"], q["attr"])]
            negs = [d["zh"] for d in by_topic[q["topic"]]
                    if d["doc_id"] != gold["doc_id"]]
            if cross_topic:
                negs += [d["zh"] for d in by_attr[q["attr"]]
                         if d["topic"] != q["topic"]]
            if negs:
                triples.append((q["q_low"], gold["zh"], negs))
        return triples

    def word_pairs(self, all_topics=True):
        """词级对齐对。

        说明：默认覆盖**整个领域词汇**（低资源场景下双语词典通常可得），
        而知识库文档与问答对按主题切分 —— 测试主题的文档与问答在训练中完全不可见。

        all_topics=False 时词典只覆盖训练主题，用于做「词典泄漏敏感性」消融：
        这时测试主题的低资源词模型从未见过，指标会明显下降。
        """
        words = set()
        for topic, attr_val in self.facts.items():
            if not all_topics and topic not in self.topics:
                continue
            words.add(topic)
            for attr, value in attr_val.items():
                words.add(attr)
                words.add(value)
        return [(w, low_word(w)) for w in sorted(words)]

    def all_values(self):
        vals = set()
        for topic in self.topics:
            vals.update(self.facts[topic].values())
        return sorted(vals)


def build_corpora(n_train_topics=16, facts=None):
    """按主题切分训练集 / 测试集（测试主题在训练中完全不可见）。"""
    facts = facts or FACTS
    all_topics = list(facts.keys())
    train_topics = all_topics[:n_train_topics]
    test_topics = all_topics[n_train_topics:]
    return {
        "train": BilingualCorpus(facts, train_topics),
        "test": BilingualCorpus(facts, test_topics),
        "all": BilingualCorpus(facts, all_topics),
    }