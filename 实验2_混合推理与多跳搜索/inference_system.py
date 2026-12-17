# inference_system.py
import time


# ==========================================
# 模块 1：加权知识图谱推理 (原 Java 逻辑)
# ==========================================
class KnowledgeGraphEngine:
    def __init__(self):
        self.disease_prior = {
            "流感": 0.70, "麻疹": 0.40, "心肌梗死": 0.30, "脑膜炎": 0.10,
            "心绞痛": 0.50, "胃食管反流": 0.60, "焦虑发作": 0.45, "肺栓塞": 0.15
        }
        # 三元组列表: (头实体, 关系, 尾实体, 权重)
        self.kg_base = [
            # 流感
            ("发热", "症状", "流感", 0.4), ("咳嗽", "症状", "流感", 0.6),
            ("乏力", "症状", "流感", 0.5), ("肌肉酸痛", "症状", "流感", 0.8),
            # 麻疹
            ("发热", "症状", "麻疹", 0.3), ("皮疹", "症状", "麻疹", 0.9),
            ("结膜炎", "症状", "麻疹", 0.8), ("咳嗽", "症状", "麻疹", 0.4),
            # 心肌梗死
            ("胸痛", "症状", "心肌梗死", 0.95), ("呼吸困难", "症状", "心肌梗死", 0.8),
            ("出汗", "症状", "心肌梗死", 0.7), ("恶心", "症状", "心肌梗死", 0.4),
            ("左臂放射痛", "症状", "心肌梗死", 0.9),
            # 脑膜炎
            ("发热", "症状", "脑膜炎", 0.3), ("头痛", "症状", "脑膜炎", 0.6),
            ("颈部僵硬", "症状", "脑膜炎", 0.95), ("畏光", "症状", "脑膜炎", 0.85),
            # 心绞痛
            ("胸痛", "症状", "心绞痛", 0.9), ("出汗", "症状", "心绞痛", 0.5),
            ("呼吸困难", "症状", "心绞痛", 0.5), ("左臂放射痛", "症状", "心绞痛", 0.7),
            # 胃食管反流
            ("胸痛", "症状", "胃食管反流", 0.5), ("恶心", "症状", "胃食管反流", 0.7),
            ("出汗", "症状", "胃食管反流", 0.2), ("反酸", "症状", "胃食管反流", 0.9),
            # 焦虑发作
            ("胸痛", "症状", "焦虑发作", 0.4), ("出汗", "症状", "焦虑发作", 0.6),
            ("呼吸困难", "症状", "焦虑发作", 0.6), ("恶心", "症状", "焦虑发作", 0.3),
            ("心悸", "症状", "焦虑发作", 0.8),
            # 肺栓塞
            ("胸痛", "症状", "肺栓塞", 0.7), ("呼吸困难", "症状", "肺栓塞", 0.9),
            ("出汗", "症状", "肺栓塞", 0.4), ("咯血", "症状", "肺栓塞", 0.85),
            # 治疗
            ("流感", "治疗", "奥司他韦", 1.0), ("麻疹", "治疗", "隔离休息", 1.0),
            ("心肌梗死", "治疗", "呼叫急救 + 阿司匹林", 1.0), ("脑膜炎", "治疗", "紧急住院 + 抗生素", 1.0),
            ("心绞痛", "治疗", "硝酸甘油 + 就医", 1.0), ("胃食管反流", "治疗", "抑酸药 + 饮食", 1.0),
            ("焦虑发作", "治疗", "心理疏导", 1.0), ("肺栓塞", "治疗", "急诊 + 抗凝治疗", 1.0),
            # ISA
            ("流感", "ISA", "呼吸道疾病", 1.0), ("呼吸道疾病", "ISA", "内科疾病", 1.0),
            ("麻疹", "ISA", "病毒性传染病", 1.0), ("心肌梗死", "ISA", "心血管疾病", 1.0),
            ("心绞痛", "ISA", "心血管疾病", 1.0), ("脑膜炎", "ISA", "神经系统疾病", 1.0),
            ("胃食管反流", "ISA", "消化系统疾病", 1.0), ("焦虑发作", "ISA", "精神心理疾病", 1.0),
            ("肺栓塞", "ISA", "呼吸系统急症", 1.0)
        ]

    def diagnose(self, user_symptoms):
        print("\n>>> 开始基于知识图谱进行加权推理...")
        matched_weight = {}
        total_weight = {}
        matched_symptoms = {}

        for head, relation, tail, weight in self.kg_base:
            if relation == "症状":
                symptom, disease = head, tail
                total_weight[disease] = total_weight.get(disease, 0.0) + weight
                if symptom in user_symptoms:
                    matched_weight[disease] = matched_weight.get(disease, 0.0) + weight
                    if disease not in matched_symptoms:
                        matched_symptoms[disease] = []
                    matched_symptoms[disease].append(f"{symptom}({weight})")

        if not matched_weight:
            print(">>> 未匹配到相关疾病。")
            return

        raw_score = {}
        sum_score = 0.0
        for disease in matched_weight:
            prior = self.disease_prior.get(disease, 0.5)
            match_ratio = matched_weight[disease] / total_weight[disease]
            score = prior * match_ratio
            raw_score[disease] = score
            sum_score += score

        probabilities = {d: (s / sum_score) * 100 for d, s in raw_score.items()}
        sorted_prob = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)

        print("\n========== 疾病概率分布（按可能性降序） ==========")
        for rank, (disease, prob) in enumerate(sorted_prob, 1):
            print(f"\n[第{rank}可能] {disease} —— 概率 {prob:.1f}%")
            print(f"  匹配到的症状: {matched_symptoms[disease]}")
            print(f"  症状权重覆盖: {matched_weight[disease] / total_weight[disease] * 100:.0f}%")
            for h, r, t, w in self.kg_base:
                if h == disease and r == "治疗":
                    print(f"  推荐治疗方案: {t}")


# ==========================================
# 模块 2：正向规则演绎推理 (确定性)
# ==========================================
class RuleEngine:
    def __init__(self):
        # 规则: (前提条件集合, 结论, 置信度)
        self.rules = [
            ({"发热", "咳嗽", "乏力"}, "呼吸道感染", 0.85),
            ({"胸痛", "左臂放射痛"}, "心血管急症", 0.90),
            ({"头痛", "颈部僵硬"}, "脑膜炎风险", 0.95),
            ({"胸痛"}, "高危胸痛预警(需排查心梗)", 0.80),
            ({"发热", "颈部僵硬"}, "疑似中枢神经系统感染", 0.88)
        ]

    def forward_reasoning(self, user_symptoms):
        print("\n>>> [确定性推理] 启动正向规则演绎引擎...")
        matched = False
        for conditions, conclusion, confidence in self.rules:
            if conditions.issubset(user_symptoms):
                print(
                    f"  [命中规则] 因为您有 {list(conditions)}，所以得出确定性结论: {conclusion} (置信度: {confidence})")
                matched = True
        if not matched:
            print("  [确定性推理结果] 未命中确切规则。")


# ==========================================
# 模块 3：D-S 证据理论 (不确定性优化)
# ==========================================
class DSEngine:
    def __init__(self):
        self.theta = "未知疾病"

    def combine_bpa(self, m1, m2):
        result = {}
        total = 0.0
        for h1, v1 in m1.items():
            for h2, v2 in m2.items():
                val = v1 * v2
                if h1 == self.theta:
                    target = h2
                elif h2 == self.theta:
                    target = h1
                elif h1 == h2:
                    target = h1
                else:
                    continue  # 冲突证据忽略

                result[target] = result.get(target, 0.0) + val
                total += val

        if total > 0:
            result = {k: v / total for k, v in result.items()}
        return result

    def ds_reasoning(self, user_symptoms):
        print("\n>>> [不确定性推理-DS证据理论] 启动多源证据融合...")
        evidences = []

        if "发热" in user_symptoms:
            evidences.append({"流感": 0.6, self.theta: 0.4})
        if "胸痛" in user_symptoms:
            evidences.append({"心肌梗死": 0.7, self.theta: 0.3})
        if "颈部僵硬" in user_symptoms:
            evidences.append({"脑膜炎": 0.8, self.theta: 0.2})

        if not evidences:
            print("  未提取到有效证据。")
            return

        combined = evidences[0]
        for ev in evidences[1:]:
            combined = self.combine_bpa(combined, ev)

        sorted_belief = sorted([(k, v) for k, v in combined.items() if k != self.theta], key=lambda x: x[1],
                               reverse=True)
        for disease, belief in sorted_belief:
            print(f"    -> {disease} 的置信度: {belief * 100:.2f}%")