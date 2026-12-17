package medical;

import java.util.*;

public class MedicalReasoningSystem {

    private static List<TripleWithWeight> kgBase = new ArrayList<>();
    private static Map<String, Double> diseasePrior = new HashMap<>();

    static {
        // ========== 疾病基础发病率 ==========
        diseasePrior.put("流感", 0.70);
        diseasePrior.put("麻疹", 0.40);
        diseasePrior.put("心肌梗死", 0.30);
        diseasePrior.put("脑膜炎", 0.10);
        diseasePrior.put("心绞痛", 0.50);
        diseasePrior.put("胃食管反流", 0.60);
        diseasePrior.put("焦虑发作", 0.45);
        diseasePrior.put("肺栓塞", 0.15);

        // ========== 症状 -> 疾病（带权重） ==========

        // 流感
        kgBase.add(new TripleWithWeight("发热", "症状", "流感", 0.4));
        kgBase.add(new TripleWithWeight("咳嗽", "症状", "流感", 0.6));
        kgBase.add(new TripleWithWeight("乏力", "症状", "流感", 0.5));
        kgBase.add(new TripleWithWeight("肌肉酸痛", "症状", "流感", 0.8));

        // 麻疹
        kgBase.add(new TripleWithWeight("发热", "症状", "麻疹", 0.3));
        kgBase.add(new TripleWithWeight("皮疹", "症状", "麻疹", 0.9));
        kgBase.add(new TripleWithWeight("结膜炎", "症状", "麻疹", 0.8));
        kgBase.add(new TripleWithWeight("咳嗽", "症状", "麻疹", 0.4));

        // 心肌梗死
        kgBase.add(new TripleWithWeight("胸痛", "症状", "心肌梗死", 0.95));
        kgBase.add(new TripleWithWeight("呼吸困难", "症状", "心肌梗死", 0.8));
        kgBase.add(new TripleWithWeight("出汗", "症状", "心肌梗死", 0.7));
        kgBase.add(new TripleWithWeight("恶心", "症状", "心肌梗死", 0.4));
        kgBase.add(new TripleWithWeight("左臂放射痛", "症状", "心肌梗死", 0.9));

        // 脑膜炎
        kgBase.add(new TripleWithWeight("发热", "症状", "脑膜炎", 0.3));
        kgBase.add(new TripleWithWeight("头痛", "症状", "脑膜炎", 0.6));
        kgBase.add(new TripleWithWeight("颈部僵硬", "症状", "脑膜炎", 0.95));
        kgBase.add(new TripleWithWeight("畏光", "症状", "脑膜炎", 0.85));

        // 心绞痛（新增）
        kgBase.add(new TripleWithWeight("胸痛", "症状", "心绞痛", 0.9));
        kgBase.add(new TripleWithWeight("出汗", "症状", "心绞痛", 0.5));
        kgBase.add(new TripleWithWeight("呼吸困难", "症状", "心绞痛", 0.5));
        kgBase.add(new TripleWithWeight("左臂放射痛", "症状", "心绞痛", 0.7));

        // 胃食管反流（新增）
        kgBase.add(new TripleWithWeight("胸痛", "症状", "胃食管反流", 0.5));
        kgBase.add(new TripleWithWeight("恶心", "症状", "胃食管反流", 0.7));
        kgBase.add(new TripleWithWeight("出汗", "症状", "胃食管反流", 0.2));
        kgBase.add(new TripleWithWeight("反酸", "症状", "胃食管反流", 0.9));

        // 焦虑发作（新增）
        kgBase.add(new TripleWithWeight("胸痛", "症状", "焦虑发作", 0.4));
        kgBase.add(new TripleWithWeight("出汗", "症状", "焦虑发作", 0.6));
        kgBase.add(new TripleWithWeight("呼吸困难", "症状", "焦虑发作", 0.6));
        kgBase.add(new TripleWithWeight("恶心", "症状", "焦虑发作", 0.3));
        kgBase.add(new TripleWithWeight("心悸", "症状", "焦虑发作", 0.8));

        // 肺栓塞（新增）
        kgBase.add(new TripleWithWeight("胸痛", "症状", "肺栓塞", 0.7));
        kgBase.add(new TripleWithWeight("呼吸困难", "症状", "肺栓塞", 0.9));
        kgBase.add(new TripleWithWeight("出汗", "症状", "肺栓塞", 0.4));
        kgBase.add(new TripleWithWeight("咯血", "症状", "肺栓塞", 0.85));

        // ========== 疾病 -> 治疗 ==========
        kgBase.add(new TripleWithWeight("流感", "治疗", "奥司他韦", 1.0));
        kgBase.add(new TripleWithWeight("麻疹", "治疗", "隔离休息 + 补充维生素A", 1.0));
        kgBase.add(new TripleWithWeight("心肌梗死", "治疗", "立即呼叫急救 + 服用阿司匹林", 1.0));
        kgBase.add(new TripleWithWeight("脑膜炎", "治疗", "紧急住院 + 抗生素治疗", 1.0));
        kgBase.add(new TripleWithWeight("心绞痛", "治疗", "舌下含服硝酸甘油 + 尽快就医", 1.0));
        kgBase.add(new TripleWithWeight("胃食管反流", "治疗", "抑酸药 + 调整饮食", 1.0));
        kgBase.add(new TripleWithWeight("焦虑发作", "治疗", "心理疏导 + 抗焦虑药物", 1.0));
        kgBase.add(new TripleWithWeight("肺栓塞", "治疗", "立即急诊 + 抗凝治疗", 1.0));

        // ========== ISA 继承 ==========
        kgBase.add(new TripleWithWeight("流感", "ISA", "呼吸道疾病", 1.0));
        kgBase.add(new TripleWithWeight("呼吸道疾病", "ISA", "内科疾病", 1.0));
        kgBase.add(new TripleWithWeight("麻疹", "ISA", "病毒性传染病", 1.0));
        kgBase.add(new TripleWithWeight("心肌梗死", "ISA", "心血管疾病", 1.0));
        kgBase.add(new TripleWithWeight("心绞痛", "ISA", "心血管疾病", 1.0));
        kgBase.add(new TripleWithWeight("脑膜炎", "ISA", "神经系统疾病", 1.0));
        kgBase.add(new TripleWithWeight("胃食管反流", "ISA", "消化系统疾病", 1.0));
        kgBase.add(new TripleWithWeight("焦虑发作", "ISA", "精神心理疾病", 1.0));
        kgBase.add(new TripleWithWeight("肺栓塞", "ISA", "呼吸系统急症", 1.0));
    }

    public static void diagnoseByGraph(Set<String> userSymptoms) {
        System.out.println("\n>>> 开始基于知识图谱进行加权推理...");
        System.out.println(">>> 你输入的症状: " + userSymptoms);

        Map<String, Double> matchedWeight = new HashMap<>();
        Map<String, Double> totalWeight = new HashMap<>();
        Map<String, List<String>> matchedSymptoms = new HashMap<>();

        for (TripleWithWeight t : kgBase) {
            if (t.getRelation().equals("症状")) {
                String symptom = t.getHead();
                String disease = t.getTail();
                double weight = t.getWeight();

                totalWeight.put(disease, totalWeight.getOrDefault(disease, 0.0) + weight);

                if (userSymptoms.contains(symptom)) {
                    matchedWeight.put(disease, matchedWeight.getOrDefault(disease, 0.0) + weight);
                    matchedSymptoms.putIfAbsent(disease, new ArrayList<>());
                    matchedSymptoms.get(disease).add(symptom + "(" + weight + ")");
                }
            }
        }

        if (matchedWeight.isEmpty()) {
            System.out.println(">>> 未匹配到相关疾病。当前支持的症状: " + getAllSymptoms());
            return;
        }

        Map<String, Double> rawScore = new HashMap<>();
        double sumScore = 0.0;

        for (String disease : matchedWeight.keySet()) {
            double prior = diseasePrior.getOrDefault(disease, 0.5);
            double matchRatio = matchedWeight.get(disease) / totalWeight.get(disease);
            double score = prior * matchRatio;
            rawScore.put(disease, score);
            sumScore += score;
        }

        Map<String, Double> probability = new HashMap<>();
        for (Map.Entry<String, Double> e : rawScore.entrySet()) {
            probability.put(e.getKey(), e.getValue() / sumScore * 100);
        }

        List<Map.Entry<String, Double>> sortedList = new ArrayList<>(probability.entrySet());
        sortedList.sort((a, b) -> Double.compare(b.getValue(), a.getValue()));

        System.out.println("\n========== 疾病概率分布（按可能性降序） ==========");
        int rank = 1;
        for (Map.Entry<String, Double> entry : sortedList) {
            String disease = entry.getKey();
            double prob = entry.getValue();

            System.out.printf("\n[第%d可能] %s —— 概率 %.1f%%%n", rank++, disease, prob);
            System.out.println("  基础发病率: " + diseasePrior.get(disease));
            System.out.println("  匹配到的症状: " + matchedSymptoms.get(disease));
            System.out.printf("  症状权重覆盖: %.0f%%%n",
                    matchedWeight.get(disease) / totalWeight.get(disease) * 100);

            for (TripleWithWeight t : kgBase) {
                if (t.getHead().equals(disease) && t.getRelation().equals("治疗")) {
                    System.out.println("  推荐治疗方案: " + t.getTail());
                }
            }

            String current = disease;
            StringBuilder isaChain = new StringBuilder();
            while (true) {
                String parent = null;
                for (TripleWithWeight t : kgBase) {
                    if (t.getHead().equals(current) && t.getRelation().equals("ISA")) {
                        parent = t.getTail();
                        break;
                    }
                }
                if (parent != null) {
                    isaChain.append(" -> ").append(parent);
                    current = parent;
                } else break;
            }
            if (isaChain.length() > 0) {
                System.out.println("  所属类别(ISA): " + disease + isaChain);
            }
        }

        if (!sortedList.isEmpty()) {
            System.out.println("\n>>> 最可能的诊断: " + sortedList.get(0).getKey()
                    + " (概率 " + String.format("%.1f%%", sortedList.get(0).getValue()) + ")");
        }
    }

    private static Set<String> getAllSymptoms() {
        Set<String> symptoms = new TreeSet<>();
        for (TripleWithWeight t : kgBase) {
            if (t.getRelation().equals("症状")) symptoms.add(t.getHead());
        }
        return symptoms;
    }

    public static void main(String[] args) {
        Scanner scanner = new Scanner(System.in);
        System.out.println("==================================================");
        System.out.println("     智慧医疗辅助诊断系统 (加权知识图谱推理)");
        System.out.println("==================================================");
        System.out.println("请输入症状，用逗号或空格分隔（例如：发热,咳嗽）");
        System.out.println("输入 exit 退出。");
        System.out.println("--------------------------------------------------");

        while (true) {
            System.out.print("\n请输入症状: ");
            String input = scanner.nextLine().trim();
            if (input.equalsIgnoreCase("exit")) break;
            if (input.isEmpty()) continue;

            String[] parts = input.split("[,，\\s]+");
            Set<String> userSymptoms = new HashSet<>();
            for (String p : parts) if (!p.isEmpty()) userSymptoms.add(p);

            diagnoseByGraph(userSymptoms);
        }
        scanner.close();
    }
}

class TripleWithWeight {
    private String head;
    private String relation;
    private String tail;
    private double weight;

    public TripleWithWeight(String head, String relation, String tail, double weight) {
        this.head = head;
        this.relation = relation;
        this.tail = tail;
        this.weight = weight;
    }

    public String getHead() { return head; }
    public String getRelation() { return relation; }
    public String getTail() { return tail; }
    public double getWeight() { return weight; }
}