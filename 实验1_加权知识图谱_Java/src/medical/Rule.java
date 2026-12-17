package medical;

import java.util.Set;

/**
 * 产生式规则类 (对应笔记 P36)
 * 表示 IF (条件集合) THEN (结论) 置信度
 */
public class Rule {
    private Set<String> conditions; // IF 前提条件集合
    private String conclusion;      // THEN 结论
    private double confidence;      // 规则置信度

    public Rule(Set<String> conditions, String conclusion, double confidence) {
        this.conditions = conditions;
        this.conclusion = conclusion;
        this.confidence = confidence;
    }

    // Getter 方法
    public Set<String> getConditions() { return conditions; }
    public String getConclusion() { return conclusion; }
    public double getConfidence() { return confidence; }
}