package medical;

/**
 * 语义网络/知识图谱三元组类 (对应笔记 P47)
 * 表示 <头实体, 关系, 尾实体>
 * 关系类型支持：ISA(继承)、症状、治疗、并发症
 */
public class Triple {
    private String head;     // 头实体
    private String relation; // 关系
    private String tail;     // 尾实体

    public Triple(String head, String relation, String tail) {
        this.head = head;
        this.relation = relation;
        this.tail = tail;
    }

    // Getter 方法
    public String getHead() { return head; }
    public String getRelation() { return relation; }
    public String getTail() { return tail; }
}