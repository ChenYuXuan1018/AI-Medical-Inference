# main.py
from inference_system import KnowledgeGraphEngine, RuleEngine, DSEngine
from kg_data import VALIDATION_QUERIES
from search_core import bfs_search, a_star_search, mcts_search, GA_Optimizer
from visualizer import draw_search_tree, draw_lab2_charts, draw_algorithm_comparison_chart


def run_kg_ds(kg_engine, rule_engine, ds_engine):
    print("\n----- [功能1：多源医疗推理 (无搜索)] -----")
    user_input = input("请输入症状（例如：发热,颈部僵硬）: ").strip()
    if not user_input: return
    parts = user_input.replace('，', ',').split(',')
    user_symptoms = {p.strip() for p in parts if p.strip()}

    kg_engine.diagnose(user_symptoms)
    rule_engine.forward_reasoning(user_symptoms)
    ds_engine.ds_reasoning(user_symptoms)

    print("\n[执行] 正在生成实验二统计图表...")
    draw_lab2_charts()
    input("\n>> 图表展示完毕，按回车键返回...")


def run_auto_comparison():
    print("\n----- [功能2：算法平均指标评测与对比分析] -----")
    print("[执行] 遗传算法(GA)优化中，请稍候...")
    ga = GA_Optimizer()
    best_w = ga.optimize()

    # 累计各算法的指标 (成功次数, 扩展节点总数, 步数总数)
    stats = {
        "BFS": [0, 0, 0], "MCTS": [0, 0, 0],
        "FixedA*": [0, 0, 0], "GAA*": [0, 0, 0], "HybridA*": [0, 0, 0]
    }
    total_q = len(VALIDATION_QUERIES)

    print("\n开始批量测试验证集...")
    for q in VALIDATION_QUERIES:
        # 1. BFS
        p, n = bfs_search(q["start"], q["goal"])
        if p: stats["BFS"][0] += 1; stats["BFS"][1] += n; stats["BFS"][2] += len(p) - 1
        # 2. MCTS
        p, n = mcts_search(q["start"], q["goal"], iterations=50)
        if p: stats["MCTS"][0] += 1; stats["MCTS"][1] += n; stats["MCTS"][2] += len(p) - 1
        # 3. Fixed A*
        p, n = a_star_search(q["start"], q["goal"], [1.0, 1.0])
        if p: stats["FixedA*"][0] += 1; stats["FixedA*"][1] += n; stats["FixedA*"][2] += len(p) - 1
        # 4. GA A*
        p, n = a_star_search(q["start"], q["goal"], best_w)
        if p: stats["GAA*"][0] += 1; stats["GAA*"][1] += n; stats["GAA*"][2] += len(p) - 1
        # 5. Hybrid A*
        p, n = a_star_search(q["start"], q["goal"], best_w, use_llm=True, use_ml=True)
        if p: stats["HybridA*"][0] += 1; stats["HybridA*"][1] += n; stats["HybridA*"][2] += len(p) - 1

    # 打印指标对比表 (对应任务书第5条)
    print("\n" + "=" * 80)
    print(f"{'算法模块':<12} | {'准确率':<8} | {'平均扩展节点数':<12} | {'平均推理步数':<12}")
    print("-" * 80)
    for algo, data in stats.items():
        acc = (data[0] / total_q) * 100
        avg_nodes = data[1] / total_q if total_q else 0
        avg_steps = data[2] / total_q if total_q else 0
        print(f"{algo:<12} | {acc:>5.1f}%   | {avg_nodes:>12.1f}   | {avg_steps:>12.1f}")
    print("=" * 80 + "\n")

    # 挑选最复杂的一个用例画图
    q_hard = VALIDATION_QUERIES[2]
    print(f"👉 可视化展示用例: {q_hard['desc']}")

    _, n_bfs = bfs_search(q_hard["start"], q_hard["goal"])
    _, n_fix = a_star_search(q_hard["start"], q_hard["goal"], [1.0, 1.0])
    _, n_ga = a_star_search(q_hard["start"], q_hard["goal"], best_w)
    p_h, n_h = a_star_search(q_hard["start"], q_hard["goal"], best_w, use_llm=True, use_ml=True, verbose=True)
    _, n_mcts = mcts_search(q_hard["start"], q_hard["goal"], iterations=50)

    print("\n[执行] 正在生成算法性能对比图...")
    real_nodes_data = [n_bfs, n_mcts, n_fix, n_ga, n_h]
    draw_algorithm_comparison_chart(real_nodes_data)
    draw_search_tree(p_h, "混合架构 A* 提取的最优路径")

    input("\n>> 演示完毕，按回车键返回...")


def run_custom_search():
    print("\n----- [功能3：自定义多跳搜索与LLM解释] -----")
    start_node = input("请输入起点实体 (如'发热'): ").strip()
    goal_node = input("请输入目标实体 (如'呼吸机支持'): ").strip()
    if not start_node or not goal_node: return

    ga = GA_Optimizer()
    best_w = ga.optimize()

    print("\n[执行] 混合架构寻找路径中...")
    path, nodes = a_star_search(start_node, goal_node, best_w, use_llm=True, use_ml=True, verbose=True)

    if path:
        print(f"\n>> 成功！扩展了 {nodes} 个节点。")
        print(f">> 路径: {' -> '.join(path)}")

        # 模拟 LLM 自然语言解释 (对应任务书第3条)
        print("\n[LLM 自然语言解释]：")
        print(f"   根据图谱推理，因为患者出现【{start_node}】，")
        for i in range(len(path) - 2):
            print(f"   进而引发了【{path[i + 1]}】，")
        print(f"   最终推导出的解决方案或关联实体为【{goal_node}】。")

        draw_search_tree(path, f"{start_node} 到 {goal_node} 的推理路径")
    else:
        print("\n>> 失败。图谱中没有找到连接这两个实体的路径。")
    input("\n>> 演示完毕，按回车键返回...")


def main():
    print("======================================================")
    print("   医疗 AI 推理系统综合验证平台 (大作业终极版)")
    print("======================================================")

    kg_engine = KnowledgeGraphEngine()
    rule_engine = RuleEngine()
    ds_engine = DSEngine()

    while True:
        print("\n请选择要运行的任务：")
        print("1. 运行多源推理系统并展示前期图表 (KG + D-S)")
        print("2. 运行算法平均指标评测与对比分析 (看大数据表)")
        print("3. 运行自定义多跳问题演示 (含LLM解释)")
        print("exit. 退出")

        choice = input("\n请输入指令 (1/2/3/exit): ").strip()
        if not choice: continue

        if choice == '1':
            run_kg_ds(kg_engine, rule_engine, ds_engine)
        elif choice == '2':
            run_auto_comparison()
        elif choice == '3':
            run_custom_search()
        elif choice.lower() == 'exit':
            print("感谢使用，系统已安全退出。")
            break
        else:
            print("输入无效，请重新输入。")


if __name__ == "__main__":
    main()