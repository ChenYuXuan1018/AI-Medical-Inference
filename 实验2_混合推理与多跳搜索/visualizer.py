# visualizer.py
import matplotlib.pyplot as plt
import networkx as nx

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def draw_search_tree(path, title="搜索树可视化"):
    if not path: return
    G = nx.DiGraph()
    for i in range(len(path) - 1):
        G.add_edge(path[i], path[i + 1])
    plt.figure(figsize=(8, 5))
    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
    except:
        pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_size=2500, node_color='lightblue',
            font_size=11, arrows=True, arrowsize=20)
    plt.title(title, fontsize=14)
    plt.show()


def draw_lab2_charts():
    plt.figure(figsize=(7, 5))
    algorithms = ['传统加权知识图谱', 'D-S 证据理论融合']
    probabilities = [6.6, 45.28]
    bars = plt.bar(algorithms, probabilities, color=['#8ECFC9', '#FF7F50'], width=0.5)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 1, f'{yval}%', ha='center', va='bottom', fontsize=13)
    plt.title('对“脑膜炎”的诊断概率对比', fontsize=15)
    plt.ylim(0, 60)
    plt.show()

    plt.figure(figsize=(7, 5))
    modules = ['模块1: KG', '模块2: 规则', '模块3: D-S']
    times = [0.364, 0.042, 0.130]
    bars2 = plt.bar(modules, times, color=['#8ECFC9', '#FF7F50', '#82B0D2'], width=0.5)
    for bar in bars2:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.01, f'{yval} ms', ha='center', va='bottom', fontsize=12)
    plt.title('推理模块耗时对比 (ms)', fontsize=15)
    plt.ylim(0, 0.45)
    plt.show()


def draw_algorithm_comparison_chart(nodes_data):
    labels = ['BFS', 'MCTS', '固定A*', 'GA优化A*', '混合架构A*']
    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, nodes_data, color=['gray', '#FF7F50', '#8ECFC9', '#82B0D2', 'green'], width=0.5)

    # 动态设置Y轴上限，防止图太难看
    max_val = max(nodes_data)
    plt.ylim(0, max_val * 1.2)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.5, f'{yval}', ha='center', va='bottom', fontsize=12)
    plt.title('不同搜索算法在多跳问题上的扩展节点数对比', fontsize=14)
    plt.ylabel('扩展节点数', fontsize=12)
    plt.show()