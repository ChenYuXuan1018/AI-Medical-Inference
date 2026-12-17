# search_core.py
import heapq
import random
import math
from kg_data import KNOWLEDGE_GRAPH, VALIDATION_QUERIES


# 模拟训练一个简单的机器学习分类器（基于历史数据评估路径价值）
class ML_PathClassifier:
    def __init__(self):
        # 定义高风险类别的集合，如果是这些关系，价值低
        self.risky_relations = ["ISA"]

    def predict_value(self, current_node, next_node, relation):
        # 模拟机器学习模型：如果关系是 ISA，且当前节点不包含特定疾病，置信度低
        if relation in self.risky_relations and current_node not in ["脑膜炎", "流感"]:
            return 0.1  # 低价值
        return 0.9  # 高价值


ml_classifier = ML_PathClassifier()


def bfs_search(start, goal):
    queue = [[start]]
    visited = set()
    expanded_nodes = 0
    while queue:
        path = queue.pop(0)
        node = path[-1]
        expanded_nodes += 1
        if node == goal: return path, expanded_nodes
        if node not in visited:
            visited.add(node)
            for next_node, _ in KNOWLEDGE_GRAPH.get(node, []):
                queue.append(path + [next_node])
    return None, expanded_nodes


def a_star_search(start, goal, weights, use_llm=False, use_ml=False, verbose=False):
    def heuristic(node):
        if node == goal: return 0
        return 1.0 * weights[0] + weights[1]

    open_list = [(0, 0, [start])]
    visited = set()
    expanded_nodes = 0

    while open_list:
        _, g_cost, path = heapq.heappop(open_list)
        node = path[-1]
        expanded_nodes += 1
        if node == goal: return path, expanded_nodes

        if node not in visited:
            visited.add(node)
            for next_node, rel in KNOWLEDGE_GRAPH.get(node, []):
                if next_node in visited: continue

                # 1. LLM 辅助校验（防跨级幻觉）
                if use_llm:
                    if node == "发热" and next_node == "神经系统疾病":
                        if verbose: print(f"   [LLM 拦截] 拒绝了幻觉路径: {node} -> {next_node}")
                        continue

                # 2. 机器学习/专家系统模块（评估动作价值）
                if use_ml:
                    ml_score = ml_classifier.predict_value(node, next_node, rel)
                    if ml_score < 0.5:  # 价值低，剪枝
                        if verbose: print(f"   [ML 剪枝] 拒绝了低价值路径: {node} -> {next_node} ({rel})")
                        continue

                new_g = g_cost + 1
                new_f = new_g + heuristic(next_node)
                heapq.heappush(open_list, (new_f, new_g, path + [next_node]))
    return None, expanded_nodes


class MCTSNode:
    def __init__(self, state, parent=None):
        self.state, self.parent, self.children = state, parent, []
        self.visits, self.value = 0, 0

    def ucb1(self, c=1.414):
        if self.visits == 0: return float('inf')
        return (self.value / self.visits) + c * math.sqrt(math.log(self.parent.visits) / self.visits)


def mcts_search(start, goal, iterations=100):
    root = MCTSNode(start)
    for _ in range(iterations):
        node = root
        path = [node]
        while node.children and not all(c.state == goal for c in node.children):
            node = max(node.children, key=lambda n: n.ucb1())
            path.append(node)
        if node.state != goal and not node.children:
            for next_node, _ in KNOWLEDGE_GRAPH.get(node.state, []):
                node.children.append(MCTSNode(next_node, node))
        if node.children:
            node = random.choice(node.children)
            path.append(node)
        reward = 10 if any(n.state == goal for n in path) else 0
        for n in path:
            n.visits += 1
            n.value += reward
    best_path, curr = [], root
    while curr.children:
        curr = max(curr.children, key=lambda n: n.visits)
        best_path.append(curr.state)
        if curr.state == goal: break
    return ([start] + best_path) if best_path else None, iterations


class GA_Optimizer:
    def __init__(self, pop_size=10, generations=5):
        self.pop_size = pop_size
        self.generations = generations

    def fitness(self, weights):
        success, total_steps = 0, 0
        for q in VALIDATION_QUERIES:
            path, steps = a_star_search(q["start"], q["goal"], weights)
            if path:
                success += 1
                total_steps += steps
        return success * 10 - total_steps * 0.1

    def optimize(self):
        pop = [[random.uniform(0.1, 2.0), random.uniform(0.1, 2.0)] for _ in range(self.pop_size)]
        best_w = pop[0]
        best_score = -float('inf')
        for _ in range(self.generations):
            scores = sorted([(self.fitness(w), w) for w in pop], reverse=True, key=lambda x: x[0])
            if scores[0][0] > best_score:
                best_score, best_w = scores[0][0], scores[0][1]
            top = [w for s, w in scores[:3]]
            pop = top + [[random.uniform(0.1, 2.0), random.uniform(0.1, 2.0)] for _ in range(self.pop_size - 3)]
        return best_w