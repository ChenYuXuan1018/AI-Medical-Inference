import matplotlib.pyplot as plt

# 设置中文字体（为了图表能显示中文）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 数据准备
algorithms = ['传统加权知识图谱', 'D-S 证据理论融合']
probabilities = [6.6, 45.28]

# 画图
plt.figure(figsize=(7, 5))
# 设置颜色：浅蓝和珊瑚红
bars = plt.bar(algorithms, probabilities, color=['#8ECFC9', '#FF7F50'], width=0.5)

# 在柱子上添加具体的数值标签
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 1, f'{yval}%', ha='center', va='bottom', fontsize=13, fontweight='bold')

# 设置标题和坐标轴
plt.title('对“脑膜炎”的诊断概率/信度对比', fontsize=15)
plt.ylabel('概率 / 信度 (%)', fontsize=12)
plt.ylim(0, 60) # 设置y轴范围更美观

# 显示图表
plt.show()
# 画耗时对比图
plt.figure(figsize=(7, 5))

# 这里使用英文标签，防止代码运行环境缺少中文字体导致乱码
modules = ['Module 1: KG', 'Module 2: Rule', 'Module 3: D-S']
times = [0.364, 0.042, 0.130]

# 画柱子，设置颜色
bars2 = plt.bar(modules, times, color=['#8ECFC9', '#FF7F50', '#82B0D2'], width=0.5)

# 在柱子上写数据标签
for bar in bars2:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.01, f'{yval} ms', ha='center', va='bottom', fontsize=12, fontweight='bold')

# 设置标题和坐标轴
plt.title('Inference Time Comparison (ms)', fontsize=15)
plt.ylabel('Time (ms)', fontsize=12)
plt.ylim(0, 0.45) # 设置y轴最高值为0.45，让柱子看起来比例更好

# 显示图片
plt.show()