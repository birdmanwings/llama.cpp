#!/usr/bin/env python3
"""
嵌入向量可视化演示
帮助理解词嵌入的概念和相似性计算
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from sklearn.manifold import TSNE

# 设置中文字体（macOS）
rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
rcParams['axes.unicode_minus'] = False

def cosine_similarity(v1, v2):
    """计算余弦相似度"""
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))


def demo_1_simple_embedding():
    """演示1: 简单的2D嵌入可视化"""
    print("=" * 60)
    print("演示1: 2D 词嵌入可视化")
    print("=" * 60)
    
    # 创建简单的2D嵌入（实际是高维，这里简化为2D便于可视化）
    words = {
        # 动物类
        'cat': np.array([0.8, 0.6]),
        'dog': np.array([0.7, 0.7]),
        'bird': np.array([0.6, 0.5]),
        
        # 水果类
        'apple': np.array([-0.7, 0.6]),
        'banana': np.array([-0.8, 0.5]),
        'orange': np.array([-0.6, 0.7]),
        
        # 工具类
        'hammer': np.array([0.5, -0.8]),
        'screwdriver': np.array([0.6, -0.7]),
        'wrench': np.array([0.7, -0.6]),
        
        # 情感词
        'happy': np.array([-0.5, -0.5]),
        'sad': np.array([-0.6, -0.6]),
    }
    
    # 绘制
    plt.figure(figsize=(10, 10))
    
    for word, vec in words.items():
        plt.scatter(vec[0], vec[1], s=200, alpha=0.6)
        plt.annotate(word, (vec[0], vec[1]), 
                    fontsize=12, ha='center', va='bottom')
        # 画箭头从原点到词
        plt.arrow(0, 0, vec[0]*0.9, vec[1]*0.9, 
                 head_width=0.05, alpha=0.3, color='gray')
    
    plt.xlim(-1, 1)
    plt.ylim(-1, 1)
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    plt.grid(True, alpha=0.3)
    plt.title('词嵌入的2D可视化（简化）\n相似的词在空间中距离近', fontsize=14)
    plt.xlabel('维度 1 (可能编码某种语义特征)', fontsize=10)
    plt.ylabel('维度 2 (可能编码另一种语义特征)', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('embedding_2d_visualization.png', dpi=150)
    print("✓ 保存图片: embedding_2d_visualization.png")
    print()
    
    # 计算一些相似度
    print("相似度计算：")
    print(f"cat vs dog:    {cosine_similarity(words['cat'], words['dog']):.3f}  ← 都是动物，很相似")
    print(f"cat vs apple:  {cosine_similarity(words['cat'], words['apple']):.3f}  ← 完全不同类别")
    print(f"cat vs hammer: {cosine_similarity(words['cat'], words['hammer']):.3f}")
    print()
    print(f"apple vs banana: {cosine_similarity(words['apple'], words['banana']):.3f}  ← 都是水果")
    print(f"hammer vs wrench: {cosine_similarity(words['hammer'], words['wrench']):.3f}  ← 都是工具")
    print()


def demo_2_similarity_matrix():
    """演示2: 相似度矩阵热力图"""
    print("=" * 60)
    print("演示2: 词语相似度矩阵")
    print("=" * 60)
    
    # 创建一些8维嵌入（更接近实际）
    np.random.seed(42)
    
    # 手工设计一些嵌入，让相似的词更接近
    embeddings = {
        'Hello': np.array([0.8, 0.2, -0.5, 0.3, 0.7, -0.2, 0.6, 0.1]),
        'Hi': np.array([0.7, 0.3, -0.4, 0.2, 0.8, -0.1, 0.5, 0.2]),  # 与Hello相似
        'Goodbye': np.array([0.6, -0.2, -0.3, 0.4, 0.5, 0.1, 0.7, -0.1]),
        
        'cat': np.array([0.5, 0.8, -0.3, 0.1, 0.2, 0.6, -0.4, 0.3]),
        'dog': np.array([0.6, 0.7, -0.2, 0.2, 0.1, 0.5, -0.3, 0.4]),  # 与cat相似
        
        'table': np.array([-0.3, 0.4, 0.8, -0.5, 0.6, 0.2, 0.1, -0.4]),
        'chair': np.array([-0.2, 0.5, 0.7, -0.4, 0.5, 0.3, 0.2, -0.3]),  # 与table相似
        
        'run': np.array([0.3, -0.6, 0.4, 0.7, -0.2, 0.8, 0.1, 0.5]),
        'jump': np.array([0.4, -0.5, 0.3, 0.8, -0.1, 0.7, 0.2, 0.6]),  # 与run相似
    }
    
    words = list(embeddings.keys())
    n = len(words)
    
    # 计算相似度矩阵
    similarity_matrix = np.zeros((n, n))
    for i, word1 in enumerate(words):
        for j, word2 in enumerate(words):
            similarity_matrix[i, j] = cosine_similarity(
                embeddings[word1], 
                embeddings[word2]
            )
    
    # 绘制热力图
    plt.figure(figsize=(10, 8))
    im = plt.imshow(similarity_matrix, cmap='RdYlGn', vmin=-1, vmax=1)
    plt.colorbar(im, label='余弦相似度')
    
    # 添加数值标注
    for i in range(n):
        for j in range(n):
            text = plt.text(j, i, f'{similarity_matrix[i, j]:.2f}',
                          ha="center", va="center", 
                          color="black" if abs(similarity_matrix[i, j]) < 0.5 else "white",
                          fontsize=9)
    
    plt.xticks(range(n), words, rotation=45, ha='right')
    plt.yticks(range(n), words)
    plt.title('词语相似度矩阵\n（绿色=相似，红色=不相似）', fontsize=14)
    plt.tight_layout()
    plt.savefig('similarity_matrix.png', dpi=150)
    print("✓ 保存图片: similarity_matrix.png")
    print()
    
    # 打印最相似的词对
    print("最相似的词对（对角线除外）：")
    for i in range(n):
        for j in range(i+1, n):
            if similarity_matrix[i, j] > 0.7:
                print(f"  {words[i]:10s} <-> {words[j]:10s}: {similarity_matrix[i, j]:.3f}")
    print()


def demo_3_high_dim_to_2d():
    """演示3: 高维嵌入降维到2D可视化"""
    print("=" * 60)
    print("演示3: 高维嵌入的 t-SNE 降维可视化")
    print("=" * 60)
    
    # 生成一些高维嵌入（模拟真实情况）
    np.random.seed(42)
    dim = 128  # 使用128维（实际LLaMA是4096维）
    
    # 创建不同类别的词，每类有相似的嵌入
    words = []
    embeddings = []
    categories = []
    
    # 动物类（红色）
    animals = ['cat', 'dog', 'bird', 'fish', 'lion', 'tiger']
    center_animal = np.random.randn(dim)
    for word in animals:
        words.append(word)
        embeddings.append(center_animal + np.random.randn(dim) * 0.3)
        categories.append('animal')
    
    # 水果类（绿色）
    fruits = ['apple', 'banana', 'orange', 'grape', 'mango', 'peach']
    center_fruit = np.random.randn(dim) + 5  # 远离动物
    for word in fruits:
        words.append(word)
        embeddings.append(center_fruit + np.random.randn(dim) * 0.3)
        categories.append('fruit')
    
    # 颜色类（蓝色）
    colors = ['red', 'blue', 'green', 'yellow', 'purple', 'orange']
    center_color = np.random.randn(dim) - 5  # 另一个方向
    for word in colors:
        words.append(word)
        embeddings.append(center_color + np.random.randn(dim) * 0.3)
        categories.append('color')
    
    # 工具类（黄色）
    tools = ['hammer', 'saw', 'drill', 'wrench', 'screwdriver', 'pliers']
    center_tool = np.random.randn(dim)
    center_tool[0] = -5
    center_tool[1] = 5
    for word in tools:
        words.append(word)
        embeddings.append(center_tool + np.random.randn(dim) * 0.3)
        categories.append('tool')
    
    embeddings = np.array(embeddings)
    
    # 使用 t-SNE 降维到 2D
    print("正在进行 t-SNE 降维...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=10)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    # 绘制
    plt.figure(figsize=(12, 10))
    
    category_colors = {
        'animal': 'red',
        'fruit': 'green',
        'color': 'blue',
        'tool': 'orange'
    }
    
    for i, (word, cat) in enumerate(zip(words, categories)):
        x, y = embeddings_2d[i]
        plt.scatter(x, y, c=category_colors[cat], s=200, alpha=0.6)
        plt.annotate(word, (x, y), fontsize=10, ha='center', va='bottom')
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=color, label=cat.capitalize()) 
                      for cat, color in category_colors.items()]
    plt.legend(handles=legend_elements, loc='best', fontsize=12)
    
    plt.title('高维词嵌入的 t-SNE 降维可视化\n同类词自动聚集在一起', fontsize=14)
    plt.xlabel('t-SNE 维度 1', fontsize=10)
    plt.ylabel('t-SNE 维度 2', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('tsne_visualization.png', dpi=150)
    print("✓ 保存图片: tsne_visualization.png")
    print()
    print("注意：相同类别的词聚集在一起！")
    print("这就是嵌入自动学到的语义结构。")
    print()


def demo_4_embedding_arithmetic():
    """演示4: 词向量运算（king - man + woman ≈ queen）"""
    print("=" * 60)
    print("演示4: 词向量的代数运算")
    print("=" * 60)
    
    # 创建嵌入（手工设计以展示效果）
    embeddings = {
        'king': np.array([0.8, 0.9, 0.3, 0.5]),   # [性别male, 权力high, ...]
        'man': np.array([0.8, 0.1, 0.2, 0.4]),    # [性别male, 权力low, ...]
        'woman': np.array([-0.8, 0.1, 0.3, 0.4]), # [性别female, 权力low, ...]
        'queen': np.array([-0.8, 0.9, 0.2, 0.5]), # [性别female, 权力high, ...]
    }
    
    # 计算: king - man + woman
    result = embeddings['king'] - embeddings['man'] + embeddings['woman']
    
    print("计算: king - man + woman = ?")
    print()
    print(f"king:   {embeddings['king']}")
    print(f"man:    {embeddings['man']}")
    print(f"woman:  {embeddings['woman']}")
    print(f"结果:   {result}")
    print(f"queen:  {embeddings['queen']}")
    print()
    
    # 计算与所有词的相似度
    print("结果向量与各个词的相似度：")
    for word, vec in embeddings.items():
        sim = cosine_similarity(result, vec)
        print(f"  {word:6s}: {sim:.3f}  {'← 最接近!' if sim > 0.95 else ''}")
    
    print()
    print("解释：king 的'性别'维度 - man 的'性别'维度 + woman 的'性别'维度")
    print("     = female + 权力high")
    print("     ≈ queen")
    print()


def main():
    """运行所有演示"""
    print("\n" + "=" * 60)
    print("词嵌入可视化演示")
    print("帮助理解 llama.cpp 中的 embedding 概念")
    print("=" * 60 + "\n")
    
    demo_1_simple_embedding()
    demo_2_similarity_matrix()
    demo_3_high_dim_to_2d()
    demo_4_embedding_arithmetic()
    
    print("=" * 60)
    print("所有演示完成！生成的图片：")
    print("  1. embedding_2d_visualization.png - 2D嵌入空间")
    print("  2. similarity_matrix.png - 相似度矩阵")
    print("  3. tsne_visualization.png - 高维降维可视化")
    print("=" * 60)
    print("\n关键理解：")
    print("• 嵌入将词转为向量，捕捉语义关系")
    print("• 相似的词在嵌入空间中距离近")
    print("• 这些向量是从大量文本中训练学到的")
    print("• 可以进行有意义的向量运算")
    print()


if __name__ == '__main__':
    try:
        main()
    except ImportError as e:
        print(f"缺少依赖库: {e}")
        print("\n请安装所需库：")
        print("  pip install numpy matplotlib scikit-learn")
