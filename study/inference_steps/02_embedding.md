# 02. 嵌入层（Embedding）

> **核心问题**: 为什么要把数字（Token ID）转成向量？

## 🎯 一句话总结

**嵌入将离散的 Token ID 转为连续的高维向量，让相似的词在空间中距离近，为神经网络提供有意义的输入。**

---

## 💡 核心概念

### 问题：为什么不直接用 Token ID？

```python
# 直接用ID的问题
"Hello" → 15043
"Hi"    → 8062
"world" → 3186

问题1: 数值大小无意义
  - 15043 > 8062 但不代表 "Hello" 比 "Hi" "大"
  
问题2: 无法表示语义关系
  - "Hello" 和 "Hi" 意思相近，但 ID 相差很远
  - 一个数字无法编码复杂信息（词性、情感、主题...）
```

### 解决方案：嵌入向量

```python
# 用向量表示
"Hello" → [0.8,  0.2, -0.5,  0.3,  0.7, -0.2,  0.6,  0.1]
"Hi"    → [0.7,  0.3, -0.4,  0.2,  0.8, -0.1,  0.5,  0.2]
          ↑ 非常接近！因为意思相似

"world" → [-0.3, 0.9,  0.4, -0.6,  0.2,  0.5, -0.1,  0.8]
          ↑ 很不同，因为是另一类词

余弦相似度:
similarity(Hello, Hi) = 0.95    # 很相似！
similarity(Hello, world) = 0.12 # 不太相关
```

---

## 🔢 嵌入矩阵结构

```python
# LLaMA 的嵌入矩阵
tok_embeddings: shape = [vocab_size=32000, n_embd=4096]

# 这是一个巨大的查找表
[
    [0.12, -0.34, 0.56, ..., 0.23],  ← token_id=0
    [0.45, 0.12, -0.67, ..., -0.11], ← token_id=1 (<BOS>)
    ...
    [0.81, 0.23, -0.45, ..., 0.34],  ← token_id=15043 (Hello)
    ...
    [-0.29, 0.87, 0.41, ..., 0.76],  ← token_id=3186 (world)
    ...
    [0.33, -0.41, 0.13, ..., -0.52], ← token_id=31999
]

# 每个 token_id 对应一行，包含 4096 个数字
```

---

## 📊 查找过程（Embedding Lookup）

### 示例：处理 "Hello world"

```python
# 步骤1: 分词得到 IDs
tokens = [1, 15043, 3186]  # [<BOS>, Hello, world]

# 步骤2: 查找嵌入（就像查字典）
embeddings = []
for token_id in tokens:
    # 取出嵌入矩阵的第 token_id 行
    embedding = tok_embeddings[token_id]
    embeddings.append(embedding)

# 结果: 3个向量，每个4096维
embeddings = [
    tok_embeddings[1],      # [0.45, 0.12, ...]  4096维
    tok_embeddings[15043],  # [0.81, 0.23, ...]  4096维
    tok_embeddings[3186],   # [-0.29, 0.87, ...] 4096维
]

# 堆叠成矩阵
embedding_matrix = np.array(embeddings)
# shape: [3, 4096]
#        ↑  ↑
#     tokens 维度
```

### 内存访问方式

```
嵌入矩阵在内存中连续存储:

地址      内容
0x1000:  [vec_0]    ← token_id=0 的向量
0x8000:  [vec_1]    ← token_id=1 (每个向量4096×4字节=16KB)
0x10000: [vec_2]
...

查找 token_id=15043:
地址 = 0x1000 + (15043 × 16384) = 0x3AE8C000
读取该地址的 16KB 数据 → 得到嵌入向量
```

---

## 🎓 嵌入从哪里来？

### ⚠️ 关键理解

**这些数值是训练学到的，不是人为设定的！**

### 训练过程

```
1️⃣ 初始化（训练前）
   所有向量随机初始化，无意义
   [random, random, random, ...]

2️⃣ 训练任务
   给模型看大量文本:
   "The cat sat on the mat"
   "A dog ran in the park"
   "Hello, how are you?"
   ... (数万亿个词)

3️⃣ 训练目标
   预测下一个词:
   "The cat sat" → 预测 "on"
   模型尝试预测，大多数时候错误
   
4️⃣ 调整嵌入
   预测错了 → 反向传播
   → 微调嵌入向量
   → 让相似的词向量靠近
   
   例如: 模型发现
   "cat" 和 "dog" 经常出现在相同位置
   → 它们的嵌入向量逐渐变得相似

5️⃣ 训练完成
   相似的词自然聚到一起！
   - "cat" ≈ "dog"
   - "king" - "man" + "woman" ≈ "queen"
```

### 为什么会学到语义？

```
模型看到很多句子:
"The cat is sleeping"
"The dog is sleeping"
"A cat jumped"
"A dog jumped"

发现: cat 和 dog 可以互换 → 含义相似
→ 为了更好预测，把它们的向量调得相近
→ 共享学到的知识
```

---

## 🔍 每个维度代表什么？

### 没有人确切知道！

这是深度学习的"黑盒"特性，但可以观察一些模式：

```python
# 研究人员发现的一些模式（简化示例）

dim_0: 可能编码"词性"
  名词: 0.7
  动词: -0.8
  形容词: 0.0

dim_1: 可能编码"情感"
  积极: 0.9
  消极: -0.8
  中性: 0.0

dim_2: 可能编码"时态"
  过去: 0.6
  现在: 0.0
  将来: -0.5

dim_3-4095: 复杂的混合特征
  大多数维度是多个概念的组合
  很难单独解释
```

### 实际上

- 4096 个维度共同编码了词的全部信息
- 词性、语义、语法、情感、主题...
- 以及许多我们无法命名的模式

---

## 🎨 可视化理解

### 2D 简化示例

```
虽然实际是4096维，但可以想象在2D空间:

      y轴（可能是"情感"）
       ↑
   happy● ●joy
       |
───────●─────→ x轴（可能是"具体性"）
   sad●|
       |
```

### 实际的高维空间

```python
# 在4096维空间中
"king"   = [0.3, 0.8, -0.2, ...]
"queen"  = [0.2, 0.7, -0.1, ...]  # 很接近
"man"    = [0.5, 0.1, 0.3, ...]
"woman"  = [0.4, 0.2, 0.2, ...]   # 也很接近

# 神奇的向量运算
king - man + woman ≈ queen

数学验证:
result = [0.3, 0.8, ...] - [0.5, 0.1, ...] + [0.4, 0.2, ...]
       = [0.2, 0.9, ...]
       ≈ queen 的向量！
```

---

## 💻 代码实现

### llama.cpp 中的实现

```cpp
// src/llama.cpp (简化)

// 创建 token 张量
struct ggml_tensor * inp_tokens = ggml_new_tensor_1d(
    ctx0, 
    GGML_TYPE_I32,  // 整数类型
    n_tokens        // [3] for [BOS, Hello, world]
);

// 复制 token IDs 到张量
memcpy(inp_tokens->data, tokens, n_tokens * sizeof(int32_t));
// inp_tokens->data = [1, 15043, 3186]

// 嵌入查找（get_rows 操作）
struct ggml_tensor * inpL = ggml_get_rows(
    ctx0,
    model.tok_embeddings,  // [32000, 4096] 嵌入矩阵
    inp_tokens             // [3] token IDs
);
// 结果: inpL = [3, 4096] 嵌入矩阵
```

### Python 等价代码

```python
import numpy as np

# 嵌入矩阵（简化为8维）
tok_embeddings = np.random.randn(32000, 8)  # 实际是 [32000, 4096]

# Token IDs
tokens = np.array([1, 15043, 3186])

# 嵌入查找
embeddings = tok_embeddings[tokens]
# 等价于:
# embeddings = [
#     tok_embeddings[1],
#     tok_embeddings[15043],
#     tok_embeddings[3186]
# ]

print(f"Token IDs: {tokens.shape}")      # [3]
print(f"Embeddings: {embeddings.shape}") # [3, 8]
```

---

## ❓ 常见问题

### Q1: 为什么是 4096 维？

**A: 平衡表达能力和计算成本**

```
维度太小 (如64维):
  - 无法编码足够信息
  - 32000个词挤在一起，会重叠

维度太大 (如100000维):
  - 浪费计算
  - 训练困难
  - 参数太多

4096维 (LLaMA-7B):
  - 足够表达复杂语义
  - 计算可承受
  - 经验证有效
```

### Q2: 嵌入占多少内存？

```python
# LLaMA-7B 嵌入层
vocab_size = 32000
n_embd = 4096
bytes_per_weight = 2  # FP16

memory = 32000 × 4096 × 2 bytes
       = 262,144,000 bytes
       ≈ 256 MB

# 占总模型的比例
total_model = 7B parameters × 2 bytes ≈ 14 GB
embedding_ratio = 256MB / 14GB ≈ 1.8%

# 嵌入只占很小一部分！
```

### Q3: 不同语言的嵌入一样吗？

**A: 在多语言模型中共享空间**

```python
# 模型训练时看到多种语言
# 相同意思的词会聚到一起

"cat" (英文)  → [0.5, 0.8, -0.3, ...]
"猫" (中文)    → [0.52, 0.78, -0.28, ...] # 很接近！
"gato" (西班牙) → [0.48, 0.82, -0.32, ...]

similarity("cat", "猫") ≈ 0.92  # 很高！

# 这就是为什么模型能做翻译
```

---

## 💡 关键要点

### 记住这些

1. **嵌入是什么？**
   - 从 Token ID 到向量的映射
   - 每个词一个 4096 维向量

2. **为什么需要？**
   - 表示语义关系
   - 相似的词距离近

3. **从哪来？**
   - 训练学习得到
   - 不是人为设定

4. **怎么用？**
   - 简单的查表操作
   - 输入给 Transformer

---

**下一步**: 理解了嵌入后，继续学习 [03_layer_normalization.md](03_layer_normalization.md) - 为什么要归一化！

**相关文档**:
- 更详细的嵌入解释: [../inference_walkthrough_with_examples.md#步骤-2](../inference_walkthrough_with_examples.md)
- 可视化脚本: [../visualize_embeddings.py](../visualize_embeddings.py)
