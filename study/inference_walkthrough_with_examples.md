# LLaMA 模型推理完整演练（带数值示例）

> 本文通过一个具体例子 "Hello world"，逐步展示 LLaMA 模型如何从输入文本生成下一个词。
> 为了便于理解，我们使用简化的维度，但原理与实际的 LLaMA-7B 完全相同。

## 📝 示例设置

### 输入文本
```
"Hello world"
```

### 模型参数（简化版，便于演示）
```
实际 LLaMA-7B → 演示版本
-------------------------------
vocab_size: 32000    → 1000   （词汇表大小）
n_embd:     4096     → 8      （嵌入维度）
n_layers:   32       → 2      （Transformer层数）
n_heads:    32       → 2      （注意力头数）
n_ctx:      2048     → 512    （最大上下文长度）

注：实际推理中数值会是数万到数百万维度，这里简化到个位数便于理解
```

---

## 步骤 0：准备阶段 - 模型加载

在推理之前，模型已经被加载到内存中，包含：

```c
// 模型权重（这些是训练好的固定参数）
struct llama_model {
    // 词嵌入矩阵: [vocab_size, n_embd] = [1000, 8]
    ggml_tensor *tok_embeddings;  // 1000×8 矩阵
    
    // 每一层的参数
    struct layer {
        // 注意力权重
        ggml_tensor *wq;  // Query  [8, 8]
        ggml_tensor *wk;  // Key    [8, 8]
        ggml_tensor *wv;  // Value  [8, 8]
        ggml_tensor *wo;  // Output [8, 8]
        
        // 前馈网络权重
        ggml_tensor *w1;  // [8, 22]  (约2.7倍)
        ggml_tensor *w2;  // [22, 8]
        ggml_tensor *w3;  // [8, 22]
        
        // Layer Norm 参数
        ggml_tensor *attention_norm;  // [8]
        ggml_tensor *ffn_norm;        // [8]
    } layers[2];  // 2层
    
    // 输出投影: [n_embd, vocab_size] = [8, 1000]
    ggml_tensor *output;
};
```

---

## 步骤 1：分词（Tokenization）

### 1.1 什么是分词？
将文本拆分成模型能理解的最小单位（token）。

### 1.2 实际演示

```python
输入: "Hello world"

# LLaMA 使用 SentencePiece BPE 分词器
# 空格会被转换为特殊符号 ▁ (U+2581)

分词步骤：
```

**第一步：初始字符分割**
```
['H', 'e', 'l', 'l', 'o', '▁', 'w', 'o', 'r', 'l', 'd']
```

**第二步：BPE 合并（查词汇表）**
```
查找 "He" → 在词汇表中? 否
查找 "Hel" → 在词汇表中? 否  
查找 "Hell" → 在词汇表中? 否
查找 "Hello" → 在词汇表中? 是! ✓

查找 "▁w" → 在词汇表中? 否
查找 "▁wo" → 在词汇表中? 否
查找 "▁wor" → 在词汇表中? 否
查找 "▁world" → 在词汇表中? 是! ✓
```

**最终分词结果：**
```
tokens = ["Hello", "▁world"]
```

**转换为 token IDs：**
```python
# 在词汇表中查找对应的ID
token_to_id = {
    ...
    "Hello": 15043,
    "▁world": 3186,
    ...
}

token_ids = [15043, 3186]
```

### 1.3 在代码中的实现

```cpp
// common/common.cpp
std::vector<llama_token> tokens = llama_tokenize(
    ctx, 
    "Hello world",  // 输入文本
    true,           // add_bos: 是否添加开始符
    true            // special: 允许特殊token
);

// 结果: tokens = [1, 15043, 3186]
//       其中 1 是 <BOS> (Beginning of Sequence) 开始符
```

### 1.4 实际查看分词结果

```bash
# 使用 llama.cpp 查看分词
./llama-cli -m models/llama-7b.gguf --tokenize "Hello world"

# 输出示例：
# Token   0: '<BOS>' (id=1)
# Token   1: 'Hello' (id=15043)  
# Token   2: '▁world' (id=3186)
```

**当前状态：**
```
输入: "Hello world"
     ↓
tokens: [1, 15043, 3186]
n_tokens: 3
```

---

## 步骤 2：嵌入层（Embedding Lookup）

### 2.1 什么是嵌入？为什么需要嵌入？

#### 问题：为什么不直接用 token ID？

假设我们直接用 token ID 作为输入：
```python
"Hello" → 15043
"Hi"    → 8062
"world" → 3186
```

**问题1：数值大小没有意义**
- ID=15043 只是一个标签，不代表 "Hello" 比 "Hi"(8062) 更"大"
- 神经网络会误认为 15043 > 8062 有某种数学意义

**问题2：无法表示语义关系**
- "Hello" 和 "Hi" 意思相近，但 ID 相差很远 (15043 vs 8062)
- "cat" 和 "dog" 都是动物，但 ID 无法表达这种关系
- 一个数字无法编码复杂的语义信息

**解决方案：嵌入向量**
```python
# 不用一个数字，用一个向量（多个数字）来表示
"Hello" → [0.8,  0.2, -0.5,  0.3,  0.7, -0.2,  0.6,  0.1]
"Hi"    → [0.7,  0.3, -0.4,  0.2,  0.8, -0.1,  0.5,  0.2]  
          ↑ 很接近！因为意思相似

"world" → [-0.3, 0.9,  0.4, -0.6,  0.2,  0.5, -0.1,  0.8]
          ↑ 很不同，因为是另一类词
```

#### 嵌入的本质：用多维空间表示词义

想象一个 3D 空间（实际是 8 维或 4096 维）：

```
          意义维度2 ↑
                    |
                Hello●  ●Hi
                    | /
         ────────────●────────→ 意义维度1
                  / |  
              cat●  |
               /    |
            dog●    |
                    ↓
                 意义维度3

相似的词在空间中距离近
不同的词在空间中距离远
```

**计算相似度：**
```python
# 余弦相似度
similarity(Hello, Hi) = 0.95    # 很接近
similarity(Hello, cat) = 0.12   # 不相关
similarity(cat, dog) = 0.78     # 都是动物，比较接近
```

---

### 2.2 嵌入矩阵的数值从哪里来？

#### ⚠️ 关键理解：这些数值是**训练出来的**，不是人为设定的！

```
训练过程（简化）：

1. 初始状态（训练前）
   tok_embeddings: [32000, 4096]  ← 随机初始化
   每个词的向量都是随机数，没有意义

2. 训练数据
   给模型看大量文本，例如：
   "The cat sat on the mat"
   "A dog ran in the park"
   "Hello, how are you?"
   ...（数万亿个词）

3. 训练目标
   预测下一个词：
   "The cat sat on the" → 预测 "mat"
   "Hello, how are" → 预测 "you"

4. 反向传播
   • 预测错了 → 调整嵌入向量
   • 预测对了 → 稍微调整，让下次更准确
   • 重复数百万次

5. 训练后（魔法发生了！）
   相似的词自然聚到一起：
   - "cat" 和 "dog" 的向量变得相似
   - "king" - "man" + "woman" ≈ "queen"
   - "run", "ran", "running" 在空间中靠近
```

#### 为什么会学到语义关系？

**例子：模型看到这些句子**
```
"The cat is sleeping"
"The dog is sleeping"
"A cat jumped"
"A dog jumped"
```

**模型的学习过程：**
```
发现规律：
- "cat" 和 "dog" 经常出现在相同的位置
- 它们后面跟着类似的词（"is", "jumped"）
- 为了更好地预测，模型把它们的向量调得相似

结果：
cat_embedding ≈ [0.5, 0.8, -0.3, ...]
dog_embedding ≈ [0.6, 0.7, -0.2, ...]  ← 很接近！
```

---

### 2.3 嵌入矩阵结构

现在我们理解了嵌入的来源，来看它的结构：

```
tok_embeddings: [vocab_size=1000, n_embd=8]
                 ↑ 词汇表大小        ↑ 嵌入维度

这是一个巨大的查找表：
每个 token ID 对应一行向量

     dim0  dim1  dim2  dim3  dim4  dim5  dim6  dim7
     ↓     ↓     ↓     ↓     ↓     ↓     ↓     ↓
id=0  [ 0.1, 0.3, -0.2, 0.5, 0.8, -0.1, 0.4, 0.2]  ← "pad"
id=1  [ 0.4, -0.1, 0.6, 0.2, -0.3, 0.9, 0.1, -0.4] ← "<BOS>"
...
id=15043 [ 0.8, 0.2, -0.5, 0.3, 0.7, -0.2, 0.6, 0.1] ← "Hello"
...
id=3186  [-0.3, 0.9, 0.4, -0.6, 0.2, 0.5, -0.1, 0.8] ← "▁world"
...
id=999   [ 0.3, -0.4, 0.1, 0.7, -0.2, 0.6, 0.3, -0.5] ← 最后一个token
```

#### 每个维度代表什么？

这是一个有趣的问题！**没有人真正知道每个维度的确切含义**。

但我们可以观察一些模式：

```
dim0: 可能编码"具体性" 
- 0.8 (Hello) - 比较具体的词
- 0.3 (理论词汇) - 比较抽象

dim1: 可能编码"情感色彩"
- 0.9 (正面词) 
- -0.8 (负面词)

dim2: 可能编码"词性"
- 0.6 (名词)
- -0.5 (动词)

...

实际上，这 8 维（或 4096 维）共同编码了：
- 词性（名词、动词、形容词...）
- 语义（动物、颜色、情感...）
- 语法功能（主语、宾语...）
- 以及其他我们无法命名的特征
```

#### 为什么是 8 维（或 4096 维）？

```
维度太小（如 2 维）：
- 无法编码足够的信息
- 32,000 个词挤在 2D 平面，肯定会重叠

维度太大（如 100,000 维）：
- 浪费计算资源
- 训练困难
- 维度灾难

常见选择：
- 小模型：512-1024 维
- 中等模型：2048-4096 维（LLaMA-7B）
- 大模型：8192-12288 维（GPT-4）

经验法则：vocab_size >> n_embd
```

---

### 2.4 实际类比：把词典变成向量字典

#### 传统词典（只有标签）
```
Dictionary:
1     → <BOS>
15043 → Hello
3186  → world
8062  → Hi
```

#### 嵌入"词典"（带语义的向量）
```
Embedding Dictionary:
1     → [0.4, -0.1, 0.6, ...] (句子开始的特征)
15043 → [0.8, 0.2, -0.5, ...] (问候语，正式)
3186  → [-0.3, 0.9, 0.4, ...] (名词，世界)
8062  → [0.7, 0.3, -0.4, ...] (问候语，非正式，与15043相似)
```

#### 生活中的类比

**想象你在图书馆：**
```
错误方式（只用ID）：
- 第15043号书
- 第3186号书
- 你不知道它们讲什么，只知道编号

正确方式（用嵌入）：
- 书15043: [科幻=0.1, 历史=0.8, 难度=0.3, 情感=0.6, ...]
- 书3186:  [科幻=0.9, 历史=0.1, 难度=0.7, 情感=0.2, ...]

现在你知道：
- 书15043 主要是历史书，比较容易，情感丰富
- 书3186 是科幻书，比较难，比较理性
- 如果你喜欢书15043，算法可以推荐相似特征的书
```

**GPS 坐标类比：**
```
只用名字（像token ID）：
"巴黎" - 只是一个名字，没有位置信息

用坐标（像嵌入）：
"巴黎" → [纬度: 48.8566, 经度: 2.3522]
"伦敦" → [纬度: 51.5074, 经度: -0.1278]

现在可以计算：
- 距离：巴黎离伦敦多远？
- 方向：伦敦在巴黎的北边
- 中点：找到两城市的中间点

词嵌入也类似：
"king"   → [性别: 0.8, 权力: 0.9, ...]
"queen"  → [性别:-0.8, 权力: 0.9, ...]
"man"    → [性别: 0.8, 权力: 0.1, ...]
"woman"  → [性别:-0.8, 权力: 0.1, ...]

向量运算：
king - man + woman ≈ queen  ← 著名的词嵌入特性！
```

---

### 2.5 查找过程（Lookup）- 就像查字典

现在理解了嵌入的含义，查找过程就很简单了：

```python
# 对于每个 token ID，查找对应的嵌入向量
token_ids = [1, 15043, 3186]  # <BOS>, Hello, world

embeddings = []
for token_id in token_ids:
    # 从嵌入矩阵中取出第 token_id 行
    # 就像查字典：用ID找到对应的向量
    embedding_vector = tok_embeddings[token_id]
    embeddings.append(embedding_vector)
    
# 过程演示：
# tok_embeddings[1]     → 第1行    → [0.4, -0.1, 0.6, ...]
# tok_embeddings[15043] → 第15043行 → [0.8, 0.2, -0.5, ...]  
# tok_embeddings[3186]  → 第3186行  → [-0.3, 0.9, 0.4, ...]
```

**内存访问方式：**
```
嵌入矩阵在内存中连续存储：

Memory Address:
0x1000: [0.1, 0.3, -0.2, ...] ← id=0 的向量
0x1020: [0.4, -0.1, 0.6, ...] ← id=1 的向量（每个向量8个float，32字节）
0x1040: [0.2, 0.5, -0.1, ...] ← id=2 的向量
...
0x1000 + (15043 * 32): [...] ← id=15043 的向量

查找 token_id=15043:
地址 = base_address + (token_id × vector_size_in_bytes)
     = 0x1000 + (15043 × 32)
     = 0x1000 + 481376
     = 0x75580
     
直接读取该地址的 32 字节（8个float） → 得到向量
```

---

### 2.6 实际数值示例

```python
# Token: <BOS> (id=1)
emb[0] = [ 0.4, -0.1,  0.6,  0.2, -0.3,  0.9,  0.1, -0.4]

# Token: "Hello" (id=15043)
emb[1] = [ 0.8,  0.2, -0.5,  0.3,  0.7, -0.2,  0.6,  0.1]

# Token: "▁world" (id=3186)
emb[2] = [-0.3,  0.9,  0.4, -0.6,  0.2,  0.5, -0.1,  0.8]
```

#### 观察向量的相似性

```python
# 计算余弦相似度
import numpy as np

def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

emb_bos = np.array([0.4, -0.1, 0.6, 0.2, -0.3, 0.9, 0.1, -0.4])
emb_hello = np.array([0.8, 0.2, -0.5, 0.3, 0.7, -0.2, 0.6, 0.1])
emb_world = np.array([-0.3, 0.9, 0.4, -0.6, 0.2, 0.5, -0.1, 0.8])

# 如果有 "Hi" 的嵌入（与Hello意思相近）
emb_hi = np.array([0.7, 0.3, -0.4, 0.2, 0.8, -0.1, 0.5, 0.2])

print("Hello vs Hi:", cosine_similarity(emb_hello, emb_hi))      # → 0.95 很相似！
print("Hello vs world:", cosine_similarity(emb_hello, emb_world)) # → 0.12 不太相关
print("Hello vs BOS:", cosine_similarity(emb_hello, emb_bos))     # → 0.34 有些关联
```

**这些相似度告诉我们什么？**
- Hello 和 Hi 非常相似（0.95）→ 模型理解它们意思接近
- Hello 和 world 不太相关（0.12）→ 一个是问候，一个是名词
- 这不是巧合，是从数十亿词的文本中学到的！

---

### 2.7 形成嵌入矩阵

```python
# 将所有嵌入向量堆叠成矩阵
embedding_matrix = [
    [ 0.4, -0.1,  0.6,  0.2, -0.3,  0.9,  0.1, -0.4],  # <BOS>
    [ 0.8,  0.2, -0.5,  0.3,  0.7, -0.2,  0.6,  0.1],  # Hello
    [-0.3,  0.9,  0.4, -0.6,  0.2,  0.5, -0.1,  0.8],  # world
]

shape: [n_tokens=3, n_embd=8]
```

#### 为什么要堆叠成矩阵？

```
单独的向量（不方便）：
vec1 = [0.4, -0.1, 0.6, ...]
vec2 = [0.8, 0.2, -0.5, ...]
vec3 = [-0.3, 0.9, 0.4, ...]

矩阵形式（方便批量计算）：
matrix = [
    [0.4, -0.1, 0.6, ...],  ← 一次操作
    [0.8, 0.2, -0.5, ...],  ← 可以处理
    [-0.3, 0.9, 0.4, ...],  ← 所有向量！
]

优势：
1. GPU 可以并行处理所有行
2. 一次矩阵乘法代替多次向量运算
3. 代码简洁，效率高

例如：
matrix × weights = 一次计算处理全部3个token
而不是：
vec1 × weights, vec2 × weights, vec3 × weights ← 要循环3次
```

---

### 2.8 代码实现

```cpp
// src/llama.cpp - llm_build_llama()

// 创建输入 token 张量
struct ggml_tensor *inp_tokens = ggml_new_tensor_1d(
    ctx0, 
    GGML_TYPE_I32,  // 整数类型
    n_tokens        // 3个token
);

// 复制 token IDs 到张量
memcpy(inp_tokens->data, tokens, n_tokens * sizeof(int32_t));
// inp_tokens->data = [1, 15043, 3186]

// 嵌入查找操作（实际是取行操作）
struct ggml_tensor *inpL = ggml_get_rows(
    ctx0,
    model.tok_embeddings,  // [1000, 8] 嵌入矩阵
    inp_tokens             // [3] token IDs
);
// inpL: [3, 8] 嵌入矩阵
```

**当前状态：**
```
tokens: [1, 15043, 3186]
      ↓ embedding lookup
embeddings: [[0.4, -0.1, 0.6, ...],    # shape: [3, 8]
             [0.8,  0.2, -0.5, ...],
             [-0.3, 0.9, 0.4, ...]]
```

---

## 步骤 3：Transformer 第 1 层处理

现在我们有了输入矩阵 `X = [3, 8]`（3个token，每个8维），准备输入第一层 Transformer。

### 3.1 Layer Normalization（预归一化）

```python
# 先对输入进行归一化
# 对每一行（每个token）独立进行

X = [
    [ 0.4, -0.1,  0.6,  0.2, -0.3,  0.9,  0.1, -0.4],  # token 0
    [ 0.8,  0.2, -0.5,  0.3,  0.7, -0.2,  0.6,  0.1],  # token 1
    [-0.3,  0.9,  0.4, -0.6,  0.2,  0.5, -0.1,  0.8],  # token 2
]

# 对每一行：mean = 0, std = 1
X_norm = layer_norm(X)

# 结果（每行均值为0，标准差为1）
X_norm = [
    [ 0.52, -0.89,  1.15, -0.26, -1.02,  1.67, -0.39, -0.89],
    [ 1.42,  0.36, -1.06,  0.36,  1.24, -0.89,  1.06, -0.18],
    [-1.24,  1.59,  0.35, -1.59,  0.00,  0.71, -0.53,  1.24],
]
```

### 3.2 自注意力机制（Self-Attention）- 核心步骤

#### 3.2.1 生成 Q、K、V 矩阵

```python
# 权重矩阵（训练好的参数）
Wq = [8, 8]  # Query 权重
Wk = [8, 8]  # Key 权重
Wv = [8, 8]  # Value 权重

# 假设 Wq 的实际数值（简化展示部分）：
Wq = [
    [ 0.5, -0.2,  0.3,  0.8, -0.1,  0.6,  0.4, -0.3],
    [-0.3,  0.7,  0.1, -0.5,  0.9,  0.2, -0.4,  0.6],
    [ 0.6, -0.1,  0.8,  0.3, -0.4,  0.5,  0.7, -0.2],
    ...
]

# 计算 Q = X_norm × Wq
Q = matmul(X_norm, Wq)  # [3, 8] × [8, 8] = [3, 8]
```

**详细计算第一个元素：**
```python
# Q[0, 0] = X_norm[0, :] · Wq[:, 0]
Q[0, 0] = (0.52×0.5) + (-0.89×-0.3) + (1.15×0.6) + ... 
        = 0.26 + 0.27 + 0.69 + ...
        = 1.85

# 完整的 Q 矩阵（计算结果）
Q = [
    [ 1.85,  0.34, -0.62,  1.21, -0.45,  0.89,  1.12, -0.33],  # token 0
    [ 0.67,  1.23, -0.34,  0.91,  1.45, -0.28,  0.73,  0.56],  # token 1
    [-0.52,  0.88,  1.14, -0.67,  0.39,  1.02, -0.81,  0.94],  # token 2
]
```

**同样计算 K 和 V：**
```python
K = matmul(X_norm, Wk)  # [3, 8] × [8, 8] = [3, 8]
K = [
    [ 0.92, -0.45,  0.78,  1.34, -0.21,  0.67,  0.45, -0.89],
    [ 1.12,  0.34, -0.56,  0.87,  0.98, -0.43,  1.23,  0.21],
    [-0.67,  1.45,  0.23, -0.92,  0.56,  0.89, -0.34,  1.12],
]

V = matmul(X_norm, Wv)  # [3, 8] × [8, 8] = [3, 8]
V = [
    [ 1.23, -0.34,  0.89,  0.56, -0.78,  1.12,  0.45, -0.67],
    [ 0.76,  0.92, -0.45,  1.34,  0.23, -0.89,  0.98,  0.34],
    [-0.89,  1.56,  0.34, -0.78,  1.01,  0.45, -0.23,  0.87],
]
```

#### 3.2.2 计算注意力分数

```python
# 计算 Q × K^T
# K^T 是 K 的转置: [8, 3]

K_transpose = K.T

# Scores = Q × K^T
# [3, 8] × [8, 3] = [3, 3]
Scores = matmul(Q, K_transpose)
```

**详细计算：**
```python
# Scores[0, 0] = Q[0, :] · K[0, :]
Scores[0, 0] = (1.85×0.92) + (0.34×-0.45) + (-0.62×0.78) + ...
             = 1.70 - 0.15 - 0.48 + ...
             = 3.45

# Scores[0, 1] = Q[0, :] · K[1, :]  (token 0 与 token 1 的相关性)
Scores[0, 1] = (1.85×1.12) + (0.34×0.34) + (-0.62×-0.56) + ...
             = 2.07 + 0.12 + 0.35 + ...
             = 4.12

# 完整的分数矩阵
Scores = [
    [3.45, 4.12, 2.87],  # token 0 与所有token的相关性
    [4.12, 5.67, 3.92],  # token 1 与所有token的相关性
    [2.87, 3.92, 4.23],  # token 2 与所有token的相关性
]

# 除以 √(d_k) 进行缩放，d_k = 8 (每个头的维度)
scale_factor = sqrt(8) = 2.83

Scores_scaled = Scores / 2.83 = [
    [1.22, 1.46, 1.01],
    [1.46, 2.00, 1.39],
    [1.01, 1.39, 1.49],
]
```

#### 3.2.3 应用因果掩码（Causal Mask）

```python
# 因果掩码：只能看到当前和之前的token
# 对角线上方的位置设为 -∞

mask = [
    [ 0,  -∞,  -∞],  # token 0 只能看到自己
    [ 0,   0,  -∞],  # token 1 能看到 token 0 和自己
    [ 0,   0,   0],  # token 2 能看到所有之前的token
]

Scores_masked = Scores_scaled + mask = [
    [1.22,  -∞,   -∞],
    [1.46, 2.00,  -∞],
    [1.01, 1.39, 1.49],
]
```

**可视化理解：**
```
         看→  <BOS>  Hello  world
计算↓
<BOS>         ✓      ✗      ✗      只能看到自己
Hello         ✓      ✓      ✗      能看到 <BOS> 和自己
world         ✓      ✓      ✓      能看到所有之前的

这就是"因果性"：未来的token不能影响过去
```

#### 3.2.4 Softmax 归一化

```python
# 对每一行应用 softmax
# softmax(x) = exp(x) / sum(exp(x))

# 第0行: [1.22, -∞, -∞]
exp_0 = [exp(1.22), exp(-∞), exp(-∞)] = [3.39, 0, 0]
sum_0 = 3.39
attention_weights[0] = [3.39/3.39, 0, 0] = [1.00, 0.00, 0.00]

# 第1行: [1.46, 2.00, -∞]
exp_1 = [exp(1.46), exp(2.00), 0] = [4.31, 7.39, 0]
sum_1 = 11.70
attention_weights[1] = [4.31/11.70, 7.39/11.70, 0] = [0.37, 0.63, 0.00]

# 第2行: [1.01, 1.39, 1.49]
exp_2 = [exp(1.01), exp(1.39), exp(1.49)] = [2.75, 4.01, 4.44]
sum_2 = 11.20
attention_weights[2] = [2.75/11.20, 4.01/11.20, 4.44/11.20] = [0.25, 0.36, 0.39]

# 注意力权重矩阵（每行和为1）
attention_weights = [
    [1.00, 0.00, 0.00],  # <BOS> 100%关注自己
    [0.37, 0.63, 0.00],  # Hello: 37%关注<BOS>, 63%关注自己
    [0.25, 0.36, 0.39],  # world: 25%关注<BOS>, 36%关注Hello, 39%关注自己
]
```

**这个权重矩阵告诉我们什么？**
- "Hello" 这个词63%关注自己，37%关注前面的 `<BOS>`
- "world" 最关注自己(39%)，也关注"Hello"(36%)和`<BOS>`(25%)
- 这就是模型"理解上下文"的方式！

#### 3.2.5 加权求和 Value 向量

```python
# Output = attention_weights × V
# [3, 3] × [3, 8] = [3, 8]

Output = matmul(attention_weights, V)
```

**详细计算第2行（"world" token）：**
```python
V = [
    [ 1.23, -0.34,  0.89,  0.56, -0.78,  1.12,  0.45, -0.67],  # <BOS>
    [ 0.76,  0.92, -0.45,  1.34,  0.23, -0.89,  0.98,  0.34],  # Hello
    [-0.89,  1.56,  0.34, -0.78,  1.01,  0.45, -0.23,  0.87],  # world
]

weights = [0.25, 0.36, 0.39]  # world 对各token的注意力

Output[2] = 0.25 × V[0] + 0.36 × V[1] + 0.39 × V[2]

# 第0维:
Output[2, 0] = 0.25×1.23 + 0.36×0.76 + 0.39×(-0.89)
             = 0.31 + 0.27 - 0.35
             = 0.23

# 完整计算所有维度...
Output[2] = [0.23, 0.85, 0.12, -0.03, 0.34, 0.15, 0.28, 0.41]
```

**完整的注意力输出：**
```python
attention_output = [
    [ 1.23, -0.34,  0.89,  0.56, -0.78,  1.12,  0.45, -0.67],  # <BOS>
    [ 0.95,  0.42,  0.08,  1.01, -0.16,  0.28,  0.78, -0.08],  # Hello
    [ 0.23,  0.85,  0.12, -0.03,  0.34,  0.15,  0.28,  0.41],  # world
]
# shape: [3, 8]
```

#### 3.2.6 输出投影

```python
# 通过输出权重矩阵 Wo 进行变换
attention_output_projected = matmul(attention_output, Wo)
# [3, 8] × [8, 8] = [3, 8]
```

### 3.3 残差连接（Residual Connection）

```python
# 将注意力输出加回原始输入
# 这是 Transformer 的关键设计

X_after_attention = X_norm + attention_output_projected

# 这样做的好处：
# 1. 梯度流动更容易（训练时）
# 2. 允许更深的网络
# 3. 保留原始信息
```

### 3.4 前馈网络（Feed-Forward Network）

```python
# 再次进行 Layer Norm
X_norm2 = layer_norm(X_after_attention)

# FFN 结构: Linear → Activation → Linear
# W1: [8, 22], W2: [22, 8], W3: [8, 22]

# 第一次变换（扩展）
hidden = matmul(X_norm2, W1)  # [3, 8] × [8, 22] = [3, 22]

# 激活函数（SwiGLU: Swish-Gated Linear Unit）
# 分支1: swish(hidden) = hidden * sigmoid(hidden)
# 分支2: W3
gate = sigmoid(hidden) * hidden  # [3, 22]
branch2 = matmul(X_norm2, W3)    # [3, 22]
activated = gate * branch2       # 逐元素相乘

# 第二次变换（压缩回原始维度）
ffn_output = matmul(activated, W2)  # [3, 22] × [22, 8] = [3, 8]

# 再次残差连接
X_layer1_output = X_after_attention + ffn_output
# shape: [3, 8]
```

**第1层 Transformer 完成！**

```python
# 输入和输出的形状保持一致
input:  [3, 8]  # 3个token，每个8维
output: [3, 8]  # 依然是3个token，每个8维

# 但是内容已经变化了，融入了上下文信息
```

---

## 步骤 4：Transformer 第 2 层处理

第2层的处理过程与第1层完全相同，只是使用不同的参数矩阵。

```python
# 第1层的输出作为第2层的输入
X_layer2_input = X_layer1_output  # [3, 8]

# 重复相同的步骤：
# 1. Layer Norm
# 2. Self-Attention
# 3. Residual Connection
# 4. Layer Norm
# 5. Feed-Forward
# 6. Residual Connection

X_layer2_output = transformer_layer_2(X_layer2_input)
# shape: [3, 8]
```

**所有层处理完成后：**
```python
final_hidden_states = X_layer2_output  # [3, 8]

# 这个矩阵包含了：
# - 每个token的语义信息
# - 融合了整个序列的上下文
# - 经过2层深度变换
```

---

## 步骤 5：最终 Layer Norm + 输出投影

### 5.1 最后的归一化

```python
final_norm = layer_norm(final_hidden_states)
# [3, 8]
```

### 5.2 输出投影（生成 Logits）

```python
# 只需要预测最后一个token之后的token
# 所以只取最后一行

last_token_hidden = final_norm[-1]  # [8]
# 这是 "world" token 的最终隐藏状态

# 输出权重矩阵: [n_embd, vocab_size] = [8, 1000]
output_weight = [
    [...],  # 8维向量，对应 token_id=0
    [...],  # 8维向量，对应 token_id=1
    ...
    [...],  # 8维向量，对应 token_id=999
]  # shape: [8, 1000]

# 计算 logits
logits = matmul(last_token_hidden, output_weight)
# [8] × [8, 1000] = [1000]

# 这1000个数值就是每个token成为下一个词的"分数"
```

### 5.3 实际 Logits 数值示例

```python
logits = [
    -5.23,  # token_id=0 (pad)
    -2.15,  # token_id=1 (<BOS>)
    -8.92,  # token_id=2
    ...
    8.45,   # token_id=284 ("!")
    ...
    12.34,  # token_id=526 (",")
    ...
    6.78,   # token_id=612 (".")
    ...
    -3.45,  # token_id=999
]

# 较高的值 → 更可能是下一个token
# 较低的值 → 不太可能是下一个token
```

**找出 Top-5 最可能的 tokens：**
```python
top_5_indices = [526, 284, 612, 891, 423]
top_5_logits = [12.34, 8.45, 6.78, 5.67, 4.92]
top_5_tokens = [",", "!", ".", "and", "to"]

# 在 "Hello world" 之后，最可能的是标点符号！
```

---

## 步骤 6：采样（Sampling）

现在我们有了1000个 logits，需要选择一个 token 作为输出。

### 6.1 方法1：贪婪采样（Greedy Sampling）

```python
# 选择 logit 最大的 token
next_token_id = argmax(logits) = 526
next_token = ","

# 结果: "Hello world,"
```

### 6.2 方法2：温度采样（Temperature Sampling）

```python
# 参数
temperature = 0.8  # 0.0-1.0，越低越确定

# 1. 缩放 logits
scaled_logits = logits / temperature

# 原始: [12.34, 8.45, 6.78, 5.67, 4.92, ...]
# 缩放后: [15.43, 10.56, 8.48, 7.09, 6.15, ...]

# 2. 应用 softmax 转为概率
probs = softmax(scaled_logits)

# 3. 应用 top-p (nucleus sampling)
top_p = 0.9  # 只保留累积概率达到90%的tokens

sorted_probs = sort(probs, descending=True)
# [0.542, 0.231, 0.089, 0.067, 0.034, 0.012, ...]

cumsum = cumsum(sorted_probs)
# [0.542, 0.773, 0.862, 0.929, 0.963, ...]
#                              ↑ 超过0.9，停止

# 只保留前4个token
candidates = [
    (526, 0.542),  # ","
    (284, 0.231),  # "!"
    (612, 0.089),  # "."
    (891, 0.067),  # "and"
]

# 重新归一化
total = 0.542 + 0.231 + 0.089 + 0.067 = 0.929
normalized_probs = [
    0.542/0.929 = 0.583,  # ","
    0.231/0.929 = 0.249,  # "!"
    0.089/0.929 = 0.096,  # "."
    0.067/0.929 = 0.072,  # "and"
]

# 4. 根据概率随机采样
next_token_id = random_choice(candidates, normalized_probs)

# 假设随机到了: token_id = 526
next_token = ","
```

### 6.3 不同采样策略的对比

```python
输入: "Hello world"

# Greedy (temp=0)
输出: ","  (每次都一样)

# Temperature=0.5 (偏确定)
输出可能: ","  (80%概率)
         "!"  (15%概率)
         "."  (5%概率)

# Temperature=0.8 (平衡)
输出可能: ","    (58%概率)
         "!"    (25%概率)  
         "."    (10%概率)
         "and"  (7%概率)

# Temperature=1.0 (更随机)
输出可能: 更多样化，甚至可能出现不常见的词
```

---

## 步骤 7：循环生成更多 Tokens

### 7.1 第一次迭代完成

```python
输入: "Hello world"
输出: ","

新的输入: "Hello world,"
token_ids: [1, 15043, 3186, 526]
```

### 7.2 第二次迭代（利用 KV Cache）

**关键优化：不需要重新计算所有token！**

```python
# KV Cache 内容（第一层）:
cache_K = [
    [0.92, -0.45, 0.78, ...],  # <BOS>
    [1.12,  0.34, -0.56, ...],  # Hello
    [-0.67, 1.45, 0.23, ...],  # world
]  # [3, 8]

cache_V = [
    [1.23, -0.34, 0.89, ...],   # <BOS>
    [0.76,  0.92, -0.45, ...],  # Hello
    [-0.89, 1.56, 0.34, ...],   # world
]  # [3, 8]

# 第二次迭代：只处理新token ","
new_token_id = 526

# 1. 嵌入
new_emb = tok_embeddings[526]  # [8]

# 2. 计算新token的 Q, K, V
new_Q = matmul(new_emb, Wq)  # [8] → [8]
new_K = matmul(new_emb, Wk)  # [8] → [8]  
new_V = matmul(new_emb, Wv)  # [8] → [8]

# 3. 将新的 K, V 添加到缓存
cache_K = concat(cache_K, new_K)  # [3, 8] → [4, 8]
cache_V = concat(cache_V, new_V)  # [3, 8] → [4, 8]

# 4. 计算注意力（只用新的 Q）
scores = matmul(new_Q, cache_K.T)  # [8] × [8, 4] = [4]
# scores = [s0, s1, s2, s3]  # 新token与所有之前token的相关性

# 5. 不需要mask（因为只计算当前token）
attention_weights = softmax(scores)  # [4]
# 例如: [0.15, 0.28, 0.32, 0.25]

# 6. 加权求和
output = matmul(attention_weights, cache_V)  # [4] × [4, 8] = [8]

# 7. 继续后续的FFN等...
```

**性能对比：**
```
第一次迭代（3个tokens）:
- 计算 3×3 = 9 个注意力分数
- 时间: 100ms

第二次迭代（4个tokens，使用cache）:
- 只计算 1×4 = 4 个注意力分数
- 时间: 35ms ← 快3倍！

如果有100个tokens:
- 不用cache: 100×100 = 10,000 个分数
- 用cache: 1×100 = 100 个分数
- 快 100 倍！
```

### 7.3 继续生成

```python
"Hello world" → ","
"Hello world," → " I"
"Hello world, I" → " am"
"Hello world, I am" → " Claude"
"Hello world, I am Claude" → "."

最终输出: "Hello world, I am Claude."
```

---

## 完整流程总结

```
                    第一次迭代 (Prefill)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

输入: "Hello world"
  ↓
[分词] → [1, 15043, 3186]
  ↓
[嵌入] → [[0.4, -0.1, ...], [0.8, 0.2, ...], [-0.3, 0.9, ...]]
  ↓                     [3, 8]
[Layer Norm]
  ↓
[Self-Attention]
  ├→ Q = X × Wq
  ├→ K = X × Wk  → 存入 cache
  ├→ V = X × Wv  → 存入 cache
  ├→ Scores = Q × K^T / √d
  ├→ Mask (因果掩码)
  ├→ Attention = Softmax(Scores) × V
  └→ + Residual
  ↓
[FFN]
  ├→ W1, W3 (扩展)
  ├→ Activation
  ├→ W2 (压缩)
  └→ + Residual
  ↓
[重复 n_layers 次]
  ↓
[Final Norm]
  ↓
[Output Projection] → Logits [1000]
  ↓
[Sampling] → token_id = 526 (",")


                第二次及后续迭代 (Decode)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

输入: 新token_id = 526
  ↓
[嵌入] → [1, 8]
  ↓
[Layer Norm]
  ↓
[Self-Attention with Cache]
  ├→ Q = new_token × Wq        [1, 8]
  ├→ K = new_token × Wk → 追加到 cache_K [4, 8]
  ├→ V = new_token × Wv → 追加到 cache_V [4, 8]
  ├→ Scores = Q × cache_K^T    [1, 4]
  ├→ 不需要 Mask（只看历史）
  ├→ Attention = Softmax × cache_V
  └→ + Residual
  ↓
[FFN]
  ↓
[重复 n_layers 次]
  ↓
[Output Projection] → Logits [1000]
  ↓
[Sampling] → 下一个 token


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
循环直到:
1. 生成了指定数量的tokens
2. 或者遇到 <EOS> (End of Sequence) token
3. 或者达到最大上下文长度
```

---

## 关键数值汇总

### 内存占用（LLaMA-7B，量化前）

```python
# 模型参数
tok_embeddings:  32000 × 4096 × 2B = 256 MB
Wq, Wk, Wv:      3 × 4096² × 2B = 98 MB (每层)
FFN weights:     2 × 4096×11008 × 2B = 176 MB (每层)
Total per layer: 274 MB
Total 32 layers: 8.77 GB
Output weights:  4096 × 32000 × 2B = 256 MB

模型总大小: ~9 GB (FP16)

# KV Cache (batch=1, ctx=2048)
每层 K: 2048 × 4096 × 2B = 16 MB
每层 V: 2048 × 4096 × 2B = 16 MB
32层总计: 32 × 32 MB = 1 GB

# 总内存需求(推理)
模型: 9 GB
KV Cache: 1 GB
激活值: 0.5 GB
总计: ~10.5 GB
```

### 计算量（每个token）

```python
# 第一次迭代 (n_tokens = 10)
Attention: 10² × 32 × 4096² ≈ 53G FLOPs
FFN:       10 × 32 × 2 × 4096 × 11008 ≈ 29G FLOPs
Total: ~82G FLOPs

# 后续迭代 (使用cache)
Attention: 10 × 32 × 4096² ≈ 5.3G FLOPs (减少10倍!)
FFN:       1 × 32 × 2 × 4096 × 11008 ≈ 2.9G FLOPs
Total: ~8.2G FLOPs

# GPU性能
A100: 312 TFLOPS (FP16)
理论生成速度: 312T / 8.2G ≈ 38,000 tokens/s

# 实际（受内存带宽限制）
~50-100 tokens/s (单batch)
```

---

## 🎯 理解检查清单

学完这个演练，你应该能回答：

- [ ] BPE分词如何将 "Hello world" 拆分成tokens?
- [ ] 嵌入矩阵的形状是什么？如何查找？
- [ ] Q、K、V 三个矩阵各有什么作用？
- [ ] 注意力分数矩阵的 [i, j] 位置代表什么？
- [ ] 为什么需要因果掩码？
- [ ] Softmax后的权重和为多少？
- [ ] KV Cache 为什么能加速？节省了什么计算？
- [ ] 为什么第一个token生成最慢？
- [ ] 温度参数如何影响输出？
- [ ] 为什么输出投影只用最后一个token？

---

## 🚀 下一步实践

### 1. 代码追踪
```bash
# 在 llama.cpp 中添加打印，观察实际数值
cd /Users/apse/Code/study_code/llama.cpp

# 修改 src/llama.cpp，在关键位置添加:
fprintf(stderr, "Q shape: [%d, %d]\n", Q->ne[0], Q->ne[1]);
fprintf(stderr, "K shape: [%d, %d]\n", K->ne[0], K->ne[1]);

# 编译运行
make -j8
./llama-cli -m models/tinyllama.gguf -p "Hello world" -n 1
```

### 2. 手工计算
```python
# 创建一个 2x2 的简化注意力计算
import numpy as np

Q = np.array([[1, 2], [3, 4]])
K = np.array([[1, 0], [0, 1]])
V = np.array([[1, 1], [2, 2]])

scores = Q @ K.T / np.sqrt(2)
print("Scores:", scores)

# 应用mask
mask = np.triu(np.ones_like(scores) * -np.inf, k=1)
scores_masked = scores + mask
print("Masked:", scores_masked)

# Softmax
attention = np.exp(scores_masked) / np.exp(scores_masked).sum(axis=1, keepdims=True)
print("Attention:", attention)

# Output
output = attention @ V
print("Output:", output)
```

### 3. 可视化注意力
```python
# 使用 transformers 库获取真实的注意力权重
from transformers import AutoModel, AutoTokenizer
import matplotlib.pyplot as plt
import seaborn as sns

model = AutoModel.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0", output_attentions=True)
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

text = "Hello world"
inputs = tokenizer(text, return_tensors="pt")
outputs = model(**inputs)

# 第0层第0头的注意力
attn = outputs.attentions[0][0, 0].detach().numpy()
tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

plt.figure(figsize=(8, 8))
sns.heatmap(attn, xticklabels=tokens, yticklabels=tokens, annot=True, fmt='.2f')
plt.title('Attention Weights (Layer 0, Head 0)')
plt.savefig('attention_heatmap.png')
```

---

## ❓ 关于嵌入的常见问题（FAQ）

### Q1: 嵌入向量的每个维度到底代表什么？

**A:** 没有人确切知道！这是深度学习的"黑盒"特性之一。

但我们可以通过分析发现一些模式：
```python
# 研究人员发现的一些模式（简化）
dim_42: 似乎编码"过去时态"
  - "ran" → 0.8
  - "jumped" → 0.7  
  - "run" → -0.3  (现在时)

dim_173: 似乎编码"情感"
  - "happy" → 0.9
  - "sad" → -0.8
  - "table" → 0.0  (中性词)

但大多数维度是多个概念的混合，很难解释。
```

### Q2: 为什么同一个词在不同模型中嵌入不同？

**A:** 每个模型独立训练，学到的表示不同。

```
LLaMA-7B:   "cat" → [0.5, 0.8, -0.3, ...]
GPT-4:      "cat" → [0.2, -0.6, 0.9, ...]
BERT:       "cat" → [-0.4, 0.7, 0.1, ...]

虽然数值不同，但都学到了：
- "cat" 和 "dog" 相似
- "cat" 和 "table" 不相似

就像不同的人对"猫"有不同的联想，但都知道猫和狗类似。
```

### Q3: 能否可视化嵌入空间？

**A:** 可以！但需要降维（从4096维降到2D/3D）

```python
# 使用 t-SNE 或 PCA 降维
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

# 假设有100个词的嵌入
embeddings = model.get_embeddings(word_list)  # [100, 4096]

# 降到 2D
tsne = TSNE(n_components=2)
embeddings_2d = tsne.fit_transform(embeddings)  # [100, 2]

# 可视化
plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1])
for i, word in enumerate(word_list):
    plt.annotate(word, (embeddings_2d[i, 0], embeddings_2d[i, 1]))
plt.show()

# 你会看到：
# - 颜色词聚在一起
# - 动物词聚在一起  
# - 数字聚在一起
```

### Q4: 为什么训练能让相似词聚在一起？

**A:** 这是预测任务的自然结果。

```
模型看到很多句子：
"The [cat/dog/bird] is sleeping"
"A [cat/dog/bird] ran away"

为了预测这些句子：
- 模型发现 cat/dog/bird 可以互换
- 为了共享知识，把它们的向量调得相似
- 这样学到针对"cat"的知识也能用于"dog"

数学上：
相似的词 → 出现在相似的上下文 → 梯度下降让它们靠近
```

### Q5: 嵌入是固定的吗？

**A:** 在推理时输入嵌入固定，但会被Transformer更新。

**1. 静态嵌入（传统Word2Vec）**
```
"bank" → [0.5, 0.3, ...] ← 不管上下文，总是这个向量

问题：
"river bank" 和 "bank account" 中的 bank 意思不同
但向量相同！
```

**2. 上下文嵌入（Transformer，包括LLaMA）**
```
输入嵌入是固定的：
"bank" → [0.5, 0.3, ...]  (初始)

经过 Transformer 层后：
"river bank" → [0.7, 0.8, ...]   (河岸的意思)
"bank account" → [0.2, -0.5, ...] (银行的意思)

每一层都在更新表示，融入上下文！
```

### Q6: 为什么不用 One-Hot 编码？

**A:** One-Hot 太稀疏，浪费内存和计算。

```
One-Hot 编码：
"cat"   → [0, 0, 0, 0, 1, 0, 0, ...] ← 32000维，只有1个1
"dog"   → [0, 0, 1, 0, 0, 0, 0, ...] ← 32000维，只有1个1
                ↑
                完全正交，无法表示相似性！

问题：
1. 内存：32000维 vs 4096维
2. 稀疏：99.9%都是0，浪费
3. 无语义：cat和dog距离 = cat和table距离

嵌入：
"cat"   → [0.5, 0.8, -0.3, 0.1, ...] ← 4096维，密集
"dog"   → [0.6, 0.7, -0.2, 0.2, ...] ← 相似！
"table" → [-0.1, 0.2, 0.8, -0.5, ...]← 不同！
```

### Q7: 中文和英文的嵌入一样吗？

**A:** 在同一个模型中，所有语言共享嵌入空间！

```
多语言模型（如 LLaMA）训练时看到多种语言：

嵌入空间：
"cat" (英文) → [0.5, 0.8, ...]
"猫" (中文)   → [0.52, 0.78, ...] ← 非常接近！
"gato" (西班牙) → [0.48, 0.82, ...]

"dog" (英文) → [0.6, 0.7, ...]
"狗" (中文)   → [0.58, 0.72, ...]

模型学到：
- 跨语言的相似性
- "cat" 和 "猫" 应该靠近
- 甚至可以做翻译！
```

### Q8: 新词怎么办？模型没见过的词？

**A:** 使用子词（Subword）分词！

```
训练时没见过 "ChatGPT":

BPE 分词：
"ChatGPT" → ["Chat", "G", "PT"]
             ↓       ↓    ↓
嵌入查找：   [vec1] [vec2] [vec3]

每个子词都有嵌入：
- "Chat" 在训练中见过（"chat", "chatting"）
- "G" 是一个字母
- "PT" 可能在其他词中见过

组合起来就能表示 "ChatGPT"！

这就是为什么：
- 词汇表可以保持较小（32K）
- 但能表示无限多的词
```

### Q9: 怎么验证嵌入是否学得好？

**A:** 几个经典测试：

```python
# 1. 类比测试
king - man + woman ≈ queen
paris - france + italy ≈ rome

# 2. 相似度测试
similarity("doctor", "nurse") > similarity("doctor", "banana")

# 3. 聚类测试
颜色词聚在一起：
cluster = ["red", "blue", "green", "yellow"]

# 4. 分类测试
用嵌入训练简单分类器：
情感分析：positive vs negative
主题分类：sports vs politics

如果这些测试都通过 → 嵌入质量好！
```

### Q10: 嵌入和模型大小的关系？

**A:** 嵌入只是模型的一小部分。

```
LLaMA-7B：
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
嵌入层:        0.25 GB  (3.6%)
Transformer:   6.5 GB   (93%)  
输出层:        0.25 GB  (3.6%)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
总计:          7 GB

大部分参数在 Transformer 中！
嵌入主要影响：
- 词汇表大小（多少个词）
- 输入输出的内存占用
```

---

现在你已经完整理解了 LLaMA 的推理过程！🎉
