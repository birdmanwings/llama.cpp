# 大模型推理核心概念速查表

## 📊 完整推理流程图

```
用户输入文本
    ↓
[1] 分词 Tokenization
    "Quantum mechanics" → [13536, 398, 7337]
    ↓
[2] 嵌入 Embedding  
    Token IDs → 嵌入向量 (4096维)
    ↓
[3] Transformer (32层循环)
    ├─ Layer Norm
    ├─ Self-Attention ⭐
    │   ├─ Q = input × Wq
    │   ├─ K = input × Wk (缓存)
    │   ├─ V = input × Wv (缓存)
    │   ├─ Score = Q × K^T
    │   ├─ Mask (只看之前的token)
    │   ├─ Softmax
    │   └─ Output = Score × V
    ├─ Residual + Layer Norm
    └─ Feed-Forward Network
        ├─ W1: 4096 → 11008
        └─ W2: 11008 → 4096
    ↓
[4] 输出投影
    最后一层 → Logits (32000个, 每个词一个分数)
    ↓
[5] 采样 Sampling
    根据 Logits 选择下一个 token
    ↓
[6] 循环
    添加新 token 到输入，返回步骤 1
```

## 🎯 关键数据结构

### 1. Token（词元）
```
类型：整数 ID
示例：
- "Quantum" → [13536, 398]  (拆分成子词)
- " is" → [338]             (包含空格)
- 词汇表大小：32,000 (LLaMA)
```

### 2. Embedding（嵌入向量）
```
维度：[n_tokens, n_embd]
示例：[4, 4096] - 4个token，每个4096维
作用：将离散的 token ID 转为连续向量
```

### 3. ggml_tensor（张量结构）
```c
struct ggml_tensor {
    enum ggml_type type;        // F32, F16, Q4_0 等
    int n_dims;                 // 维度数量 (1-4)
    int64_t ne[4];             // 每个维度的元素数量
    size_t nb[4];              // 步长（字节）
    enum ggml_op op;           // NONE, MUL_MAT, ADD 等
    struct ggml_tensor *src[4]; // 操作的输入源
    void *data;                // 实际数据指针
    char name[64];             // 调试用名称
};
```

### 4. KV Cache（键值缓存）
```c
struct llama_kv_cache {
    ggml_tensor *k;  // [n_layers, n_ctx, n_embd]
    ggml_tensor *v;  // [n_layers, n_ctx, n_embd]
    int n;           // 当前缓存的token数量
};

缓存大小估算：
- 单层: n_ctx × n_embd × 2 (K和V) × size_of_type
- LLaMA-7B: 2048 × 4096 × 2 × 32 × 2bytes ≈ 1GB
```

## 🧮 核心数学操作

### 1. 矩阵乘法（最频繁的操作）
```
Q = Input × Wq
维度：[batch, n_tokens, n_embd] × [n_embd, n_embd]
    = [batch, n_tokens, n_embd]

计算量：O(n_tokens × n_embd²)
```

### 2. Self-Attention 分数计算
```
Score = Q × K^T / √(d_k)

示例：4个token的注意力矩阵
         Token1  Token2  Token3  Token4
Token1  [  ✓      -       -       -   ]
Token2  [  ✓      ✓       -       -   ]  
Token3  [  ✓      ✓       ✓       -   ]
Token4  [  ✓      ✓       ✓       ✓   ]

Mask: 只能看到当前和之前的token（因果性）
```

### 3. Softmax（将分数转为概率）
```python
def softmax(x):
    exp_x = np.exp(x - np.max(x))  # 数值稳定
    return exp_x / exp_x.sum()

输入：  [2.5, 1.0, 0.5]
输出：  [0.71, 0.18, 0.11]  # 和为1
```

## ⚡ 性能优化技术

### 1. KV Cache（最重要的优化）
```
第一次迭代（4个token）：
- 计算所有 K, V: O(4 × n_embd²)
- 保存到缓存

第二次迭代（+1个token）：
- 只计算新token的 K, V: O(1 × n_embd²)
- 从缓存读取前4个: O(1)
- 拼接：[cached_K, new_K]

节省：75% 的计算量！
序列越长，节省越多！
```

**为什么 K、V 可以缓存？**
- 每个token的K和V只依赖于**之前**的token
- 新token加入不会改变旧token的K和V
- 但Q不能缓存，因为只需要**当前**token的Q

### 2. 量化（Quantization）
```
精度 vs 速度 vs 内存

F32:   32 bits/weight  |████████| 慢  | 大  | 最准确
F16:   16 bits/weight  |████    | 中  | 中  | 很准确  
Q8_0:   8 bits/weight  |██      | 快  | 小  | 较准确
Q4_K_M: 4 bits/weight  |█       | 很快| 很小| 可接受

LLaMA-7B 模型大小：
- F32: 28GB
- F16: 14GB
- Q4_K_M: 4GB ← 常用

量化方法：分组量化，保留scale因子
```

### 3. 批处理（Batching）
```
单个请求：
- Input: [1, n_tokens, n_embd]
- 利用率：低

批量请求：
- Input: [batch_size, n_tokens, n_embd]  
- 利用率：高（GPU并行）
- 但需要处理不同长度的输入（padding）
```

### 4. Flash Attention（未来优化方向）
```
传统注意力：
1. 计算整个 Q×K^T 矩阵: O(n²) 内存
2. Softmax
3. 乘以 V

Flash Attention：
- 分块计算，不保存整个中间矩阵
- 内存：O(n²) → O(n)
- 速度：更快（减少内存访问）
```

## 🔧 重要参数说明

### 模型参数
```
n_vocab = 32000      # 词汇表大小
n_embd = 4096        # 模型维度（embedding size）
n_layers = 32        # Transformer层数
n_heads = 32         # 多头注意力的头数
n_ctx = 2048         # 最大上下文长度
n_ff = 11008         # FFN中间维度（约2.7×n_embd）

参数量计算：
- Embedding: n_vocab × n_embd = 131M
- 每层: 约 4×n_embd² + 3×n_embd×n_ff ≈ 201M
- 总计: 131M + 32×201M ≈ 6.7B ✓
```

### 推理参数
```bash
--temp 0.8          # 温度（0=确定，1=随机）
--top-k 40          # 只考虑概率最高的k个token
--top-p 0.9         # 累积概率阈值
--repeat-penalty 1.1 # 惩罚重复
--ctx-size 2048     # 上下文窗口
--batch-size 512    # prompt处理批次大小
--n-gpu-layers 32   # 使用GPU的层数
```

## 🎨 可视化理解

### Tensor形状流转（LLaMA-7B，4个token示例）
```
Tokens: [batch=1, seq=4]
    ↓ embedding lookup
Embedded: [1, 4, 4096]
    ↓ Layer 1
Input: [1, 4, 4096]
    ├─ Wq: [4096, 4096]
    ├─ Wk: [4096, 4096]  
    └─ Wv: [4096, 4096]
    ↓ matmul
Q: [1, 4, 4096]
K: [1, 4, 4096]
V: [1, 4, 4096]
    ↓ transpose K
K^T: [1, 4096, 4]
    ↓ Q × K^T
Score: [1, 4, 4]  ← 注意力矩阵！
    ↓ masked softmax
Score: [1, 4, 4]
    ↓ Score × V
Output: [1, 4, 4096]
    ↓ ... FFN ...
Layer1_out: [1, 4, 4096]
    ↓ ... 重复32层 ...
Final: [1, 4, 4096]
    ↓ output projection [4096, 32000]
Logits: [1, 4, 32000]
    ↓ 只取最后一个token
Logits: [1, 32000]
    ↓ sampling
Next_token: [1]
```

### 多头注意力（Multi-Head Attention）
```
单头（文章简化版）：
Q, K, V: [n_tokens, n_embd]

多头（实际 LLaMA）：
n_heads = 32
head_dim = n_embd / n_heads = 128

Q: [n_tokens, n_embd] 
→ reshape → [n_tokens, n_heads, head_dim]
→ 32个并行的注意力计算
→ concat → [n_tokens, n_embd]

优势：
- 学习不同类型的依赖关系
- 增加模型容量
- 更好的并行性
```

## 💡 关键洞察

### 为什么是 Transformer？
1. **并行化**：不像RNN需要顺序计算
2. **长程依赖**：注意力机制直接建模所有token关系
3. **可扩展**：层数、宽度都可以增加

### 为什么需要 Mask？
```
训练时：防止"作弊"，只能看到前文
推理时：保证 K、V 可以被缓存（因果性）
```

### 为什么第一个 Token 最慢？
```
第一次（Prompt Processing）：
- 处理所有 n_tokens 个输入
- 计算量：O(n_tokens²)
- KV cache 为空，需全部计算

后续（Token Generation）：  
- 每次只处理1个新token
- KV cache 命中
- 计算量：O(n_tokens)，但n_tokens大部分来自缓存

时间对比：
Prompt (4 tokens): 20ms
Gen token 1: 50ms  ← 最慢
Gen token 2: 50ms
Gen token 3: 50ms
...
```

### 计算瓶颈在哪？
```
理论FLOPS（A100 GPU）：312 TFLOPS

实际瓶颈：
1. 内存带宽（GPU ↔ HBM）
2. 矩阵乘法中的数据移动
3. 小batch时GPU利用率低

优化方向：
→ 量化：减少数据移动
→ Flash Attention：减少内存访问
→ Batch：提高GPU利用率
→ Model Parallelism：大模型分片
```

## 📚 术语对照表

| 英文 | 中文 | 说明 |
|------|------|------|
| Token | 词元 | 文本的基本单位 |
| Embedding | 嵌入 | token的向量表示 |
| Attention | 注意力 | 计算token间关系的机制 |
| Query/Key/Value | 查询/键/值 | 注意力机制的三个向量 |
| Logits | 原始分数 | softmax之前的输出 |
| Sampling | 采样 | 从logits选择token的过程 |
| Temperature | 温度 | 控制随机性的参数 |
| Quantization | 量化 | 降低精度以节省内存 |
| Context window | 上下文窗口 | 模型能处理的最大长度 |
| Inference | 推理 | 使用模型生成输出的过程 |
| FLOPS | 浮点运算次数 | 性能度量单位 |
| KV Cache | 键值缓存 | 避免重复计算的优化 |
| Causal mask | 因果掩码 | 防止看到未来token |
| Autoregressive | 自回归 | 基于历史生成未来 |

## 🚀 快速记忆要点

**三个核心**：
1. Tokenization → Embedding → Transformer
2. Self-Attention = Q × K^T × V
3. KV Cache = 速度提升的关键

**两个对比**：
1. 第一次慢（处理prompt），后续快（利用cache）
2. 精度高内存大（F32），精度低内存小（Q4）

**一个循环**：
生成token → 添加到输入 → 再生成 → 循环

记住这个公式：
```
下一个token = Sampling(Transformer(Embedding(Tokenize(输入 + 之前的输出))))
```

## 🎓 深入学习资源

- **Article1.md**：你已经读过的详细技术文章
- **learning_roadmap.md**：系统学习计划
- **quick_start_guide.md**：动手实验指南
- **Illustrated Transformer**：可视化理解
- **llama.cpp 源码**：真实实现

祝学习顺利！记住：理解概念 → 看代码 → 动手改 → 深入优化 🎯
