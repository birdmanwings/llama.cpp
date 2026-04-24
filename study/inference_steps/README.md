# LLaMA 推理流程分步详解

> 将完整的推理过程拆分成独立的章节，每个文件专注于一个核心概念。

## 📚 文档目录

### 基础流程
1. **[00_overview.md](00_overview.md)** - 推理全流程概览
2. **[01_tokenization.md](01_tokenization.md)** - 分词：文本 → Token IDs
3. **[02_embedding.md](02_embedding.md)** - 嵌入：Token IDs → 向量

### Transformer 核心
4. **[03_layer_normalization.md](03_layer_normalization.md)** - 预归一化：为什么需要？
5. **[04_self_attention.md](04_self_attention.md)** - 自注意力机制：完整数学推导
6. **[05_multi_head_attention.md](05_multi_head_attention.md)** - 多头注意力：LLaMA 的实际计算
7. **[06_residual_connection.md](06_residual_connection.md)** - 残差连接：深度网络的关键
8. **[07_feedforward_network.md](07_feedforward_network.md)** - 前馈网络：非线性变换与知识存储
9. **[08_output_projection.md](08_output_projection.md)** - 输出投影：从向量到词表
10. **[09_sampling.md](09_sampling.md)** - 采样策略：温度、Top-k、Top-p
11. **[10_kv_cache.md](10_kv_cache.md)** - KV 缓存：推理加速的关键优化

### 输出与优化
8. **[08_output_projection.md](08_output_projection.md)** - 输出投影：生成下一个词的概率
9. **[09_sampling.md](09_sampling.md)** - 采样策略：选择下一个词
10. **[10_kv_cache.md](10_kv_cache.md)** - KV 缓存：速度优化的关键

## 🎯 学习路径

### 初学者路线（理解概念）
```
00_overview → 01_tokenization → 02_embedding 
    ↓
04_self_attention → 08_sampling
    ↓
09_kv_cache
```

### 深入理解路线（技术细节）
```
按照 01 → 10 的顺序阅读所有文档
每个文档都有：
• 概念解释
• 数值示例
• 代码演示
• 可视化图示
```

### 问题驱动路线
- 为什么需要归一化？ → **03_layer_normalization.md**
- 注意力是怎么计算的？ → **04_self_attention.md**
- 为什么是√d_k缩放？ → **04_self_attention.md** (完整推导)
- 多头注意力如何工作？ → **05_multi_head_attention.md**
- 为什么要"加回去"？ → **06_residual_connection.md**
- 如何防止梯度消失？ → **06_residual_connection.md**
- 为什么第一个 token 最慢？ → **10_kv_cache.md**
- 如何控制输出随机性？ → **09_sampling.md**

## 📊 推理流程图

```
用户输入: "Hello world"
    ↓
┌─────────────────────────────────┐
│  01. 分词 (Tokenization)        │
│  "Hello world" → [1, 15043, 3186]│
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  02. 嵌入 (Embedding)            │
│  IDs → 向量矩阵 [3, 4096]       │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  Transformer 层 (重复32次)      │
│  ┌───────────────────────────┐  │
│  │ 03. Layer Norm            │  │
│  └───────────────────────────┘  │
│  ┌───────────────────────────┐  │
│  │ 04. Self-Attention        │  │
│  │     • 计算 Q, K, V        │  │
│  │     • 注意力分数          │  │
│  │     • 加权求和            │  │
│  └───────────────────────────┘  │
│  ┌───────────────────────────┐  │
│  │ 06. Residual Connection   │  │
│  └───────────────────────────┘  │
│  ┌───────────────────────────┐  │
│  │ 03. Layer Norm            │  │
│  └───────────────────────────┘  │
│  ┌───────────────────────────┐  │
│  │ 05. Feed-Forward Network  │  │
│  └───────────────────────────┘  │
│  ┌───────────────────────────┐  │
│  │ 06. Residual Connection   │  │
│  └───────────────────────────┘  │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  07. 输出投影               │
│  [3, 4096] → [32000] Logits     │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  08. 采样 (Sampling)             │
│  Logits → 选择 token_id          │
└─────────────────────────────────┘
    ↓
输出: ","
    ↓
┌─────────────────────────────────┐
│  09. 使用 KV Cache 循环生成     │
└─────────────────────────────────┘
```

## 🔧 使用建议

### 阅读每个文档时
1. **先看概念解释** - 理解"是什么"
2. **再看数值示例** - 理解"怎么算"
3. **对照代码** - 理解"怎么实现"
4. **动手实验** - 自己算一遍

### 实践建议
```bash
# 每读完一个概念，就在代码中找到对应位置
cd /Users/apse/Code/study_code/llama.cpp

# 例如：读完 Layer Normalization 后
grep -r "layer_norm\|rms_norm" src/llama.cpp

# 读完 Self-Attention 后
grep -r "ggml_mul_mat.*wq\|ggml_mul_mat.*wk" src/llama.cpp
```

## 📝 参考资料

### 核心文档（本项目）
- [article1.md](../article1.md) - 完整技术文章
- [concepts_cheatsheet.md](../concepts_cheatsheet.md) - 核心概念速查
- [learning_roadmap.md](../learning_roadmap.md) - 学习路线图

### 外部资源
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - 原论文
- [llama.cpp GitHub](https://github.com/ggerganov/llama.cpp)

## ❓ 常见问题快速导航

| 问题 | 答案文档 |
|------|----------|
| 什么是嵌入？为什么需要嵌入？ | [02_embedding.md](02_embedding.md) |
| Layer Norm 是什么？为什么要归一化？ | [03_layer_normalization.md](03_layer_normalization.md) |
| Q、K、V 是什么？ | [04_self_attention.md](04_self_attention.md) |
| 为什么要 mask？ | [04_self_attention.md](04_self_attention.md#因果掩码) |
| 残差连接有什么用？ | [06_residual_connection.md](06_residual_connection.md) |
| 温度参数是什么？ | [08_sampling.md](08_sampling.md#温度采样) |
| KV Cache 如何加速？ | [09_kv_cache.md](09_kv_cache.md) |

---

**开始学习**: 从 [00_overview.md](00_overview.md) 开始！
