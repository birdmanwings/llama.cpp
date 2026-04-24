# 分步学习指南索引

你现在有两种学习方式：

## 📚 方式一：分步详解（推荐新手）

在 [inference_steps/](inference_steps/) 文件夹中，每个文件专注一个概念：

### 开始学习
1. **从这里开始** → [inference_steps/README.md](inference_steps/README.md)
2. **总体流程** → [inference_steps/00_overview.md](inference_steps/00_overview.md)

### 核心步骤
- **预归一化详解** → [inference_steps/03_layer_normalization.md](inference_steps/03_layer_normalization.md) ⭐ 新增
  - 为什么需要归一化？
  - RMS Norm vs Layer Norm
  - 数值示例
  - 可视化效果

### 其他步骤（即将添加）
- 01_tokenization.md - 分词
- 02_embedding.md - 嵌入  
- 04_self_attention.md - 自注意力
- 05_feedforward.md - 前馈网络
- 06_residual_connection.md - 残差连接
- 07_output_projection.md - 输出投影
- 08_sampling.md - 采样
- 09_kv_cache.md - KV缓存

## 📖 方式二：完整文档（适合系统学习）

- [article1.md](article1.md) - 原始技术文章（完整详细）
- [inference_walkthrough_with_examples.md](inference_walkthrough_with_examples.md) - 带数值示例的完整演练
- [concepts_cheatsheet.md](concepts_cheatsheet.md) - 核心概念速查表

## 🎯 快速导航

**我想理解...**
- 嵌入是什么 → [inference_walkthrough_with_examples.md#步骤-2嵌入层](inference_walkthrough_with_examples.md)
- Layer Norm 作用 → [inference_steps/03_layer_normalization.md](inference_steps/03_layer_normalization.md) ⭐
- 注意力机制 → [inference_walkthrough_with_examples.md#步骤-3transformer-第-1-层处理](inference_walkthrough_with_examples.md)
- KV Cache 原理 → [inference_walkthrough_with_examples.md#步骤-72-第二次迭代利用-kv-cache](inference_walkthrough_with_examples.md)

## 🛠️ 工具和脚本

- [visualize_embeddings.py](visualize_embeddings.py) - 嵌入可视化脚本
- [learning_roadmap.md](learning_roadmap.md) - 完整学习计划
- [quick_start_guide.md](quick_start_guide.md) - 动手实践指南

## 📊 推荐学习路径

```
Day 1: 理解概念
├─ inference_steps/00_overview.md (总览)
├─ inference_steps/03_layer_normalization.md (归一化)
└─ concepts_cheatsheet.md (速查)

Day 2: 深入机制  
├─ inference_walkthrough_with_examples.md (步骤2: 嵌入)
├─ inference_walkthrough_with_examples.md (步骤3: 自注意力)
└─ 运行 visualize_embeddings.py

Day 3: 代码实践
├─ quick_start_guide.md (实验指南)
├─ 编译 llama.cpp
└─ 追踪代码执行

Day 4+: 系统学习
└─ 按照 learning_roadmap.md 继续
```

---

**立即开始**: [inference_steps/README.md](inference_steps/README.md)
