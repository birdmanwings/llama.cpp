# 00. llama.cpp 整体架构概览

> 目标：在看代码之前，建立对整个项目的全局认知

---

## 📖 目录

1. [项目是什么](#项目是什么)
2. [三层架构](#三层架构)
3. [关键数据流：从文本到文本](#关键数据流从文本到文本)
4. [核心目录速览](#核心目录速览)
5. [关键设计哲学](#关键设计哲学)
6. [与 PyTorch 的对比](#与-pytorch-的对比)

---

## 项目是什么

llama.cpp 是一个**纯 C/C++ 实现的 LLM 推理引擎**，目标是在没有 Python、没有 CUDA 的情况下，在各种硬件上高效运行大语言模型。

```
核心特性：
  ✓ 零依赖（不需要 PyTorch / TensorFlow）
  ✓ 跨平台（Mac / Linux / Windows / Android / iOS）
  ✓ 多硬件（CPU / Apple Metal / NVIDIA CUDA / AMD ROCm / Vulkan）
  ✓ 量化支持（INT4/INT8，大幅减少内存占用）
  ✓ 高性能（充分利用 SIMD、多线程）
```

---

## 三层架构

```
┌──────────────────────────────────────────────────────┐
│                   第3层：应用层                        │
│                                                      │
│  examples/simple/     ← 最简单的推理示例              │
│  examples/simple-chat/← 多轮对话                     │
│  tools/server/        ← HTTP API 服务（兼容OpenAI）   │
│  tools/quantize/      ← 模型量化工具                  │
│  tools/perplexity/    ← 评估工具                      │
│                                                      │
│  特点：调用 llama.h 的公共 API，不涉及内部实现          │
├──────────────────────────────────────────────────────┤
│                   第2层：llama 核心层                  │
│                                                      │
│  include/llama.h      ← 公共 API 接口定义（先读这个）  │
│  src/llama-model.cpp  ← 模型加载 + 计算图构建（核心）  │
│  src/llama-context.cpp← 推理上下文管理                │
│  src/llama-kv-cache.cpp← KV Cache 管理               │
│  src/llama-vocab.cpp  ← Tokenizer 实现               │
│  src/llama-sampler.cpp← 采样策略                      │
│  src/llama-arch.cpp   ← 架构参数（支持哪些模型）       │
│                                                      │
│  特点：知道"什么是 Transformer"，调用 GGML 做计算      │
├──────────────────────────────────────────────────────┤
│                   第1层：GGML 张量引擎                 │
│                                                      │
│  ggml/include/ggml.h  ← GGML 公共 API               │
│  ggml/src/ggml.c      ← CPU 算子实现                 │
│  ggml/src/ggml-backend.cpp← 后端调度抽象              │
│  ggml/src/ggml-metal/ ← Apple GPU 实现               │
│  ggml/src/ggml-cuda/  ← NVIDIA GPU 实现              │
│  ggml/src/gguf.cpp    ← GGUF 文件格式读写             │
│                                                      │
│  特点：只关心张量运算，不知道"Transformer"是什么        │
└──────────────────────────────────────────────────────┘
```

**层与层的关系：**
- 第3层只调用 `llama.h` 中定义的函数
- 第2层调用 `ggml.h` 中的函数构建计算图
- 第1层负责真正执行计算（CPU 或 GPU）

---

## 关键数据流：从文本到文本

```
用户输入: "今天天气怎么样？"
    │
    ▼
1. Tokenize（分词）
   llama_vocab → ["今天", "天气", "怎么样", "？"]
                → [12345,  6789,   4321,   568]
    │
    ▼
2. Embedding（词嵌入）
   token_id 查表 → [4096维浮点向量] × 4
    │
    ▼
3. Transformer 前向传播（循环 N 层）
   llama-model.cpp build_llama()
     for 每一层:
       ① RMSNorm
       ② Self-Attention（含 RoPE 位置编码）
       ③ KV Cache 读写
       ④ FFN（SwiGLU）
       ⑤ 残差连接
    │
    ▼
4. Output Projection（输出投影）
   [4096维] → [词表大小 32000 维] = logits
    │
    ▼
5. Sampling（采样）
   temperature / top-p / top-k → 选出 token_id
    │
    ▼
6. Detokenize（反分词）
   token_id → "晴"
    │
    ▼
7. 循环回到步骤 3，直到生成 <EOS>

最终输出: "晴，适合出门。"
```

---

## 核心目录速览

```
llama.cpp/
├── include/
│   └── llama.h          ← ★ 第一个要读的文件！公共 C API
├── src/
│   ├── llama.cpp        ← API 的实现入口
│   ├── llama-model.cpp  ← ★ 模型结构 + 计算图（最重要）
│   ├── llama-context.cpp← 推理上下文（管理状态）
│   ├── llama-kv-cache.cpp← KV Cache
│   ├── llama-vocab.cpp  ← BPE / SentencePiece tokenizer
│   ├── llama-sampler.cpp← 采样策略
│   └── llama-arch.cpp   ← 架构枚举（llama / mistral / qwen...）
├── ggml/
│   ├── include/ggml.h   ← ★ GGML 公共 API
│   └── src/
│       ├── ggml.c       ← 算子 CPU 实现
│       ├── ggml-backend.cpp← 后端抽象
│       ├── gguf.cpp     ← 文件格式
│       ├── ggml-metal/  ← Apple GPU
│       └── ggml-cuda/   ← NVIDIA GPU
├── common/
│   ├── arg.cpp          ← 命令行参数解析
│   ├── sampling.cpp     ← 高级采样封装
│   └── chat.cpp         ← 对话模板处理
├── examples/
│   └── simple/simple.cpp← ★ 最简单的推理示例（第四阶段从这里开始）
└── tools/
    ├── server/          ← HTTP 推理服务
    └── quantize/        ← 量化工具
```

---

## 关键设计哲学

### 1. 计算图与延迟执行

```
llama.cpp 不是"立即执行"的：

// 这行代码不计算，只是"登记一个节点"
struct ggml_tensor * result = ggml_mul_mat(ctx, A, B);

// 这才真正执行所有计算
ggml_backend_graph_compute(backend, graph);

类比：
  Python list comprehension 是立即执行
  llama.cpp 像 SQL 的"查询计划"——先规划，再执行
  
好处：
  ✓ 可以整体优化计算图（算子融合、内存复用）
  ✓ 同一套图可以在 CPU/GPU 上执行
  ✓ 方便 batch 处理
```

### 2. 内存所有权（Arena/Pool）

```
GGML 使用内存池（ggml_context）管理所有张量：

struct ggml_context * ctx = ggml_init({
    .mem_size = 1024 * 1024 * 1024,  // 1GB 内存池
    .mem_buffer = NULL,
});

// 在内存池中分配张量（不是 malloc）
struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 4096);

// 释放时，整个内存池一次性释放
ggml_free(ctx);

好处：
  ✓ 极快的分配（只是移动指针）
  ✓ 避免内存碎片
  ✓ 方便内存对齐（对 SIMD 很重要）
```

### 3. 量化存储，计算时反量化

```
磁盘上的模型权重：INT4 量化（节省75%内存）
计算时：部分反量化为 FP16/FP32

这是 llama.cpp 在消费级硬件上运行大模型的关键
（详见 03_gguf_format.md）
```

---

## 与 PyTorch 的对比

| 概念 | PyTorch | llama.cpp (GGML) |
|------|---------|-----------------|
| 张量 | `torch.Tensor` | `struct ggml_tensor *` |
| 矩阵乘法 | `A @ B` | `ggml_mul_mat(ctx, A, B)` |
| 执行模式 | 立即执行（默认）| 延迟执行（构图 + 执行） |
| 内存管理 | 引用计数 / GC | 手动 / 内存池 |
| GPU 支持 | CUDA (自动) | 后端插件 (Metal/CUDA/Vulkan) |
| 量化 | 需要额外库 | 原生支持 GGUF 量化格式 |
| 部署 | 需要 Python | 纯 C/C++，零依赖 |

---

## 下一步

→ [01_build_and_run.md](01_build_and_run.md)：先把项目跑起来
