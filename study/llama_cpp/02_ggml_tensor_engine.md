# 02. GGML 张量引擎

> 目标：理解 llama.cpp 的数学计算底座——GGML

对应代码：`ggml/include/ggml.h`，`ggml/src/ggml.c`，`ggml/src/ggml-backend.cpp`

---

## 📖 目录

- [02. GGML 张量引擎](#02-ggml-张量引擎)
  - [📖 目录](#-目录)
  - [GGML 是什么](#ggml-是什么)
  - [核心数据结构：ggml\_tensor](#核心数据结构ggml_tensor)
  - [内存管理：ggml\_context](#内存管理ggml_context)
  - [计算图机制](#计算图机制)
    - [两阶段：构图 vs 执行](#两阶段构图-vs-执行)
    - [计算图的样子](#计算图的样子)
    - [为什么要这样设计？](#为什么要这样设计)
  - [常用算子](#常用算子)
  - [Backend 后端系统](#backend-后端系统)
  - [量化类型](#量化类型)
  - [代码阅读路径](#代码阅读路径)
  - [下一步](#下一步)

---

## GGML 是什么

GGML（Georgi Gerganov Machine Learning）是 llama.cpp 的张量计算库，类似于一个轻量级的 PyTorch，但完全用 C 实现，零依赖。

```
GGML 的职责：
  ✓ 定义张量（ggml_tensor）
  ✓ 提供数学算子（矩阵乘法、加法、softmax 等）
  ✓ 管理计算图
  ✓ 在不同硬件上执行计算（CPU/GPU）
  
GGML 不关心：
  ✗ 什么是 Transformer
  ✗ 什么是 attention
  ✗ 模型的语义
  → 这些都由上层的 llama 核心层负责
```

---

## 核心数据结构：ggml_tensor

**代码位置：** `ggml/include/ggml.h` 搜索 `struct ggml_tensor`

```c
struct ggml_tensor {
    enum ggml_type    type;     // 数据类型：F32 / F16 / Q4_K / Q8_0 等
    
    int64_t  ne[GGML_MAX_DIMS]; // 各维度大小，如 [4096, 4096, 1, 1]
    size_t   nb[GGML_MAX_DIMS]; // 各维度的字节步长（stride）
    
    void   * data;              // 实际数据指针
    
    // 计算图相关
    enum ggml_op  op;           // 该张量由什么操作产生
    struct ggml_tensor * src[GGML_MAX_SRC]; // 操作的输入张量
    
    char name[GGML_MAX_NAME];   // 调试用名称
};
```

**与 PyTorch 的对比：**

```python
# PyTorch
import torch
x = torch.zeros(4096, 4096, dtype=torch.float32)
print(x.shape)   # torch.Size([4096, 4096])
print(x.stride()) # (4096, 1)
```

```c
// GGML
struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 4096);
// x->ne = {4096, 4096, 1, 1}
// x->nb = {4, 4*4096, 4*4096*4096, ...}  （字节步长）
```

---

## 内存管理：ggml_context

GGML 使用内存池（Arena）管理所有张量的内存，避免频繁的 malloc/free。

```c
// 初始化内存池
struct ggml_init_params params = {
    .mem_size   = 256 * 1024 * 1024,  // 256 MB 内存池
    .mem_buffer = NULL,               // NULL = 自动 malloc
    .no_alloc   = false,
};
struct ggml_context * ctx = ggml_init(params);

// 在内存池中分配张量（O(1)，只是移动指针）
struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 4096);
struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4096);

// 使用完毕，释放整个内存池
ggml_free(ctx);  // 一次性释放所有张量
```

**为什么这样设计？**

```
传统方式：每个张量单独 malloc/free
  问题：
    - 内存碎片
    - 频繁系统调用（慢）
    - 容易内存泄漏

GGML 内存池：
  pool: [w_data | b_data | tmp1 | tmp2 | ...]
              ↑
          只需一个指针，向右移动就是"分配"

  好处：
    ✓ 极快（无系统调用）
    ✓ 无碎片
    ✓ 内存对齐（对 SIMD 指令关键）
    ✓ 释放简单（free 整个 pool）
```

---

## 计算图机制

这是 GGML 与 PyTorch 最大的区别：**延迟执行**。

### 两阶段：构图 vs 执行

```c
// ====== 阶段1：构图（不计算，只记录操作） ======

struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 512);
struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 256);

// ggml_mul_mat 不会立即计算！
// 只是创建一个新节点，记录"这个节点 = a × b"
struct ggml_tensor * c = ggml_mul_mat(ctx, a, b);  // a × b → shape [4096, 256]

struct ggml_tensor * d = ggml_add(ctx, c, bias);   // c + bias

// ====== 阶段2：构建计算图 ======
struct ggml_cgraph * graph = ggml_new_graph(ctx);
ggml_build_forward_expand(graph, d);  // 从输出节点反向追踪，确定执行顺序

// ====== 阶段3：执行 ======
ggml_backend_graph_compute(backend, graph);  // 现在才真正计算

// ====== 读取结果 ======
float * result = (float *) d->data;
```

### 计算图的样子

```
节点 d（加法）
  ├── 节点 c（矩阵乘法）
  │     ├── 节点 a（叶子节点，模型权重）
  │     └── 节点 b（叶子节点，输入数据）
  └── 节点 bias（叶子节点，偏置）

执行顺序：a, b → c → bias → d
```

### 为什么要这样设计？

```
优势1：计算图优化
  可以在执行前分析整个图，做算子融合、内存复用等优化

优势2：硬件无关
  同一个图，可以在 CPU 或 GPU 上执行
  只需切换 backend

优势3：批处理
  同一个图结构，可以处理不同的输入数据（batch）
```

---

## 常用算子

以下是 llama.cpp 推理中最常用的算子，在 `ggml.h` 中查看完整签名：

```c
// 矩阵乘法（最重要！）
// 注意：GGML 的 ggml_mul_mat(ctx, A, B) 计算的是 A^T × B
// 与 PyTorch 的 torch.matmul 方向不同，需要注意
struct ggml_tensor * ggml_mul_mat(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,   // 权重矩阵（通常是模型参数）
    struct ggml_tensor  * b);  // 输入矩阵

// 逐元素操作
struct ggml_tensor * ggml_add(ctx, a, b);    // a + b
struct ggml_tensor * ggml_mul(ctx, a, b);    // a * b（逐元素）
struct ggml_tensor * ggml_scale(ctx, a, s);  // a * s（标量）

// 形状操作
struct ggml_tensor * ggml_reshape_2d(ctx, a, ne0, ne1);
struct ggml_tensor * ggml_view_2d(ctx, a, ne0, ne1, nb1, offset);  // 无拷贝视图
struct ggml_tensor * ggml_permute(ctx, a, ax0, ax1, ax2, ax3);     // 转置/置换维度
struct ggml_tensor * ggml_cont(ctx, a);  // 使张量内存连续

// 激活函数
struct ggml_tensor * ggml_silu(ctx, x);      // SiLU（LLaMA FFN 使用）
struct ggml_tensor * ggml_gelu(ctx, x);      // GELU

// Attention 相关
struct ggml_tensor * ggml_soft_max(ctx, x);  // Softmax
struct ggml_tensor * ggml_rope(ctx, x, positions, n_rot, mode);  // RoPE 位置编码
struct ggml_tensor * ggml_flash_attn_ext(...);  // Flash Attention

// Normalization
struct ggml_tensor * ggml_rms_norm(ctx, x, eps);  // RMSNorm（LLaMA 使用）
struct ggml_tensor * ggml_norm(ctx, x, eps);       // LayerNorm

// 聚合
struct ggml_tensor * ggml_sum_rows(ctx, x);
```

---

## Backend 后端系统

GGML 通过 Backend 抽象支持多种硬件，结构如下：

```
                    ggml_backend（抽象接口）
                           │
         ┌─────────────────┼─────────────────┐
         ▼                 ▼                 ▼
   CPU Backend       Metal Backend      CUDA Backend
   ggml-cpu/         ggml-metal/        ggml-cuda/
   (所有平台)          (Apple GPU)         (NVIDIA)
   
                    还有：Vulkan, ROCm, OpenCL, ...
```

**关键代码：** `ggml/src/ggml-backend.cpp`

```c
// 创建后端（自动选择最优）
ggml_backend_t backend = ggml_backend_metal_init();  // Apple GPU
// 或者
ggml_backend_t backend = ggml_backend_cpu_init();    // CPU fallback

// 执行计算图（不关心具体是哪个硬件）
ggml_backend_graph_compute(backend, graph);

// 层分割（部分层在 CPU，部分在 GPU）
// 这就是 -ngl 参数的实现原理
```

**层分割（-ngl 参数的原理）：**

```
模型有 32 层，内存不够全部放 GPU：

-ngl 24 表示前 24 层在 GPU，后 8 层在 CPU

Backend Scheduler 负责协调：
  层 0-23 → Metal backend（GPU）
  层 24-31 → CPU backend

数据在 GPU/CPU 之间自动传输
```

---

## 量化类型

GGML 支持大量量化类型，定义在 `ggml.h` 的 `enum ggml_type`：

```c
enum ggml_type {
    GGML_TYPE_F32  = 0,   // 32位浮点（训练精度）
    GGML_TYPE_F16  = 1,   // 16位浮点
    GGML_TYPE_Q4_0 = 2,   // 4位量化（每32个数共享一个缩放因子）
    GGML_TYPE_Q4_1 = 3,   // 4位量化（带偏置）
    GGML_TYPE_Q5_0 = 6,   // 5位量化
    GGML_TYPE_Q8_0 = 8,   // 8位量化
    GGML_TYPE_Q2_K = 10,  // k-quant 系列（更复杂的量化，更高质量）
    GGML_TYPE_Q3_K = 11,
    GGML_TYPE_Q4_K = 12,  // ← 常用（Q4_K_M 中的 K）
    GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_Q8_K = 15,
    // ...
};
```

**内存对比（7B 模型）：**

```
F32:   7B × 4 bytes = 28 GB  ← 训练精度
F16:   7B × 2 bytes = 14 GB
Q8_0:  7B × 1 byte  =  7 GB
Q4_K_M: 7B × 0.5bytes =  3.5 GB  ← 常用，质量好，内存小
Q2_K:  7B × 0.25bytes= 1.75 GB  ← 内存最小，但质量较差
```

量化实现在：`ggml/src/ggml-quants.c`（包含各类型的量化/反量化逻辑）

---

## 代码阅读路径

推荐按以下顺序阅读 GGML 代码：

```
1. ggml/include/ggml.h
   目标：了解有哪些算子、数据类型、API
   重点：ggml_tensor 结构体，常用算子签名
   时间：1-2小时

2. ggml/include/ggml-backend.h
   目标：理解后端抽象层
   重点：ggml_backend_t, ggml_backend_graph_compute
   时间：30分钟

3. ggml/src/ggml.c（选读）
   目标：了解 CPU 端算子的实现
   重点：搜索 "case GGML_OP_MUL_MAT:" 看矩阵乘法实现
   时间：按需，不需要全读

4. ggml/src/ggml-backend.cpp（选读）
   目标：理解多后端调度
   时间：按需
```

---

## 下一步

→ [03_gguf_format.md](03_gguf_format.md)：理解模型文件格式
