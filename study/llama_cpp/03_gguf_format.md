# 03. GGUF 文件格式

> 目标：理解模型权重如何存储在磁盘上，以及 llama.cpp 如何加载它

对应代码：`ggml/src/gguf.cpp`，`src/llama-model-loader.cpp`，`convert_hf_to_gguf.py`

---

## 📖 目录

1. [GGUF 是什么](#gguf-是什么)
2. [文件结构](#文件结构)
3. [元数据（Metadata）](#元数据metadata)
4. [张量数据](#张量数据)
5. [量化格式的存储](#量化格式的存储)
6. [模型加载流程](#模型加载流程)
7. [从 HuggingFace 转换](#从-huggingface-转换)
8. [代码阅读路径](#代码阅读路径)

---

## GGUF 是什么

GGUF（GGML Universal File）是 llama.cpp 使用的模型文件格式，2023年8月推出，取代了旧的 GGML/GGMF/GGJT 格式。

```
GGUF 的设计目标：

1. 自描述（Self-contained）
   文件内含所有信息（架构、超参、权重）
   不需要额外的 config.json
   
2. 可扩展（Extensible）
   Key-Value 元数据，方便增加新字段
   
3. 内存映射友好（mmap-friendly）
   权重数据对齐存储，可以直接 mmap 不需要拷贝
   
4. 支持量化（Quantization-aware）
   不同层可以用不同量化类型
```

---

## 文件结构

```
GGUF 文件布局：

┌─────────────────────────────────┐
│ Magic Number: "GGUF" (4 bytes)  │
├─────────────────────────────────┤
│ Version: 3 (uint32)             │
├─────────────────────────────────┤
│ n_tensors: 291 (uint64)         │  ← 该模型有多少个张量
├─────────────────────────────────┤
│ n_kv: 27 (uint64)               │  ← 有多少个元数据键值对
├─────────────────────────────────┤
│                                 │
│     Key-Value Metadata          │  ← 模型超参、架构信息等
│  (n_kv 个键值对)                 │
│                                 │
├─────────────────────────────────┤
│                                 │
│     Tensor Info                 │  ← 每个张量的名字、形状、类型
│  (n_tensors 个描述)              │
│                                 │
├─────────────────────────────────┤
│     Padding（对齐填充）          │
├─────────────────────────────────┤
│                                 │
│     Tensor Data                 │  ← 实际权重数据（量化后）
│  （按 tensor info 的顺序）        │
│                                 │
└─────────────────────────────────┘
```

---

## 元数据（Metadata）

元数据以 Key-Value 格式存储，描述模型的所有超参数。

**常见的元数据键（对应你在日志中看到的参数）：**

```
# 架构信息
general.architecture        = "llama"
general.name                = "LLaMA-7B"

# 模型超参（对应 llama-hparams.h 中的 llama_hparams 结构）
llama.context_length        = 4096      ← n_ctx_train
llama.embedding_length      = 4096      ← d_model
llama.block_count           = 32        ← n_layers
llama.attention.head_count  = 32        ← n_heads
llama.attention.head_count_kv = 32      ← n_heads_kv（若 < n_heads 则为 GQA）
llama.feed_forward_length   = 11008     ← FFN 隐藏层维度
llama.rope.freq_base        = 10000.0   ← RoPE 的频率基数

# 词表信息
tokenizer.ggml.model        = "bpe"
tokenizer.ggml.tokens       = ["<|endoftext|>", "!", ...]
tokenizer.ggml.scores       = [0.0, 0.0, ...]
tokenizer.ggml.token_type   = [3, 1, ...]  ← 特殊token/普通token/...
```

**读取代码位置：** `ggml/src/gguf.cpp` 中的 `gguf_init_from_file()`

---

## 张量数据

模型的权重以张量列表的形式存储，每个张量有名字、形状、量化类型。

**LLaMA-7B 的部分张量（共 291 个）：**

```
名称                                    形状              类型
──────────────────────────────────────────────────────────────
token_embd.weight                   [32000, 4096]     Q4_K
blk.0.attn_norm.weight                      [4096]     F32
blk.0.attn_q.weight                   [4096, 4096]     Q4_K
blk.0.attn_k.weight                   [4096, 4096]     Q4_K
blk.0.attn_v.weight                   [4096, 4096]     Q6_K   ← V 用更高精度
blk.0.attn_output.weight              [4096, 4096]     Q4_K
blk.0.ffn_norm.weight                       [4096]     F32
blk.0.ffn_gate.weight                [4096, 11008]     Q4_K
blk.0.ffn_up.weight                  [4096, 11008]     Q4_K
blk.0.ffn_down.weight               [11008, 4096]     Q6_K
blk.1.attn_norm.weight                      [4096]     F32
... （32层，同样结构）
output_norm.weight                          [4096]     F32
output.weight                        [32000, 4096]     Q6_K   ← lm_head
──────────────────────────────────────────────────────────────
```

**命名规律（对应你学的架构）：**

```
blk.{layer_id}.{component}.weight

component 含义：
  attn_norm   → 注意力前的 RMSNorm
  attn_q      → Q 权重矩阵
  attn_k      → K 权重矩阵
  attn_v      → V 权重矩阵
  attn_output → 输出投影（O 矩阵）
  ffn_norm    → FFN 前的 RMSNorm
  ffn_gate    → FFN 的 Gate 矩阵（SwiGLU）
  ffn_up      → FFN 的 Up 矩阵
  ffn_down    → FFN 的 Down 矩阵
```

---

## 量化格式的存储

以 Q4_K 为例，了解量化数据在文件中的实际存储：

```
Q4_K（一种 k-quant 格式）的存储结构：
  - 每 256 个 float32 值被量化成一个 block
  - 每个 block 包含：
    - 2字节的缩放因子（super-scale）
    - 2字节的最小值（super-min）
    - 每16个值有一个缩放因子（8字节 × 8 = 64字节）
    - 每个值用 4bit 存储（256 × 0.5 = 128字节）
    - 合计约 144 字节 / 256 值 ≈ 4.5 bits/值

对比 F32：
  256 × 4 bytes = 1024 bytes

压缩比：1024 / 144 ≈ 7.1×  内存节省约86%
```

量化/反量化实现：`ggml/src/ggml-quants.c`

---

## 模型加载流程

**代码路径：** `src/llama-model-loader.cpp` → `src/llama-model.cpp`

```
llama_model_load_from_file(path, params)
    │
    ▼
1. gguf_init_from_file(path)
   读取文件头 + 元数据 + 张量描述
   （此时还没有读取权重数据）
    │
    ▼
2. 解析元数据 → 填充 llama_hparams
   读取 n_layers, n_heads, d_model 等
    │
    ▼
3. 决定层分配（哪些层在 GPU，哪些在 CPU）
   根据 -ngl 参数
    │
    ▼
4. 分配权重内存
   对 GPU 层：ggml_backend_alloc_ctx_tensors(metal_ctx)
   对 CPU 层：ggml_backend_alloc_ctx_tensors(cpu_ctx)
    │
    ▼
5. 实际读入权重数据
   mmap 方式（零拷贝）或 read() 方式
   量化数据直接加载，不反量化（计算时才反量化）
    │
    ▼
6. 上传到 GPU（如果需要）
   ggml_backend_tensor_set()
    │
    ▼
模型加载完成，可以开始推理
```

**关键优化：mmap**

```c
// llama-mmap.cpp 中的实现
// mmap 把文件映射到虚拟地址空间，不实际读取
// 只有访问到某页时，OS 才从磁盘读入（按需加载）

void * data = mmap(NULL, file_size, PROT_READ, MAP_SHARED, fd, 0);

// 好处：
//   1. 第一次加载慢（需要从磁盘读）
//   2. 第二次加载极快（OS 已缓存在内存中）
//   3. 多个进程共享同一份内存副本
```

---

## 从 HuggingFace 转换

```bash
# HuggingFace 模型格式：
# model/
#   config.json           ← 模型超参
#   tokenizer.json        ← 词表
#   pytorch_model.bin     ← 权重（PyTorch 格式）

# 转换为 GGUF：
python convert_hf_to_gguf.py \
    /path/to/hf_model/ \
    --outfile model.gguf \
    --outtype f16      # 先转 F16，不量化

# 然后用工具量化：
./build/bin/llama-quantize model.gguf model_q4.gguf Q4_K_M
```

**`convert_hf_to_gguf.py` 做了什么：**
1. 读取 `config.json` → 写入 GGUF 元数据
2. 读取 `tokenizer.json` → 写入 GGUF 词表
3. 遍历 PyTorch 权重 → 重命名（HF 命名规范 → GGUF 命名规范）→ 写入张量

---

## 代码阅读路径

```
1. gguf-py/gguf/gguf_writer.py（推荐先读 Python 版本，更易懂）
   理解 GGUF 文件是如何被写入的

2. ggml/src/gguf.cpp
   C++ 实现（读写 GGUF）
   重点：gguf_init_from_file()（加载），gguf_write_to_file()（写入）

3. src/llama-model-loader.cpp
   llama 核心层如何使用 GGUF
   重点：llama_model_loader 类

4. convert_hf_to_gguf.py（选读）
   了解 HF 模型如何转换
   重点：各 Model 子类的 set_gguf_parameters() 和 write_tensors()
```

---

## 下一步

→ [04_llama_core_api.md](04_llama_core_api.md)：理解 llama 核心层的 API 与实现
