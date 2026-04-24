# 04. llama 核心层 API

> 目标：理解 llama.cpp 的公共接口，以及关键内部模块（模型、上下文、KV Cache、采样）

对应代码：`include/llama.h`，`src/llama-model.cpp`，`src/llama-context.cpp`，`src/llama-kv-cache.cpp`

---

## 📖 目录

1. [公共 API 概览（llama.h）](#公共-api-概览llamah)
2. [关键流程：推理的三步骤](#关键流程推理的三步骤)
3. [llama_model：模型与计算图](#llama_model模型与计算图)
4. [llama_context：推理上下文](#llama_context推理上下文)
5. [llama_kv_cache：KV Cache 管理](#llama_kv_cachekv-cache-管理)
6. [llama_vocab：Tokenizer](#llama_vocabtokenizer)
7. [llama_sampler：采样策略](#llama_sampler采样策略)
8. [代码阅读路径](#代码阅读路径)

---

## 公共 API 概览（llama.h）

**第一个要读的文件：** `include/llama.h`

llama.h 是整个 llama 核心层对外暴露的唯一接口。所有 examples 和 tools 只能通过这里的函数调用内部实现。

```c
// ===== 核心数据类型（不透明指针）=====
struct llama_model;    // 模型（权重 + 架构）
struct llama_context;  // 推理上下文（KV Cache + 运行状态）
struct llama_vocab;    // 分词器
struct llama_sampler;  // 采样器
typedef int32_t llama_token;  // token ID

// ===== 生命周期 =====
struct llama_model   * llama_model_load_from_file(const char * path, params);
void                   llama_model_free(struct llama_model * model);

struct llama_context * llama_init_from_model(struct llama_model * model, params);
void                   llama_free(struct llama_context * ctx);

// ===== 核心推理 =====
// batch = 一批 token（prompt 或生成的 token）
int32_t llama_decode(struct llama_context * ctx, struct llama_batch batch);

// ===== 获取结果 =====
// 得到最后一个位置的 logits（词表大小的分布）
float * llama_get_logits(struct llama_context * ctx);
float * llama_get_logits_ith(struct llama_context * ctx, int32_t i);

// ===== 词表操作 =====
const struct llama_vocab * llama_model_get_vocab(const struct llama_model *);
llama_token llama_vocab_eot(const struct llama_vocab * vocab);  // EOS token

// ===== Tokenize / Detokenize =====
int32_t llama_tokenize(vocab, text, text_len, tokens, n_tokens_max, add_special, parse_special);
int32_t llama_token_to_piece(vocab, token, buf, length, lstrip, special);

// ===== KV Cache 操作 =====
void llama_kv_self_clear(struct llama_context * ctx);       // 清空 KV Cache
void llama_kv_self_seq_rm(ctx, seq_id, p0, p1);            // 删除某段
```

---

## 关键流程：推理的三步骤

```
任何使用 llama.cpp 的程序，都是这三步的循环：

┌─────────────────────────────────────────────────┐
│ 步骤1：准备 batch                                 │
│                                                 │
│ llama_batch batch = llama_batch_init(512, 0, 1) │
│ batch.token[0] = token_id_1  // 第一个 token     │
│ batch.pos[0]   = 0           // 位置 0            │
│ batch.seq_id[0][0] = 0       // 序列 ID 0         │
│ batch.logits[0] = false      // 不需要这个位置的输出│
│ ...                                             │
│ batch.logits[n-1] = true     // 只需最后一个的输出 │
└────────────────────┬────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────┐
│ 步骤2：执行 llama_decode()                        │
│                                                 │
│ llama_decode(ctx, batch)                        │
│   → 内部：构建计算图 → 执行 → 存入 KV Cache       │
│   → 输出：logits（词表维度的分数）                 │
└────────────────────┬────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────┐
│ 步骤3：采样                                       │
│                                                 │
│ float * logits = llama_get_logits_ith(ctx, -1)  │
│ llama_sampler_apply(sampler, &token)            │
│ → 得到下一个 token_id                            │
│ → 如果是 EOS，停止；否则回到步骤 1                │
└─────────────────────────────────────────────────┘
```

---

## llama_model：模型与计算图

**核心文件：** `src/llama-model.cpp`（最重要的文件！）

### 模型的加载

```c
// llama_model 包含：
struct llama_model {
    llama_hparams hparams;   // 超参：n_layers, n_heads, d_model...
    llama_arch    arch;      // 架构类型：LLAMA / MISTRAL / QWEN2...
    
    // 所有权重张量
    struct ggml_tensor * tok_embd;  // token embedding 矩阵
    
    // 每一层的权重
    std::vector<llama_layer> layers;
    // llama_layer 包含：
    //   attn_norm, attn_q, attn_k, attn_v, attn_out
    //   ffn_norm, ffn_gate, ffn_up, ffn_down
    
    struct ggml_tensor * output_norm;  // 最后的 RMSNorm
    struct ggml_tensor * output;       // lm_head（输出投影）
};
```

### 计算图的构建（最重要！）

在 `llama-model.cpp` 中搜索 `build_llama`，这是 LLaMA 前向传播的核心实现：

```c
// 简化版的 build_llama 逻辑：
struct ggml_cgraph * build_llama() {
    // 1. Token Embedding
    struct ggml_tensor * cur = ggml_get_rows(ctx, model.tok_embd, tokens);
    
    for (int il = 0; il < n_layers; il++) {
        // 2. Attention RMSNorm
        struct ggml_tensor * inpSA = cur;
        cur = ggml_rms_norm(ctx, cur, eps);
        cur = ggml_mul(ctx, cur, model.layers[il].attn_norm);
        
        // 3. Self-Attention（含 RoPE、KV Cache）
        struct ggml_tensor * Qcur = ggml_mul_mat(ctx, model.layers[il].wq, cur);
        struct ggml_tensor * Kcur = ggml_mul_mat(ctx, model.layers[il].wk, cur);
        struct ggml_tensor * Vcur = ggml_mul_mat(ctx, model.layers[il].wv, cur);
        
        // RoPE 位置编码
        Qcur = ggml_rope_ext(ctx, Qcur, inp_pos, ...);
        Kcur = ggml_rope_ext(ctx, Kcur, inp_pos, ...);
        
        // 写入 KV Cache
        ggml_build_forward_expand(graph, ggml_cpy(ctx, Kcur, kv_cache_k));
        ggml_build_forward_expand(graph, ggml_cpy(ctx, Vcur, kv_cache_v));
        
        // Flash Attention
        cur = ggml_flash_attn_ext(ctx, Qcur, K_from_cache, V_from_cache, ...);
        
        // 输出投影
        cur = ggml_mul_mat(ctx, model.layers[il].wo, cur);
        
        // 4. 残差连接
        cur = ggml_add(ctx, cur, inpSA);
        
        // 5. FFN（SwiGLU）
        struct ggml_tensor * inpFF = cur;
        cur = ggml_rms_norm(ctx, cur, eps);
        cur = ggml_mul(ctx, cur, model.layers[il].ffn_norm);
        
        struct ggml_tensor * gate = ggml_mul_mat(ctx, model.layers[il].ffn_gate, cur);
        struct ggml_tensor * up   = ggml_mul_mat(ctx, model.layers[il].ffn_up,   cur);
        gate = ggml_silu(ctx, gate);
        cur  = ggml_mul(ctx, gate, up);
        cur  = ggml_mul_mat(ctx, model.layers[il].ffn_down, cur);
        
        // 残差连接
        cur = ggml_add(ctx, cur, inpFF);
    }
    
    // Output RMSNorm + lm_head
    cur = ggml_rms_norm(ctx, cur, eps);
    cur = ggml_mul(ctx, cur, model.output_norm);
    cur = ggml_mul_mat(ctx, model.output, cur);  // [d_model] → [vocab_size]
    
    return graph;
}
```

**这就是你在 inference_steps/ 里学的所有内容变成代码的地方！**

---

## llama_context：推理上下文

**核心文件：** `src/llama-context.cpp`

```c
// llama_context 包含：
struct llama_context {
    const llama_model & model;   // 引用模型（权重不在这里）
    
    llama_cparams cparams;       // 运行时参数（n_ctx, n_batch...）
    
    llama_memory_t memory;       // KV Cache（见下一节）
    
    // 计算用的临时内存
    struct ggml_context * ctx_compute;
    
    // 后端（CPU / Metal / CUDA）
    std::vector<ggml_backend_t> backends;
    ggml_backend_sched_t sched;  // 多后端调度器
    
    // 输出
    std::vector<float> logits;
};
```

**关键理解：model 和 context 是分离的**

```
llama_model                    llama_context
  权重（只读）                    运行状态（可变）
  tok_embd                      KV Cache
  layers[i].wq/wk/wv...         当前 logits
  output                        计算图（每次推理重建）
  
  多个 context 可以共享同一个 model！
  → 一个模型，多个并发对话（不同的 KV Cache）
```

---

## llama_kv_cache：KV Cache 管理

**核心文件：** `src/llama-kv-cache.cpp`（对应你的 `study/inference_steps/10_kv_cache.md`）

```c
// KV Cache 的内部结构（简化）：
struct llama_kv_cache {
    // 存储所有层所有头的 K, V
    // 维度：[n_layers, n_heads_kv, n_ctx, d_head]
    struct ggml_tensor * k_l[n_layers]; // [n_ctx, d_head × n_heads_kv]
    struct ggml_tensor * v_l[n_layers]; 
    
    // 每个 slot 的元数据（哪些位置有效）
    std::vector<llama_kv_cell> cells;
    // struct llama_kv_cell {
    //     llama_pos pos;    // 该 slot 存的是序列中第几个位置
    //     int32_t   seq_id; // 属于哪条序列
    //     bool      used;
    // }
    
    int32_t head;   // 下一个可用的 slot 位置
    int32_t used;   // 已占用的 slot 数
    int32_t size;   // 总 slot 数（= n_ctx）
};
```

**KV Cache 的关键操作：**

```c
// 找到可用 slot，返回起始位置
bool llama_kv_cache_find_slot(kv_cache, batch);

// 删除某条序列的某段（用于 context shifting）
void llama_kv_cache_seq_rm(kv_cache, seq_id, p0, p1);

// 复制某段 KV（用于 beam search、并行采样）
void llama_kv_cache_seq_cp(kv_cache, seq_id_src, seq_id_dst, p0, p1);
```

**连接到计算图：**

```
在 build_llama() 中，KV Cache 以 ggml_tensor 的视图形式注入计算图：

// 写入 K
struct ggml_tensor * k_cache_view = ggml_view_1d(ctx, kv.k_l[layer], ...);
ggml_build_forward_expand(graph, ggml_cpy(ctx, Kcur, k_cache_view));

// 读取历史 K（用于 attention）
struct ggml_tensor * K = ggml_view_3d(ctx, kv.k_l[layer], 
                                       d_head, n_heads_kv, n_past + n_tokens, ...);
```

---

## llama_vocab：Tokenizer

**核心文件：** `src/llama-vocab.cpp`

支持三种 Tokenizer 类型：
- **BPE（Byte Pair Encoding）**：GPT-2, LLaMA, Qwen 使用
- **SentencePiece**：早期 LLaMA, Baichuan 使用
- **WordPiece**：部分旧模型使用

```c
// Tokenize：文本 → token IDs
std::vector<llama_token> llama_tokenize(
    const llama_vocab & vocab,
    const std::string & text,
    bool add_special,   // 是否添加 BOS
    bool parse_special  // 是否解析特殊 token
);

// Detokenize：token ID → 文本片段
std::string llama_token_to_piece(
    const llama_vocab & vocab,
    llama_token token,
    bool special
);

// 特殊 token
llama_token llama_vocab_bos(vocab);  // Beginning of Sequence
llama_token llama_vocab_eos(vocab);  // End of Sequence
llama_token llama_vocab_eot(vocab);  // End of Turn（chat 模式）
```

---

## llama_sampler：采样策略

**核心文件：** `src/llama-sampler.cpp`（对应 `study/inference_steps/09_sampling.md`）

采样器是链式的（Chain of Responsibility 模式）：

```c
// 创建采样链
struct llama_sampler * sampler = llama_sampler_chain_init(params);

// 按顺序添加采样步骤：
llama_sampler_chain_add(sampler, llama_sampler_init_repetition_penalty(...));
llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40));
llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.9, 1));
llama_sampler_chain_add(sampler, llama_sampler_init_temp(0.8));
llama_sampler_chain_add(sampler, llama_sampler_init_dist(seed));  // 最终采样

// 应用采样链，得到下一个 token
llama_token token = llama_sampler_sample(sampler, ctx, -1);

// 告知采样器已接受该 token（更新重复惩罚等状态）
llama_sampler_accept(sampler, token);
```

**采样链的执行流程：**

```
logits [vocab_size] 浮点数
    │
    ▼ repetition_penalty：惩罚最近出现过的词
    │
    ▼ top_k：保留概率最高的 K 个候选
    │
    ▼ top_p：保留累积概率达到 P 的候选
    │
    ▼ temperature：调整分布尖锐度
    │
    ▼ dist（随机采样）：按概率抽取一个 token
    │
    ▼
next_token
```

---

## 代码阅读路径

```
推荐顺序：

1. include/llama.h                         （必读，1-2小时）
   目标：了解所有公共 API，建立整体认知
   
2. src/llama-arch.cpp + src/llama-hparams.cpp  （30分钟）
   目标：了解支持哪些架构，每种架构的参数格式
   重点：LLAMA_ARCH_LLAMA, LLAMA_ARCH_QWEN2 等枚举值

3. src/llama-vocab.cpp                     （1小时）
   目标：理解 BPE 分词的实现
   重点：llama_tokenize_internal()

4. src/llama-model.cpp                     （重点，3-5小时）
   目标：理解模型加载 + 计算图构建
   重点：
     - llama_model_load_tensors()  ← 权重加载
     - build_llama()               ← LLaMA 计算图
     - build_qwen2() 等            ← 其他架构（结构类似）

5. src/llama-kv-cache.cpp                  （1-2小时）
   目标：理解 KV Cache 的内存管理
   重点：llama_kv_cache_find_slot()

6. src/llama-context.cpp                   （1-2小时）
   目标：理解推理上下文和调度
   重点：llama_decode_internal()

7. src/llama-sampler.cpp                   （1小时）
   目标：理解各种采样策略的实现
```

---

## 下一步

→ [05_inference_walkthrough.md](05_inference_walkthrough.md)：追踪一次完整推理的代码执行流程
