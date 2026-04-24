# 05. 推理全流程追踪

> 目标：从 `examples/simple/simple.cpp` 出发，追踪一次完整推理的每一步代码执行

对应代码：`examples/simple/simple.cpp`，以及 src/ 中的各个模块

---

## 📖 目录

1. [从 simple.cpp 开始](#从-simplecpp-开始)
2. [阶段1：初始化（加载模型）](#阶段1初始化加载模型)
3. [阶段2：Prefill（处理 prompt）](#阶段2prefill处理-prompt)
4. [阶段3：Decode（逐 token 生成）](#阶段3decode逐-token-生成)
5. [llama_decode 内部详解](#llama_decode-内部详解)
6. [Prefill vs Decode 的性能差异](#prefill-vs-decode-的性能差异)
7. [自己加调试日志](#自己加调试日志)

---

## 从 simple.cpp 开始

阅读 `examples/simple/simple.cpp`——这是最简洁的推理示例，只有约100行，包含完整流程。

**完整调用链概览：**

```
main()
 │
 ├── llama_backend_init()               ① 初始化 GGML 后端
 ├── llama_model_load_from_file()       ② 加载模型文件
 ├── llama_init_from_model()            ③ 创建推理上下文（含 KV Cache）
 │
 ├── llama_tokenize()                   ④ 文本 → token IDs
 │
 ├── [Prefill 阶段] llama_decode(batch_all_tokens)   ⑤ 处理完整 prompt
 │
 └── [Decode 循环]
      ├── llama_sampler_sample()        ⑥ 采样下一个 token
      ├── 检查是否 EOS → 退出
      ├── llama_token_to_piece()        ⑦ token → 文字，输出
      └── llama_decode(batch_one_token) ⑧ 处理新 token，回到 ⑥
```

---

## 阶段1：初始化（加载模型）

```c
// ① 初始化所有 ggml 后端（CPU, Metal, CUDA 等）
llama_backend_init();

// ② 加载模型
llama_model_params model_params = llama_model_default_params();
model_params.n_gpu_layers = 99;  // 尽量把所有层放 GPU

struct llama_model * model = llama_model_load_from_file("model.gguf", model_params);
// 内部发生了什么：
//   1. 打开文件，读取 GGUF header
//   2. 解析元数据 → 设置 hparams（n_layers, n_heads 等）
//   3. 解析词表 → 构建 llama_vocab
//   4. 按层分配 GPU/CPU 内存
//   5. 把量化权重读入内存（mmap 或 read）
//   6. 上传 GPU 层的权重到 Metal/CUDA

// ③ 创建推理上下文
llama_context_params ctx_params = llama_context_default_params();
ctx_params.n_ctx = 4096;    // KV Cache 容量（最多处理 4096 tokens）
ctx_params.n_batch = 512;   // 一次最多处理 512 tokens（Prefill 批大小）

struct llama_context * ctx = llama_init_from_model(model, ctx_params);
// 内部发生了什么：
//   1. 分配 KV Cache 内存
//      大小 = n_layers × n_heads_kv × n_ctx × d_head × 2（K和V）× dtype大小
//   2. 准备计算后端（Metal/CPU/...）
//   3. 分配计算图所需的临时内存
```

---

## 阶段2：Prefill（处理 prompt）

```c
// ④ 分词
const char * prompt = "今天天气怎么样？";
std::vector<llama_token> tokens_list;
tokens_list.resize(512);
int n_tokens = llama_tokenize(
    llama_model_get_vocab(model),
    prompt, strlen(prompt),
    tokens_list.data(), tokens_list.size(),
    /* add_special */ true,  // 添加 BOS
    /* parse_special */ false
);
// 结果: tokens_list = [1, 29871, 30577, 30929, ...]  (BOS + tokens)

// ⑤ 构建 batch，一次性处理所有 prompt tokens（Prefill）
struct llama_batch batch = llama_batch_init(512, 0, 1);

for (int i = 0; i < n_tokens; i++) {
    batch.token[i]      = tokens_list[i];
    batch.pos[i]        = i;          // 位置编码用的位置
    batch.seq_id[i][0]  = 0;          // 序列 ID
    batch.n_seq_id[i]   = 1;
    batch.logits[i]     = false;      // 只需要最后一个 token 的 logits
}
// 只要最后一个 token 的输出（用于采样下一个）
batch.logits[n_tokens - 1] = true;
batch.n_tokens = n_tokens;

// 执行 Prefill
llama_decode(ctx, batch);
// 内部发生了什么（见下面的"llama_decode 内部详解"）
// 关键：所有 prompt tokens 的 KV 被写入 KV Cache
// 输出：最后一个 token 位置的 logits
```

---

## 阶段3：Decode（逐 token 生成）

```c
// 创建采样器
struct llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40));
llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.9, 1));
llama_sampler_chain_add(sampler, llama_sampler_init_temp(0.8));
llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

int n_cur = n_tokens;  // 当前序列长度

while (n_cur < n_ctx_max) {
    // ⑥ 采样下一个 token
    llama_token new_token = llama_sampler_sample(sampler, ctx, -1);
    // 内部：读取 logits → 应用采样链 → 返回 token_id
    
    // 告知采样器接受了该 token
    llama_sampler_accept(sampler, new_token);
    
    // 检查是否结束
    if (llama_vocab_is_eog(llama_model_get_vocab(model), new_token)) {
        break;
    }
    
    // ⑦ 输出文字
    char buf[128];
    int n = llama_token_to_piece(llama_model_get_vocab(model), new_token, buf, sizeof(buf), 0, true);
    buf[n] = '\0';
    printf("%s", buf);  // 流式输出
    fflush(stdout);
    
    // ⑧ 准备下一步的 batch（只含新生成的 token）
    batch.n_tokens = 1;
    batch.token[0]     = new_token;
    batch.pos[0]       = n_cur;     // 新位置
    batch.seq_id[0][0] = 0;
    batch.logits[0]    = true;
    
    // 执行 Decode（只处理 1 个 token）
    llama_decode(ctx, batch);
    
    n_cur++;
}
```

---

## llama_decode 内部详解

`llama_decode()` 是整个系统最核心的函数，每次调用流程如下：

```
llama_decode(ctx, batch)
    │
    ▼
llama_decode_internal(ctx, batch)  [src/llama-context.cpp]
    │
    ├── 1. 在 KV Cache 中找可用 slot
    │      llama_kv_cache_find_slot(kv_cache, batch)
    │      → 返回 KV Cache 中空闲位置的起始 index
    │
    ├── 2. 构建计算图
    │      llm_build_ctx lctx(model, batch, ...)
    │      graph = lctx.build_llama()  [src/llama-model.cpp]
    │      
    │      build_llama() 的工作：
    │        ① ggml_get_rows(embd, tokens) → Embedding
    │        ② for each layer:
    │             RMSNorm → Q/K/V matmul → RoPE → KV写入 → Flash Attention
    │             → Output proj → Residual → FFN → Residual
    │        ③ Final RMSNorm → lm_head
    │      
    │      注意：这只是"构图"，还没计算！
    │
    ├── 3. 分配计算内存
    │      ggml_backend_sched_alloc_graph(sched, graph)
    │      → 为计算图中每个中间张量分配内存
    │
    ├── 4. 执行计算图
    │      ggml_backend_sched_graph_compute(sched, graph)
    │      → 真正在 CPU/GPU 上执行所有算子
    │      → 执行完毕后，KV Cache 已更新，logits 已写入
    │
    └── 5. 把输出 logits 复制到 CPU（如果在 GPU 上计算的话）
           ctx->logits 中存储结果
```

---

## Prefill vs Decode 的性能差异

```
你在 01_build_and_run.md 中观察到：
  prompt eval:  123ms / 10 tokens  → 12.3 ms/token
  eval time:    456ms / 50 tokens  → 9.1 ms/token

为什么 Prefill (prompt eval) 反而更慢？

Prefill 阶段：
  一次 llama_decode() 处理 N 个 token
  Q: [N, d_model]，K: [N, d_model]，V: [N, d_model]
  Attention: Q × K^T = [N, N]
  → 计算量与N²成正比
  → 但因为是批处理，GPU 利用率高

Decode 阶段：
  一次 llama_decode() 只处理 1 个 token
  Q: [1, d_model]，K: [N+t, d_model]（历史 KV Cache）
  → 计算量与 N 成正比（线性）
  → 但 batch_size=1，GPU 利用率低

  实际上 Decode 阶段是"memory bandwidth bound"（受内存带宽限制）
  而非"compute bound"（受算力限制）
  → 这就是为什么快速推理这么看重内存带宽

为什么 tokens/sec = N/时间 在 Decode 阶段更高？
  因为 KV Cache 让每步 Decode 的计算量是 O(N) 而非 O(N²)
```

---

## 自己加调试日志

在 `build_llama()` 中加调试输出，验证你对 Transformer 维度的理解：

```c
// 在 src/llama-model.cpp 的 build_llama() 中，
// 在 Embedding 之后加：

fprintf(stderr, "[Layer 0 input] shape: [%ld, %ld]\n", 
        cur->ne[0], cur->ne[1]);
// 应该输出：[4096, 10]（d_model=4096, n_tokens=10）

// 在 Q 矩阵乘法之后加：
fprintf(stderr, "[Q after matmul] shape: [%ld, %ld]\n",
        Qcur->ne[0], Qcur->ne[1]);
// 应该输出：[4096, 10]（如果 d_q = d_model）

// 在 RoPE 之后加：
// ...以此类推，追踪每一步的形状变化
```

然后重新编译：
```bash
cmake --build build --config Release -j $(nproc)
./build/bin/llama-cli -m model.gguf -p "test" -n 5 2>&1 | grep "\[Layer"
```

这样可以直接对照 inference_steps/ 中学的维度推导验证代码。

---

## 下一步

到这里你已经能完整追踪一次推理的代码路径了。

→ [06_advanced_topics.md](06_advanced_topics.md)：选择感兴趣的进阶专题深入
