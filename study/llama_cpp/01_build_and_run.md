# 01. 编译与运行

> 目标：在本地编译 llama.cpp，下载模型，跑通第一次推理

---

## 📖 目录

- [01. 编译与运行](#01-编译与运行)
  - [📖 目录](#-目录)
  - [编译](#编译)
  - [下载模型](#下载模型)
  - [基本使用](#基本使用)
  - [观察输出信息](#观察输出信息)
  - [常用参数](#常用参数)
  - [下一步](#下一步)

---

## 编译

```bash
# macOS（默认启用 Metal GPU 加速）
cmake -B build -DGGML_METAL=ON
cmake --build build --config Release -j $(nproc)

# macOS（仅 CPU）
cmake -B build
cmake --build build --config Release -j $(nproc)

# 产物位置
ls build/bin/
# llama-cli      ← 交互/推理工具
# llama-server   ← HTTP API 服务
# llama-bench    ← 性能测试
# llama-quantize ← 量化工具
```

> 参考：[../../docs/build.md](../../docs/build.md)

---

## 下载模型

llama.cpp 使用 GGUF 格式的模型。

```bash
# 方式1：从 HuggingFace 下载已量化的 GGUF 模型
# 推荐入门：Qwen2.5-1.5B 或 LLaMA-3.2-1B（小模型，适合学习）
#
# 在 https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF 下载
# 选择 Q4_K_M 版本（质量与速度的平衡点）

# 方式2：用 huggingface-cli
pip install huggingface_hub
huggingface-cli download bartowski/Qwen2.5-1.5B-Instruct-GGUF \
    --include "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf" \
    --local-dir ./models/
```

---

## 基本使用

```bash
# 单次推理
./build/bin/llama-cli \
    -m ./models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
    -p "今天天气怎么样？" \
    -n 100          # 最多生成100个token

# 交互模式（像 ChatGPT 一样对话）
./build/bin/llama-cli \
    -m ./models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
    -i              # 交互模式
    --chat-template qwen2

# HTTP API 服务（兼容 OpenAI 协议）
./build/bin/llama-server \
    -m ./models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
    --port 8080
# 然后用 curl 或 Python OpenAI client 调用
```

---

## 观察输出信息

启动时的日志包含大量有用信息，是理解内部状态的窗口：

```
# 示例输出（注意观察这些字段）

llm_load_print_meta: format           = GGUF V3 (latest)
llm_load_print_meta: arch             = qwen2
llm_load_print_meta: n_layer          = 28        ← Transformer 层数
llm_load_print_meta: n_head           = 16        ← 注意力头数
llm_load_print_meta: n_head_kv        = 8         ← KV 头数（GQA）
llm_load_print_meta: n_embd           = 1536      ← d_model
llm_load_print_meta: n_ff             = 8960      ← FFN 隐藏层维度
llm_load_print_meta: n_ctx_train      = 32768     ← 训练时的上下文长度
llm_load_print_meta: n_vocab          = 151936    ← 词表大小

llm_load_tensors: offloading 28 repeating layers to GPU  ← GPU 分层加载
llm_load_tensors: Metal buffer size =   938.64 MiB      ← GPU 内存占用

# 推理时
llama_print_timings: load time  =    234.56 ms    ← 模型加载时间
llama_print_timings: prompt eval=    123.45 ms / 10 tokens  ← prompt 处理
llama_print_timings: eval time  =    456.78 ms / 50 runs    ← 生成速度
llama_print_timings: total time =    680.34 ms

# 计算 token/s
50 tokens / (456.78ms/1000) ≈ 109 tokens/sec
```

**重点观察：**
- `n_layer`, `n_head`, `n_embd` — 对应你在 inference_steps 中学的架构参数
- `Metal buffer size` — 模型量化后的实际内存
- `prompt eval` vs `eval time` — prefill 阶段 vs decode 阶段的速度差异

---

## 常用参数

```bash
# 基本参数
-m <model>      模型文件路径
-p <prompt>     输入文本
-n <n_predict>  最多生成多少个 token
-c <n_ctx>      上下文窗口大小（token 数）

# 采样参数（对应 09_sampling.md）
--temp 0.8      温度（越高越随机，0=贪心）
--top-p 0.9     Top-P 采样
--top-k 40      Top-K 采样
--repeat-penalty 1.1  重复惩罚

# 性能参数
-t <n_threads>  CPU 线程数
-ngl <n_layers> 卸载到 GPU 的层数（Metal/CUDA）
-b <batch>      批处理大小

# 调试参数
-v              详细日志
--log-disable   关闭日志（只输出生成的文本）
```

---

## 下一步

到这里你已经：
- ✓ 编译成功
- ✓ 跑通了推理
- ✓ 能看懂日志里的架构参数

→ [02_ggml_tensor_engine.md](02_ggml_tensor_engine.md)：深入理解底层张量引擎
