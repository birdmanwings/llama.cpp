# 06. 进阶专题

> 目标：按兴趣深入某个方向，每个专题相对独立

完成前5个文档后，可以按任意顺序选择以下专题。

---

## 📖 目录

1. [专题A：量化原理与实现](#专题a量化原理与实现)
2. [专题B：Metal / CUDA GPU 加速](#专题bmetal--cuda-gpu-加速)
3. [专题C：投机采样（Speculative Decoding）](#专题c投机采样speculative-decoding)
4. [专题D：HTTP Server（兼容 OpenAI API）](#专题dhttp-server兼容-openai-api)
5. [专题E：LoRA 适配器](#专题elora-适配器)
6. [专题F：多模态（图文模型）](#专题f多模态图文模型)
7. [专题G：GGML 自定义算子](#专题gggml-自定义算子)

---

## 专题A：量化原理与实现

**对应代码：** `ggml/src/ggml-quants.c`，`tools/quantize/`，`src/llama-quant.cpp`

### 为什么要量化？

```
7B 模型全精度大小：
  FP32: 7B × 4 bytes = 28 GB  → 需要高端服务器 GPU
  FP16: 7B × 2 bytes = 14 GB  → 需要 A100 等
  Q4  : 7B × 0.5 bytes = 3.5 GB → 可以跑在 MacBook Pro 上！

量化的代价：
  轻微的精度损失（Q4_K_M 对大多数任务几乎无感知）
  计算时需要反量化（微小的额外开销）
```

### Q4_K_M 的原理（最常用）

```
待学习内容：
□ 块（block）量化 vs 逐行量化
□ Super-quantization（分组缩放因子）
□ K-quant 与普通 quant 的区别
□ 哪些层用高精度（Norm, Attention）哪些用低精度

阅读路径：
1. tools/quantize/quantize.cpp    ← 入口，了解量化类型选择
2. src/llama-quant.cpp            ← 量化的控制逻辑
3. ggml/src/ggml-quants.c         ← 各类型的量化/反量化实现
   搜索：quantize_row_q4_k
         dequantize_row_q4_k
```

### 动手实验

```bash
# 下载 F16 模型，自己量化
./build/bin/llama-quantize model_f16.gguf model_q4.gguf Q4_K_M

# 用 imatrix 提高量化质量
./build/bin/llama-imatrix -m model_f16.gguf -f calibration_data.txt -o imatrix.dat
./build/bin/llama-quantize --imatrix imatrix.dat model_f16.gguf model_q4_imatrix.gguf Q4_K_M

# 对比困惑度（perplexity）：量化损失有多大
./build/bin/llama-perplexity -m model_q4.gguf -f wikitext-2-raw/wiki.test.raw
```

---

## 专题B：Metal / CUDA GPU 加速

**对应代码：** `ggml/src/ggml-metal/`，`ggml/src/ggml-cuda/`

### Metal（Apple GPU）

```
待学习内容：
□ Metal Shader Language (MSL) 基础
□ GGML 如何把算子分发到 Metal
□ Metal Performance Shaders (MPS) 集成
□ 矩阵乘法的 GPU 优化（分块、向量化）

阅读路径：
1. ggml/src/ggml-metal/ggml-metal.m        ← ObjC 绑定，算子注册
2. ggml/src/ggml-metal/ggml-metal-kernels.metal  ← GPU Shader 代码
   重点：kernel_mul_mat_f16_f32()          ← 矩阵乘法 kernel
         kernel_soft_max()                ← Softmax kernel
         kernel_rope()                    ← RoPE kernel
```

### CUDA（NVIDIA GPU）

```
待学习内容：
□ CUDA 核函数（kernel）基础
□ Flash Attention 的 CUDA 实现
□ 混合精度计算（FP16 Tensor Core）

阅读路径：
1. ggml/src/ggml-cuda/ggml-cuda.cu         ← CUDA 入口
2. ggml/src/ggml-cuda/mmq.cu               ← 量化矩阵乘法
3. ggml/src/ggml-cuda/fattn.cu             ← Flash Attention CUDA 实现
```

---

## 专题C：投机采样（Speculative Decoding）

**对应代码：** `common/speculative.cpp`，`examples/speculative/`，`tools/server/`

**对应文档：** `docs/speculative.md`

### 原理

```
问题：Decode 阶段每次只生成 1 个 token，GPU 利用率很低

投机采样的思路：
  用小模型（draft model）快速生成多个候选 token
  用大模型（target model）一次验证多个 token
  
  如果验证通过：接受多个 token（相当于 1 次计算生成多个 token）
  如果验证失败：回滚，从失败位置重新生成

期望加速比：2-4x（取决于 draft model 的准确率）
```

```
待学习内容：
□ Draft-Target 模型对如何选择
□ Token 接受/拒绝的概率公式（保证分布一致）
□ 实现中的 KV Cache 管理（两个模型各有一套）

阅读路径：
1. docs/speculative.md              ← 概念介绍
2. common/speculative.cpp           ← 核心实现
3. examples/speculative/speculative.cpp  ← 使用示例
```

---

## 专题D：HTTP Server（兼容 OpenAI API）

**对应代码：** `tools/server/`

**对应文档：** `tools/server/README-dev.md`

### 功能概览

```
llama-server 实现了兼容 OpenAI 的 REST API：

POST /v1/chat/completions    ← ChatGPT 接口
POST /v1/completions         ← 补全接口
POST /v1/embeddings          ← Embedding 接口
GET  /v1/models              ← 模型列表
```

```
待学习内容：
□ HTTP 服务框架（llama.cpp 使用 cpp-httplib）
□ 请求并发处理（多个对话如何共享一个模型）
□ 流式响应（Server-Sent Events）
□ 对话模板（Chat Template）处理
□ Slot 管理（每个对话对应一个 KV Cache slot）

阅读路径：
1. tools/server/README-dev.md          ← 开发者文档（必读）
2. tools/server/server.cpp             ← HTTP 服务入口
   重点：process_single_task()         ← 单个请求处理
         server_context               ← 服务状态管理
3. common/chat.cpp                     ← 对话模板（Jinja2风格）
```

---

## 专题E：LoRA 适配器

**对应代码：** `src/llama-adapter.cpp`，`tools/export-lora/`，`convert_lora_to_gguf.py`

### LoRA 原理

```
全量微调：修改所有参数（成本极高）

LoRA（Low-Rank Adaptation）：
  对于权重矩阵 W（大矩阵），不直接修改 W
  而是添加两个小矩阵：W + A × B
  
  其中 A: [d, r], B: [r, d]，r << d（r 通常是 4, 8, 16）
  
  参数量对比（d=4096, r=16）：
    原始 W:   4096 × 4096 = 16.7M 参数
    LoRA A+B: 4096×16 + 16×4096 = 131K 参数（减少128x）

llama.cpp 的实现：
  加载基础模型 + 合并 LoRA 权重
  或在推理时动态叠加
```

```
待学习内容：
□ LoRA 权重格式（GGUF 中如何存储）
□ 多个 LoRA 的叠加（LoRA switching）
□ llama.cpp 的 adapter 接口

阅读路径：
1. convert_lora_to_gguf.py             ← 转换 HF LoRA 到 GGUF
2. src/llama-adapter.cpp               ← LoRA 加载与应用
3. tools/export-lora/export-lora.cpp   ← 静态合并 LoRA
```

---

## 专题F：多模态（图文模型）

**对应代码：** `tools/mtmd/`（Multi-Modal），`examples/llava/`

### 图文模型架构

```
多模态模型（如 LLaVA, Qwen-VL）的结构：

图片输入
  → 视觉编码器（Vision Encoder, 如 CLIP）
  → 图像 token（Image Embeddings）
  ↘
    Transformer（Decoder-Only LLM）
  ↗
文字输入
  → 文字 Embedding

图像 token 和文字 token 一起输入 LLM
```

```
待学习内容：
□ 视觉编码器与 LLM 的接口（Projector 层）
□ 图像如何切块（Image Patch）
□ llama.cpp 的多模态 API

阅读路径：
1. tools/mtmd/mtmd.h                   ← 多模态 API
2. tools/mtmd/mtmd.cpp                 ← 实现
3. docs/multimodal.md                  ← 概念说明
```

---

## 专题G：GGML 自定义算子

**对应代码：** `ggml/include/ggml.h`，`ggml/src/ggml.c`

### 什么时候需要自定义算子？

```
场景：
  - 实现新的激活函数（如某些研究用到的非标准函数）
  - 实现特殊的 Attention 变体
  - 接入新硬件后端
  - 性能优化（把多个算子融合成一个）
```

### 添加自定义算子的步骤

```
1. 在 ggml.h 中添加：
   enum ggml_op { ..., GGML_OP_MY_OP, ... }
   struct ggml_tensor * ggml_my_op(struct ggml_context *, ...);

2. 在 ggml.c 中实现：
   - 形状推断：ggml_compute_forward() 中添加 case
   - CPU 实现：ggml_compute_forward_my_op()

3. 在 Metal Shader 中实现（可选）：
   ggml-metal-kernels.metal 中添加 kernel

4. 在 CUDA 中实现（可选）：
   ggml/src/ggml-cuda/ 中添加对应文件

阅读路径：
1. ggml/include/ggml.h               ← 了解现有算子的签名模式
2. ggml/src/ggml.c 搜索 GGML_OP_ADD ← 参考最简单的算子实现
```

---

## 学习路径总结

```
根据你的目标选择专题：

目标：在边缘设备部署         → 专题A（量化）+ 专题B（GPU）
目标：做 API 服务            → 专题D（Server）
目标：微调自己的模型         → 专题E（LoRA）
目标：做多模态应用           → 专题F（多模态）
目标：参与 llama.cpp 贡献    → 专题G（自定义算子）
目标：更快的生成速度         → 专题C（投机采样）
```
