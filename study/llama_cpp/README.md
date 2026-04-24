# llama.cpp 学习指南

> 前置条件：已理解 Transformer 基本原理（见 `study/inference_steps/`）

## 整体架构

```
┌──────────────────────────────────────────────┐
│         examples/ + tools/                   │  第3层：应用层
│   simple.cpp, server/, quantize/ ...         │
├──────────────────────────────────────────────┤
│         src/ + include/                      │  第2层：llama 核心
│   llama.h (公共API), llama-model.cpp ...     │
├──────────────────────────────────────────────┤
│         ggml/                                │  第1层：张量引擎
│   ggml.c（算子）, ggml-backend（硬件抽象）   │
└──────────────────────────────────────────────┘
```

## 学习文档

| 文件 | 内容 | 对应代码 |
|------|------|---------|
| [00_overview.md](00_overview.md) | 整体架构与关键概念 | 整体 |
| [01_build_and_run.md](01_build_and_run.md) | 编译与运行 | CMakeLists.txt |
| [02_ggml_tensor_engine.md](02_ggml_tensor_engine.md) | GGML 张量引擎 | ggml/ |
| [03_gguf_format.md](03_gguf_format.md) | GGUF 文件格式 | ggml/src/gguf.cpp |
| [04_llama_core_api.md](04_llama_core_api.md) | llama 核心层 API | src/ + include/ |
| [05_inference_walkthrough.md](05_inference_walkthrough.md) | 推理全流程追踪 | examples/simple/ |
| [06_advanced_topics.md](06_advanced_topics.md) | 进阶专题 | 各专题目录 |

## 学习顺序

```
00 整体认知 → 01 跑起来 → 02 GGML → 03 GGUF → 04 核心API → 05 流程追踪 → 06 进阶
```
