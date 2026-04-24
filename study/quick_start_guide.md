# llama.cpp 快速入门指南

## 🎯 目标
通过实际运行 llama.cpp，理解大模型推理的每个环节。

## 环境准备

### 1. 编译 llama.cpp（macOS）
```bash
# 已经在 llama.cpp 目录下
cd /Users/apse/Code/study_code/llama.cpp

# 编译（使用 Metal GPU 加速）
make clean
make -j8

# 验证编译成功
./llama-cli --help
```

### 2. 下载模型
```bash
# 创建模型目录
mkdir -p models

# 方式1：下载小模型测试（推荐新手）
# TinyLlama 1.1B - 很小，适合学习
cd models
wget https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf

# 方式2：如果已有其他 GGUF 模型，直接使用
```

## 实验一：基础推理流程

### 实验 1.1：观察完整推理过程
```bash
# 简单推理，生成 20 个 token
./llama-cli \
  -m models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  -p "Quantum mechanics is" \
  -n 20 \
  --temp 0.0

# 观察要点：
# 1. 模型加载时间和参数量
# 2. 每个 token 的生成速度（tokens/s）
# 3. 生成的文本质量
```

### 实验 1.2：对比不同采样策略
```bash
# 贪婪采样（temp=0，完全确定）
./llama-cli -m models/your-model.gguf -p "The capital of France is" -n 5 --temp 0.0

# 温度采样（temp=0.8，增加随机性）
./llama-cli -m models/your-model.gguf -p "The capital of France is" -n 5 --temp 0.8

# 多次运行观察输出差异
```

### 实验 1.3：观察 token 数量对速度的影响
```bash
# 短文本（10 tokens）
time ./llama-cli -m models/your-model.gguf -p "Hello" -n 10

# 长文本（100 tokens）
time ./llama-cli -m models/your-model.gguf -p "Hello" -n 100

# 观察：首 token 时间 vs 后续 token 时间
# 这就是 KV 缓存的效果
```

## 实验二：深入分词过程

### 实验 2.1：查看分词结果
```bash
# 创建测试脚本
cat > test_tokenization.sh << 'EOF'
#!/bin/bash

MODEL="models/your-model.gguf"
TEXT="Quantum mechanics is a fundamental theory"

./llama-cli -m $MODEL --tokenize "$TEXT"
EOF

chmod +x test_tokenization.sh
./test_tokenization.sh

# 观察：
# - 哪些词被拆分了
# - token ID 是什么
# - 空格如何处理
```

### 实验 2.2：对比不同文本的分词
```python
# 使用 Python 绑定更方便观察
# 安装：pip install llama-cpp-python

from llama_cpp import Llama

model = Llama(model_path="models/your-model.gguf")

texts = [
    "Quantum mechanics",      # 英文常见词
    "量子力学",                # 中文
    "HTTPSConnection",        # 代码风格
    "supercalifragilistic"   # 生僻词
]

for text in texts:
    tokens = model.tokenize(text.encode('utf-8'))
    print(f"\n'{text}'")
    print(f"Tokens: {tokens}")
    print(f"Token count: {len(tokens)}")
```

## 实验三：理解模型结构

### 实验 3.1：查看模型元信息
```bash
# 查看模型的架构参数
./llama-cli -m models/your-model.gguf --print-metadata

# 重点观察：
# - 层数（n_layers）
# - 模型维度（n_embd）
# - 注意力头数（n_heads）
# - 词汇表大小（vocab_size）
# - 上下文长度（context_length）
```

### 实验 3.2：分析内存占用
```bash
# 查看不同量化格式的内存占用
ls -lh models/*.gguf

# 运行时监控内存
./llama-cli -m models/your-model.gguf -p "test" -n 10 --memory-f32

# 对比：
# - Q4_K_M: 约 4 bits/weight
# - Q8_0: 约 8 bits/weight  
# - F16: 16 bits/weight
```

## 实验四：追踪代码执行

### 实验 4.1：添加调试输出
```bash
# 先备份原文件
cp src/llama.cpp src/llama.cpp.bak

# 在关键位置添加 printf
# 位置1：llama_decode() - 推理入口
# 位置2：llm_build_llama() - 构建计算图
# 位置3：ggml_graph_compute() - 执行计算

# 示例修改（src/llama.cpp）：
```

```cpp
// 在 llama_decode() 函数开始处添加
static int llama_decode(...) {
    fprintf(stderr, "\n=== llama_decode called ===\n");
    fprintf(stderr, "n_tokens: %d\n", n_tokens);
    fprintf(stderr, "n_past: %d\n", n_past);
    // ... 原代码
}
```

重新编译并运行：
```bash
make -j8
./llama-cli -m models/your-model.gguf -p "test" -n 3 2>&1 | grep "==="
```

### 实验 4.2：使用 lldb 调试（macOS）
```bash
# 启动调试器
lldb ./llama-cli

# 设置断点
(lldb) breakpoint set -n llama_decode
(lldb) breakpoint set -n llm_build_llama

# 运行
(lldb) run -m models/your-model.gguf -p "test" -n 3

# 查看变量
(lldb) print n_tokens
(lldb) print n_past

# 查看调用栈
(lldb) bt

# 继续执行
(lldb) continue
```

## 实验五：性能分析

### 实验 5.1：profiling 推理性能
```bash
# 使用内置性能统计
./llama-cli \
  -m models/your-model.gguf \
  -p "Quantum mechanics" \
  -n 50 \
  --timing

# 观察输出：
# - prompt eval time: 处理提示的时间
# - eval time: 生成每个 token 的时间
# - tokens per second: 吞吐量
```

### 实验 5.2：对比 CPU vs GPU
```bash
# 仅使用 CPU
./llama-cli -m models/your-model.gguf -p "test" -n 20 --n-gpu-layers 0 --timing

# 使用 GPU（Metal）
./llama-cli -m models/your-model.gguf -p "test" -n 20 --n-gpu-layers 32 --timing

# 对比速度差异
```

### 实验 5.3：KV 缓存的影响
```cpp
// 修改代码禁用 KV 缓存（仅用于学习，不推荐实际使用）
// 在 llama.cpp 中找到 kv_cache 相关代码，观察性能差异

// 对比：
// - 有缓存：第一个 token 慢，后续快
// - 无缓存：每个 token 都很慢
```

## 实验六：可视化理解

### 实验 6.1：绘制注意力矩阵
```python
# 虽然 llama.cpp 不直接提供，但可以用 transformers 库对比理解
import torch
from transformers import AutoModel, AutoTokenizer

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
model = AutoModel.from_pretrained(model_name, output_attentions=True)
tokenizer = AutoTokenizer.from_pretrained(model_name)

text = "Quantum mechanics is"
inputs = tokenizer(text, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    attentions = outputs.attentions  # 获取注意力权重

# 可视化第一层的注意力
import matplotlib.pyplot as plt
import seaborn as sns

attn = attentions[0][0, 0].numpy()  # 第一层，第一个头
tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

plt.figure(figsize=(10, 8))
sns.heatmap(attn, xticklabels=tokens, yticklabels=tokens, cmap='viridis')
plt.title('Self-Attention Weights (Layer 0, Head 0)')
plt.savefig('attention_visualization.png')
```

### 实验 6.2：追踪 tensor 形状变化
```bash
# 创建一个脚本，在关键点打印 tensor 形状
# study/trace_tensor_shapes.md
```

创建笔记文件：
```markdown
# Tensor Shape Tracing

## 输入阶段
- Input tokens: [batch=1, n_tokens=4] 
- Token IDs: [13536, 398, 7337, 22211]

## 嵌入阶段
- Embedding matrix: [vocab_size=32000, n_embd=4096]
- Output: [batch=1, n_tokens=4, n_embd=4096]

## 第一层 Transformer
### Self-Attention
- Input: [1, 4, 4096]
- Wq, Wk, Wv: [4096, 4096]
- Q, K, V: [1, 4, 4096]
- K^T: [1, 4096, 4]
- QK^T: [1, 4, 4]  # 注意力分数矩阵
- Softmax(QK^T): [1, 4, 4]
- Output: [1, 4, 4096]

### Feed-Forward
- Input: [1, 4, 4096]
- W1: [4096, 11008]
- Hidden: [1, 4, 11008]
- W2: [11008, 4096]
- Output: [1, 4, 4096]

## 输出阶段
- Final layer output: [1, 4, 4096]
- Output projection: [4096, 32000]
- Logits: [1, 4, 32000]
- 只取最后一个 token: [1, 32000]
```

## 学习检查清单

完成以下实验后，你应该能够：

- [ ] 成功编译和运行 llama.cpp
- [ ] 理解分词的过程和结果
- [ ] 观察到 KV 缓存的性能提升
- [ ] 知道模型的基本参数（层数、维度等）
- [ ] 理解不同采样策略的效果
- [ ] 能追踪代码执行流程
- [ ] 画出 tensor 的形状变化
- [ ] 解释为什么第一个 token 最慢

## 下一步

完成这些实验后，建议：

1. **深入源码**
   - 精读 `llm_build_llama()` 函数
   - 理解 `ggml_mul_mat()` 的实现
   - 研究 KV 缓存的数据结构

2. **尝试修改**
   - 修改温度参数，观察效果
   - 实现一个简单的采样策略
   - 添加性能监控点

3. **对比学习**
   - 对比 llama.cpp 和 PyTorch 实现
   - 理解量化带来的精度损失
   - 学习其他优化技术（Flash Attention 等）

## 常见问题

### Q: 模型文件太大怎么办？
A: 使用 Q4_K_M 量化版本，或者下载 TinyLlama 等小模型。

### Q: Metal/GPU 加速不工作？
A: 检查是否正确编译（`make`），使用 `--n-gpu-layers` 参数。

### Q: 如何理解量化？
A: 从 F32 → F16 → Q8 → Q4 逐步简化，观察精度和速度的权衡。

### Q: 为什么有时候输出很慢？
A: 可能是：
- 第一个 token（prompt processing）
- 内存不足导致 swap
- CPU/GPU 切换开销

### Q: 如何调试 segfault？
A: 使用 lldb/gdb，检查模型文件是否完整，确认内存充足。

Happy Learning! 🎓
