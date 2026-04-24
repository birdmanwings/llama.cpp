# llama.cpp 学习路线图

## 阶段一：基础准备（1-2周）

### 1.1 数学基础
- [ ] 线性代数：矩阵乘法、转置、维度变换
- [ ] 概率论：softmax、采样
- [ ] 推荐资源：3Blue1Brown 的线性代数视频

### 1.2 深度学习基础
- [ ] 理解神经网络的前向传播
- [ ] 了解张量操作的概念
- [ ] 推荐资源：《深度学习》花书前三章

### 1.3 C++ 基础（如果不熟悉）
- [ ] 指针和内存管理
- [ ] 结构体和类
- [ ] 文件 I/O

## 阶段二：理解 Transformer 架构（2-3周）

### 2.1 精读论文和博客
- [ ] **必读**：[The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [ ] **必读**：[Attention Is All You Need](https://arxiv.org/abs/1706.03762) 原论文
- [ ] 理解自注意力机制的数学原理

### 2.2 核心概念深入
- [ ] 自注意力机制：Q/K/V 的作用
- [ ] 多头注意力：为什么需要多个头
- [ ] 位置编码：如何表示 token 的位置
- [ ] 前馈网络：每层的作用
- [ ] Layer Normalization：稳定训练

### 2.3 动手实践
```python
# 建议用 PyTorch 实现一个简化版 Transformer
- [ ] 实现单头自注意力
- [ ] 实现多头自注意力
- [ ] 搭建完整的 Transformer Block
```

## 阶段三：深入 llama.cpp 代码（3-4周）

### 3.1 项目结构熟悉
```bash
llama.cpp/
├── ggml/           # 张量库核心
├── src/            # llama 模型实现
├── common/         # 工具函数
├── examples/       # 示例程序
└── tests/          # 测试
```

### 3.2 关键文件阅读顺序

#### 第一步：理解张量库（ggml）
- [ ] `ggml/include/ggml.h` - 张量结构定义
- [ ] `ggml/src/ggml.c` - 基础张量操作
  - `ggml_tensor` 结构体
  - `ggml_mul_mat()` - 矩阵乘法
  - `ggml_transpose()` - 转置
  - `ggml_view_*()` - 视图操作

#### 第二步：模型加载和推理
- [ ] `src/llama.cpp` - 核心推理逻辑
  - `llama_model_load()` - 模型加载
  - `llm_build_llama()` - 构建计算图
  - `llama_decode()` - 推理入口
  
#### 第三步：分词和采样
- [ ] `common/common.cpp` - 分词实现
  - `llama_tokenize()` - BPE 分词
- [ ] `common/sampling.cpp` - 采样策略
  - `llama_sample_token()` - token 采样
  - 温度采样、Top-p、Top-k

#### 第四步：优化技术
- [ ] KV 缓存实现
  - `llama_kv_cache` 结构
  - 缓存的使用和更新
- [ ] 量化技术
  - `ggml/src/ggml-quants.c`
  - 不同量化格式（Q4_0, Q8_0 等）

### 3.3 调试和实验
```bash
# 编译 llama.cpp
make

# 运行简单推理，观察输出
./llama-cli -m models/your-model.gguf -p "Hello" -n 10

# 启用详细日志
LLAMA_LOG_LEVEL=debug ./llama-cli ...
```

## 阶段四：专项深入（按兴趣选择）

### 4.1 性能优化方向
- [ ] 研究 CUDA/Metal 后端实现
- [ ] 学习矩阵乘法优化技巧
- [ ] 理解内存访问模式
- [ ] PagedAttention（vLLM）

### 4.2 模型量化方向
- [ ] 理解不同量化方法（INT8, INT4, FP16）
- [ ] 实现自定义量化策略
- [ ] 分析量化对精度的影响

### 4.3 新架构支持
- [ ] 添加新模型支持（如 Qwen, Gemma）
- [ ] 理解不同架构的差异
- [ ] 实现特殊 token 处理

## 阶段五：实战项目（持续）

### 项目建议
1. **性能分析工具**
   - 统计每层的耗时
   - 可视化计算图
   
2. **自定义采样器**
   - 实现 Grammar-based sampling
   - 支持 JSON 输出约束

3. **模型服务化**
   - 基于 llama.cpp 构建 API 服务
   - 添加批处理支持

4. **移动端部署**
   - 在 iOS/Android 上运行
   - 优化内存占用

## 学习资源汇总

### 必读文章
- ✅ 你当前的这篇文章（推理流程详解）
- [GPT in 60 Lines of NumPy](https://jaykmody.com/blog/gpt-from-scratch/)
- [LLM Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/)

### 代码仓库
- [llama.cpp](https://github.com/ggerganov/llama.cpp) - 主仓库
- [llama2.c](https://github.com/karpathy/llama2.c) - Karpathy 的极简实现
- [nanoGPT](https://github.com/karpathy/nanoGPT) - 训练代码参考

### 视频课程
- Andrej Karpathy: [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- Stanford CS224N: NLP with Deep Learning

### 社区
- llama.cpp GitHub Discussions
- Hugging Face 论坛

## 学习建议

### ✅ 推荐做法
- 从简单例子开始，逐步深入
- 修改代码参数，观察影响
- 画图理解张量的形状变化
- 用小模型实验（节省时间）
- 记录学习笔记

### ❌ 避免陷阱
- 不要一开始就看最底层的 CUDA 代码
- 不要跳过数学推导直接看代码
- 不要同时学太多概念
- 不要忽视 article1.md 中的图示

## 评估检查点

### 阶段一检查
- [ ] 能手写矩阵乘法的维度变换
- [ ] 理解 softmax 的作用

### 阶段二检查  
- [ ] 能画出 Transformer 的架构图
- [ ] 能解释自注意力的计算过程
- [ ] 理解为什么需要 mask

### 阶段三检查
- [ ] 能编译并运行 llama.cpp
- [ ] 能追踪一个 token 的推理过程
- [ ] 理解 KV 缓存的优化原理

### 阶段四检查
- [ ] 能解释不同量化方法的区别
- [ ] 能分析性能瓶颈

## 当前建议：你应该从这里开始

基于你已经阅读了 article1.md，建议你：

1. **巩固理论**（1-2天）
   - 重读 article1.md 的自注意力部分
   - 手算一个 2x2 矩阵的注意力
   - 理解 KV 缓存为什么能加速

2. **上手代码**（3-5天）
   - 编译 llama.cpp
   - 下载一个小模型（如 TinyLlama）
   - 运行推理，观察输出
   - 添加打印语句，查看张量形状

3. **深入一个模块**（1周）
   - 选择：分词、注意力、KV缓存三选一
   - 精读相关代码
   - 尝试修改参数

祝学习顺利！🚀
