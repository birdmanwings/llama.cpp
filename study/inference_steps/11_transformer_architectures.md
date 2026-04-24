# 11. Transformer 三种架构：Encoder-Only、Decoder-Only、Encoder-Decoder

> **核心问题**：同样基于 Self-Attention，为什么会有三种不同的架构？为什么 GPT、LLaMA 都选择 Decoder-Only？

---

## 📖 目录

1. [三种架构的本质区别](#三种架构的本质区别)
2. [Encoder-Only](#encoder-only编码器架构)
3. [Decoder-Only](#decoder-only解码器架构)
4. [Encoder-Decoder](#encoder-decoder编码器-解码器架构)
5. [为什么主流 LLM 选择 Decoder-Only](#为什么主流-llm-选择-decoder-only)
6. [各架构代表模型](#各架构代表模型)
7. [总结对比](#总结对比)

---

## 三种架构的本质区别

在理解区别之前，需要先明白一个关键机制：**注意力遮罩（Attention Mask）**

```
Self-Attention 可以设置"谁能看谁"的规则：

双向注意力（Bidirectional）:       因果注意力（Causal）:
每个词都能看到所有词               每个词只能看到自己和之前的词

The  cat  sat  on                 The  cat  sat  on
 ↕    ↕    ↕    ↕                  ↓   ↙↓   ↙↙↓  ↙↙↙↓
The  cat  sat  on                 The  cat  sat  on

"sat" 可以看 "on"                 "sat" 看不到 "on"
→ 理解完整上下文                  → 只能看过去，不能看未来
→ 适合"理解"任务                  → 适合"生成"任务
```

**三种架构的核心差异就在于使用哪种注意力**：

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
架构              注意力类型          主要用途
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Encoder-Only      双向注意力          理解、分类、提取特征
Decoder-Only      因果注意力          生成文本
Encoder-Decoder   双向 + 因果         序列到序列转换
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

## Encoder-Only：编码器架构

### 结构

```
输入文本: "The cat sat on the mat"
    ↓ Tokenize
[The, cat, sat, on, the, mat]
    ↓
┌─────────────────────────────────┐
│         Encoder Block × N       │
│                                  │
│  [双向 Self-Attention]           │
│  每个词可以看到所有词             │
│        ↓                        │
│  [Feed Forward Network]         │
│        ↓                        │
│  [Layer Norm + Residual]        │
└─────────────────────────────────┘
    ↓
[h_The, h_cat, h_sat, h_on, h_the, h_mat]
每个词的向量都融合了完整上下文信息
    ↓
用于下游任务（分类、NER、问答等）
```

### 双向注意力示意

```
句子: "I love Paris because it is beautiful"

计算 "it" 的表示时，可以同时看到：

← 左边上下文          → 右边上下文
I  love  Paris  because  it  is  beautiful
                         ↑
                    "it" 同时看到左边的 "Paris"
                    和右边的 "beautiful"
                    
→ 可以准确理解 "it" = "Paris"
→ 理解更完整、更准确
```

### 训练方式：Masked Language Model (MLM)

```
原始句子: "The cat [MASK] on the mat"
目标:     预测 [MASK] = "sat"

训练时随机遮住15%的词，让模型预测：
  - 用左边的词 "The cat" 推断
  - 用右边的词 "on the mat" 推断
  - 双向信息都用上

为什么不能用自回归（从左到右预测）？
  - Encoder-Only 的输出是特征向量，不是下一个词
  - 它的目标是"理解"，不是"生成"
```

### 典型任务

```
✓ 文本分类
  "这部电影太好看了！" → [正面/负面]
  
✓ 命名实体识别 (NER)
  "苹果公司在库比蒂诺" → [苹果公司=ORG, 库比蒂诺=LOC]
  
✓ 句子相似度
  "我喜欢猫" vs "我爱猫" → 相似度: 0.92

✓ 问答（抽取式）
  问题: "谁发明了电话？"
  段落: "...亚历山大·贝尔于1876年发明了电话..."
  答案: 从段落中提取 "亚历山大·贝尔"
  
✗ 文本生成（不擅长）
  因为训练目标不是预测下一个词
```

### 代表模型：BERT

```
BERT (Bidirectional Encoder Representations from Transformers)
发布：2018年，Google

关键设计：
  - 12层 Encoder（BERT-Base）
  - 双向注意力
  - MLM + NSP 预训练

优势：
  - 对文本的"理解"能力极强
  - 在大量 NLU 任务上刷新SOTA
  
局限：
  - 不能直接生成文本
  - 推理时需要完整输入（不能流式生成）
```

---

## Decoder-Only：解码器架构

### 结构

```
输入: "The cat sat"
    ↓ Tokenize
[The, cat, sat]
    ↓
┌─────────────────────────────────┐
│         Decoder Block × N       │
│                                  │
│  [因果 Self-Attention]           │
│  每个词只能看到自己和之前的词     │
│        ↓                        │
│  [Feed Forward Network]         │
│        ↓                        │
│  [Layer Norm + Residual]        │
└─────────────────────────────────┘
    ↓
[h_The, h_cat, h_sat]
    ↓
预测下一个词: "on" (概率最高)
    ↓
输入变为 [The, cat, sat, on]
    ↓
再预测下一个词: "the"
    ↓ ... 循环 ...
最终输出: "The cat sat on the mat"
```

### 因果注意力示意（Causal Mask）

```
句子: "The cat sat on"

注意力矩阵（✓=可以看，✗=看不到）:

         The   cat   sat   on
The  [    ✓     ✗     ✗     ✗  ]  ← "The" 只看自己
cat  [    ✓     ✓     ✗     ✗  ]  ← "cat" 看 The + 自己
sat  [    ✓     ✓     ✓     ✗  ]  ← "sat" 看前三个
on   [    ✓     ✓     ✓     ✓  ]  ← "on" 看全部

特点：
  - 三角形遮罩
  - 确保"只能看过去，不能看未来"
  - 训练和推理行为一致
```

### 训练方式：Causal Language Model (CLM，自回归）

```
训练目标：给定前面的词，预测下一个词

输入:  [The, cat, sat, on, the]
目标:  [cat, sat, on,  the, mat]
       ↑每个位置预测下一个词

损失函数：
  L = -log P(cat|The)
    - log P(sat|The,cat)
    - log P(on|The,cat,sat)
    - log P(the|The,cat,sat,on)
    - log P(mat|The,cat,sat,on,the)

特点：
  - 训练效率高（一次前向传播处理所有位置）
  - 训练和推理完全一致（都是从左到右）
  - 无需特殊的遮罩类型（只有因果遮罩）
```

### 自回归生成过程

```
提示词: "今天天气"

步骤1：输入 ["今天", "天气"]
       → 预测概率分布
       → 选择 "真" (概率最高)
       
步骤2：输入 ["今天", "天气", "真"]
       → 预测概率分布
       → 选择 "好" 
       
步骤3：输入 ["今天", "天气", "真", "好"]
       → 预测概率分布
       → 选择 "，"
       
步骤4：输入 ["今天", "天气", "真", "好", "，"]
       → 预测概率分布
       → 选择 "适合"
       
步骤N：选择 [EOS] (end of sequence)
       → 停止生成

最终输出: "今天天气真好，适合出去走走"
```

### 代表模型：GPT 系列、LLaMA

```
GPT-1/2/3/4 (OpenAI):
  - 单纯的 Decoder-Only
  - 从 1.17亿 参数 → 1750亿参数
  - 同一架构，规模不断扩大
  
LLaMA/LLaMA-2/3 (Meta):
  - Decoder-Only + 一些改进
    (RoPE位置编码、SwiGLU激活函数、RMSNorm等)
  - 开源，供研究使用

Gemini, Claude, Qwen, Mistral...
  - 都是 Decoder-Only 变体
```

---

## Encoder-Decoder：编码器-解码器架构

### 结构

```
这是原始 Transformer 论文（2017）提出的架构：

输入序列(源语言): "Hello, how are you?"
                    ↓
         ┌──────────────────────┐
         │     Encoder × N      │
         │  [双向 Self-Attention] │
         │  完整理解输入序列      │
         └──────────┬───────────┘
                    │ 上下文向量 (Memory)
                    ↓
                  ┌─────────────────────────────┐
目标序列(目标语言): │       Decoder × N            │
"你好，你怎么样？" │  [因果 Self-Attention]        │
(逐词生成)        │  + [Cross-Attention]          │
                  │   Decoder 查询 Encoder 的输出  │
                  └─────────────────────────────┘
                    ↓
输出: "你好，你怎么样？"
```

### Cross-Attention（交叉注意力）

这是 Encoder-Decoder 独有的关键机制：

```
普通 Self-Attention:
  Q, K, V 都来自同一个序列
  → 序列内部的词互相关联

Cross-Attention:
  Q 来自 Decoder（当前生成状态）
  K, V 来自 Encoder（源序列的理解）
  → Decoder 向 Encoder "查询"信息


具体例子（翻译任务）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

源序列: "The cat sat"
目标序列: "猫 坐 了"（正在生成 "坐"）

Cross-Attention 计算:
  Q = "坐" 的查询向量  ← 来自 Decoder
  K = ["The", "cat", "sat"] 的键  ← 来自 Encoder
  V = ["The", "cat", "sat"] 的值  ← 来自 Encoder
  
  分数:
    "坐" 查询 "The": 0.05
    "坐" 查询 "cat": 0.20
    "坐" 查询 "sat": 0.75  ← "sat"(坐)和"坐"最相关！
  
  输出: 主要融合了 "sat" 的信息
  → Decoder 理解了 "坐" 对应源语言的 "sat"
```

### 训练方式：Seq2Seq

```
训练数据: 平行语料对
  ("Hello, how are you?", "你好，你怎么样？")
  ("I love machine learning", "我喜欢机器学习")
  ...

Teacher Forcing（训练时）:
  Encoder 输入: "Hello, how are you?"
  Decoder 输入: [BOS, "你好", "，", "你"]
  Decoder 目标: ["你好", "，", "你", "怎"]

  即使 Decoder 预测错了，也用正确答案作为下一步输入
  → 加速训练收敛
  
推理时（自回归）:
  Encoder 处理完整输入
  Decoder 逐词生成，每次用上一步的输出作为下一步输入
```

### 典型任务

```
✓ 机器翻译
  "Hello" → "你好"
  
✓ 文本摘要
  [长文章] → [摘要]
  
✓ 问答（生成式）
  [问题 + 文章] → [答案]
  
✓ 代码生成（早期）
  [注释描述] → [代码]
  
✓ 语音识别
  [音频特征] → [文字]（Whisper就是这种架构）
```

### 代表模型

```
T5 (Google, 2019):
  "Text-to-Text Transfer Transformer"
  把所有NLP任务统一为文本到文本的格式
  
BART (Facebook, 2019):
  特别适合文本摘要和生成任务
  
mT5 (Google, 2020):
  多语言版本的 T5
  
Whisper (OpenAI, 2022):
  语音识别，Encoder处理音频，Decoder生成文字
```

---

## 为什么主流 LLM 选择 Decoder-Only

这是核心问题。LLaMA、GPT、Gemini、Claude 为什么都选 Decoder-Only？

### 原因1：训练目标天然匹配

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Decoder-Only 的训练目标极其简单：
  给定前面的词，预测下一个词
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

训练数据: 互联网上所有文本
  → 不需要标注
  → 不需要平行语料
  → 任何文本都能用

损失函数:
  L = -Σ log P(token_t | token_1, ..., token_{t-1})
  
  在每本书、每篇文章、每条新闻上：
  "The" → 下一个词是"cat"的概率是多少？
  "The cat" → 下一个词是"sat"的概率是多少？
  ...
  
这种训练方式的优势：
  ✓ 数据无限：整个互联网都是训练数据
  ✓ 无监督：不需要人工标注
  ✓ 统一：所有任务用同一个目标
  ✓ 可扩展：数据越多，效果越好
```

### 原因2：涌现能力（Emergent Abilities）

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
预测下一个词 → 学会了几乎所有能力
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

要正确预测下一个词，模型必须学会：

1. 语法和语言规则
   "The cat ___" → 动词（"sat", "runs"）
   → 模型学会了语法

2. 事实知识
   "巴黎是法国的___" → "首都"
   → 模型学会了世界知识

3. 推理能力
   "如果A>B，B>C，那么A___C" → ">"
   → 模型学会了逻辑推理

4. 指令理解
   当训练数据包含"问答对"时：
   "Q: 1+1=? A: ___" → "2"
   → 模型学会了回答问题

5. 代码生成
   "def fibonacci(n):\n    if n<=1:\n        ___"
   → "return n"
   → 模型学会了编程

一个训练目标 → 获得所有能力！
这是 Encoder-Only 和 Encoder-Decoder 做不到的
```

### 原因3：推理效率优势

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Decoder-Only 推理时可以使用 KV Cache
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

生成第100个词时：
  需要知道前99个词的 K, V
  
Decoder-Only:
  ✓ 每步只计算新词的 Q, K, V
  ✓ 历史的 K, V 缓存起来复用
  ✓ 每步计算量：O(n) 而不是 O(n²)

为什么因果注意力可以缓存？
  因为过去的词的 K, V 不会因为新词的加入而改变！
  
  第t步：K_1, K_2, ..., K_t （缓存 K_1 到 K_{t-1}）
  第t+1步：K_1, K_2, ..., K_{t+1} （只需计算 K_{t+1}）
  
  ⚡ 这就是 KV Cache 的核心（见 10_kv_cache.md）


Encoder-Only 为什么难用 KV Cache？
  双向注意力：每个词需要看到所有词（包括未来）
  → 输入变化时，所有词的表示都要重新计算
  → Cache 失效
  → 不适合自回归生成

Encoder-Decoder 的 KV Cache？
  Encoder部分可以缓存（固定输入）
  Decoder部分可以缓存
  但需要额外的 Cross-Attention 计算
  → 比 Decoder-Only 更复杂
```

### 原因4：统一的 In-Context Learning

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Decoder-Only 天然支持 Few-Shot Learning
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Few-Shot 提示词:

"将以下英文翻译成中文：
英文：Hello → 中文：你好
英文：Thank you → 中文：谢谢
英文：Good morning → 中文：___"

对 Decoder-Only：
  这整个就是一段文本！
  模型把"示例"当作上下文
  预测 "___" 处 = "早上好"
  
  ✓ 无需任何微调
  ✓ 改改提示词就能做任何任务
  ✓ 极其灵活

对 Encoder-Decoder：
  需要明确区分"输入"和"输出"
  Few-Shot 的格式不那么自然
  → 因为 Encoder 只处理输入，Decoder 只生成输出
  → 示例样本的处理比较复杂

对 Encoder-Only：
  根本没有生成能力
  → 无法做翻译、摘要等生成任务
```

### 原因5：Scaling Law 更有效

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
更大的模型 = 更强的能力（对 Decoder-Only 尤为明显）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Scaling Law (Kaplan et al., 2020):
  模型参数量 N，数据量 D，计算量 C 满足：
  
  Loss ∝ (N/N₀)^{-α} × (D/D₀)^{-β}
  
  → 参数越多，数据越多，loss 越低
  → 能力越强

关键发现（Chinchilla, Hoffmann et al., 2022）：
  对于给定的计算预算：
  模型大小和数据量应该等比例扩大

Decoder-Only 的扩展路径非常清晰：
  GPT-1 (2018): 117M 参数
  GPT-2 (2019): 1.5B 参数
  GPT-3 (2020): 175B 参数
  GPT-4 (2023): ~1T 参数（推测）
  
  每次扩大，能力都有质的提升（涌现能力）
  
  同样规模下，Decoder-Only 的文本生成能力
  通常优于其他架构
```

### 原因6：实践中验证的架构

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
工业界大量实验证明 Decoder-Only 效果最好
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Google 的研究（PaLM 论文等）：
  在相同参数量、相同数据量下：
  Decoder-Only ≥ Encoder-Decoder ≥ Encoder-Only
  （对于生成任务）

为什么 Encoder-Decoder 不如 Decoder-Only？
  
  直觉上 Encoder-Decoder 应该更强：
    - Encoder：双向，理解更完整
    - Decoder：生成部分
    
  但实际上有问题：
    - 参数被"分割"：一半给 Encoder，一半给 Decoder
    - Encoder 的双向信息被 Cross-Attention "压缩"传给 Decoder
    - 信息传递有损失
    
  Decoder-Only：
    - 所有参数都用于生成
    - 注意力可以直接关注任何历史内容
    - 没有"瓶颈"（cross-attention bottleneck）
```

---

## 各架构代表模型

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
架构              代表模型             主要用途
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Encoder-Only      BERT (Google)        文本理解、分类
                  RoBERTa (Meta)       文本理解
                  ALBERT (Google)      轻量级理解
                  DeBERTa (Microsoft)  文本理解
                  
Encoder-Decoder   T5 (Google)          文本到文本通用任务
                  BART (Meta)          摘要、翻译
                  mT5 (Google)         多语言任务
                  Whisper (OpenAI)     语音识别
                  
Decoder-Only      GPT-2/3/4 (OpenAI)   通用文本生成
                  LLaMA/2/3 (Meta)     开源大语言模型
                  Gemini (Google)      多模态大语言模型
                  Claude (Anthropic)   对话助手
                  Mistral (Mistral)    高效大语言模型
                  Qwen (Alibaba)       中文大语言模型
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

## 总结对比

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
特性              Encoder-Only    Decoder-Only    Encoder-Decoder
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
注意力类型        双向             因果(单向)       双向 + 因果
训练方式          MLM              CLM(自回归)      Seq2Seq
文本生成          ✗               ✓               ✓
文本理解          ✓✓✓            ✓               ✓✓
Few-Shot          ✗               ✓✓✓            △
KV Cache          不适合           ✓✓✓            部分适用
数据需求          需要标注(微调)   无监督原始文本    需要平行语料
扩展能力          一般             极强             一般
代表模型         BERT             GPT/LLaMA        T5/Whisper
主要场景         分类/理解         通用对话/生成     翻译/摘要
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### 一句话总结

```
Encoder-Only:
  "读书人" — 理解深刻，但不能写文章
  → 适合：看懂文本，做分类/提取

Encoder-Decoder:
  "翻译官" — 读懂A语言，再写出B语言
  → 适合：固定格式的序列转换

Decoder-Only:
  "作家" — 想到什么写什么，而且读过的东西都记住了
  → 适合：自由生成，通用任务
  
主流 LLM 都是"作家"，因为：
  ✓ 用互联网文本就能训练（数据无限）
  ✓ 一个模型能做所有任务（通用性）
  ✓ KV Cache 让推理超高效（工程优势）
  ✓ 规模越大越强（Scaling Law）
```

### 为什么 Decoder-Only 能做到"理解"？

```
一个常见的误解：
  "Decoder-Only 只用单向注意力，理解能力应该比不上 Encoder!"

现实：
  GPT-4 等 Decoder-Only 在阅读理解、推理等任务上
  远超所有 Encoder-Only 模型
  
原因：
  1. 规模：GPT-4 ~1T 参数，BERT 只有 340M 参数
     参数量相差 3000 倍！
     
  2. 数据：GPT-4 训练数据几乎是 BERT 的 1000 倍以上
  
  3. 涌现能力：超过某个规模后，推理能力突然涌现
     BERT 根本没到这个规模
     
  4. 单向注意力也足够：
     生成 "Paris is the capital of ___" 时
     模型已经看到了完整的问题
     不需要"未来"的信息
     
     推理时因果注意力实际上是 "对已有信息的完整注意力"
     只是无法看到"未来生成的词"而已
     
结论：
  Decoder-Only 的"单向"是训练时的约束
  推理时，对于已有的 prompt，它可以充分理解所有内容
  限制只是不能看到"尚未生成的词"——这本来就是正确的！
```
