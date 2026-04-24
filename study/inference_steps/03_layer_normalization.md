# 03. Layer Normalization（层归一化）

> **核心问题**: 为什么需要预归一化？它解决了什么问题？

## 🎯 一句话总结

**Layer Normalization 将每个 token 的向量标准化（均值0，方差1），防止数值爆炸/消失，让训练更稳定，推理更准确。**

---

## 📖 目录

1. [为什么需要归一化？](#为什么需要归一化)
2. [归一化的数学原理](#归一化的数学原理)
3. [数值示例演示](#数值示例演示)
4. [RMS Norm vs Layer Norm](#rms-norm-vs-layer-norm)
5. [代码实现](#代码实现)
6. [常见问题](#常见问题)

---

## 为什么需要归一化？

### 问题1：数值爆炸

想象没有归一化的情况：

```python
# 第1层输出
layer1_output = [[0.5, 0.8, -0.3, 0.2]]  # 范围：-0.3 到 0.8

# 经过矩阵乘法（权重可能很大）
weights = [[2.0, 3.0, ...], ...]
layer2_input = layer1_output × weights
# 结果: [[15.3, -8.9, 23.4, ...]]  # 范围变大了！

# 第2层
layer2_output = layer2_input × weights
# 结果: [[342.1, -567.8, 891.2, ...]]  # 越来越大！

# 第32层后...
layer32_output = [很大的数, 很大的数, ...]
# 可能导致：
# • 数值溢出（超过 float32 的范围）
# • 梯度消失/爆炸（训练时）
# • 预测不稳定
```

**可视化：**
```
层0:  |---*---|     范围: -1 到 1
层1:  |------*------|  范围: -5 到 5
层2:  |------------*-----------|  范围: -20 到 20
层3:  数值溢出！💥
```

### 问题2：不同维度的尺度差异

```python
# 一个 token 的向量
vector = [0.001, 150.0, -0.5, 80.0, 0.02, -200.0, 0.1, 90.0]
         ↑       ↑                ↑                     ↑
      很小      很大            很大                  很大

# 问题：
# • 大的维度主导计算
# • 小的维度被忽略
# • 丢失信息
```

### 问题3：训练不稳定

```python
# 不同 batch 的输入范围差异很大
batch1: [[0.1, 0.2, 0.3], ...]  # 小数值
batch2: [[10.5, 8.9, 12.3], ...]  # 大数值

# 导致：
# • 梯度不稳定
# • 学习率难调
# • 需要很长时间收敛
```

---

## 归一化的数学原理

### 标准的 Layer Normalization

**目标**: 让每个向量的均值=0，标准差=1

**公式**:
```
对于向量 x = [x₁, x₂, ..., xₙ]

1. 计算均值 μ:
   μ = (x₁ + x₂ + ... + xₙ) / n

2. 计算方差 σ²:
   σ² = [(x₁-μ)² + (x₂-μ)² + ... + (xₙ-μ)²] / n

3. 归一化:
   x̂ᵢ = (xᵢ - μ) / √(σ² + ε)
   
   其中 ε = 1e-5 (很小的数，防止除0)

4. 缩放和平移（可学习参数）:
   yᵢ = γ · x̂ᵢ + β
   
   γ, β 是训练学习的参数
```

### RMS Normalization (LLaMA 使用的版本)

**简化版本**: 只用均方根，不减均值

**公式**:
```
RMS(x) = √[(x₁² + x₂² + ... + xₙ²) / n]

x̂ᵢ = xᵢ / RMS(x)

yᵢ = γ · x̂ᵢ  (只有缩放，没有平移)
```

**为什么用 RMS Norm？**
- 计算更简单（少一步减均值）
- 性能相当
- 节省计算资源

---

## 数值示例演示

### 示例1：标准 Layer Normalization

```python
import numpy as np

# 一个 token 的 8 维向量（归一化前）
x = np.array([0.4, -0.1, 0.6, 0.2, -0.3, 0.9, 0.1, -0.4])

print("原始向量:", x)
print(f"均值: {x.mean():.3f}")
print(f"标准差: {x.std():.3f}")

# 步骤1: 计算均值
mean = x.mean()
# mean = (0.4 - 0.1 + 0.6 + 0.2 - 0.3 + 0.9 + 0.1 - 0.4) / 8
# mean = 1.4 / 8 = 0.175

# 步骤2: 计算标准差
std = x.std()
# std ≈ 0.45

# 步骤3: 归一化
epsilon = 1e-5
x_norm = (x - mean) / (std + epsilon)

print("\n归一化后:", x_norm)
print(f"新均值: {x_norm.mean():.6f}")  # ≈ 0
print(f"新标准差: {x_norm.std():.6f}")  # ≈ 1
```

**输出**:
```
原始向量: [ 0.4 -0.1  0.6  0.2 -0.3  0.9  0.1 -0.4]
均值: 0.175
标准差: 0.447

归一化后: [ 0.50  -0.61  0.95  0.06  -1.06  1.62  -0.17  -1.28]
新均值: 0.000000
新标准差: 1.000000
```

**可视化效果**:
```
归一化前:
  -0.4  -0.1   0.1   0.2   0.4   0.6   0.9
  <----|----|----|----|----|----|---->
         分布不均匀，偏向右边

归一化后:
  -1.28      -0.61     0.06      0.95     1.62
  <----|----------|---------|---------|---->
         对称分布，中心在0，标准差为1
```

### 示例2：RMS Normalization (LLaMA)

```python
import numpy as np

# 同样的向量
x = np.array([0.4, -0.1, 0.6, 0.2, -0.3, 0.9, 0.1, -0.4])

# 计算 RMS (Root Mean Square)
rms = np.sqrt((x ** 2).mean())
# rms = √[(0.16 + 0.01 + 0.36 + 0.04 + 0.09 + 0.81 + 0.01 + 0.16) / 8]
# rms = √[1.64 / 8]
# rms = √0.205
# rms ≈ 0.453

# RMS 归一化
x_rms_norm = x / rms

print("原始向量:", x)
print(f"RMS: {rms:.3f}")
print("\nRMS归一化后:", x_rms_norm)
print(f"新RMS: {np.sqrt((x_rms_norm**2).mean()):.6f}")  # ≈ 1
```

**输出**:
```
原始向量: [ 0.4 -0.1  0.6  0.2 -0.3  0.9  0.1 -0.4]
RMS: 0.453

RMS归一化后: [ 0.88  -0.22  1.32  0.44  -0.66  1.99  0.22  -0.88]
新RMS: 1.000000
```

### 示例3：对比不同情况

```python
# 情况A：小数值
small = np.array([0.01, 0.02, -0.01, 0.03])
small_norm = (small - small.mean()) / small.std()
print("小数值归一化:", small_norm)

# 情况B：大数值
large = np.array([100, 200, -100, 300])
large_norm = (large - large.mean()) / large.std()
print("大数值归一化:", large_norm)

# 归一化后变得相似！
# small_norm ≈ [-0.87, 0.00, -1.16, 1.74]
# large_norm ≈ [-0.87, 0.00, -1.16, 1.74]
```

**关键洞察**: 
- 无论原始数值大小，归一化后都在相似范围
- 保证了不同层之间的稳定性

---

## 实际应用场景

### 场景1：Transformer 开始每一层前

```python
# src/llama.cpp 简化版

def transformer_layer(input_tensor):
    # ===== 注意力部分 =====
    # 1️⃣ 先归一化
    normed1 = rms_norm(input_tensor)
    
    # 2️⃣ 自注意力
    attention_out = self_attention(normed1)
    
    # 3️⃣ 残差连接
    after_attn = input_tensor + attention_out
    
    # ===== 前馈部分 =====
    # 4️⃣ 再次归一化
    normed2 = rms_norm(after_attn)
    
    # 5️⃣ 前馈网络
    ffn_out = feed_forward(normed2)
    
    # 6️⃣ 再次残差连接
    output = after_attn + ffn_out
    
    return output
```

**为什么在每个子层前都归一化？**
1. 自注意力和前馈网络都是复杂的矩阵运算
2. 容易导致数值变化
3. 归一化保证输入在合理范围

### 场景2：对比有无归一化

```python
# 没有归一化
x = [0.5, 0.8, -0.3]
layer1 = relu(x @ W1)  # 范围变大
layer2 = relu(layer1 @ W2)  # 更大
layer3 = relu(layer2 @ W3)  # 爆炸！

# 有归一化
x = [0.5, 0.8, -0.3]
x_norm = normalize(x)
layer1 = relu(x_norm @ W1)  # 稳定
layer1_norm = normalize(layer1)
layer2 = relu(layer1_norm @ W2)  # 稳定
layer2_norm = normalize(layer2)
layer3 = relu(layer2_norm @ W3)  # 依然稳定！
```

---

## RMS Norm vs Layer Norm

### 对比表

| 特性 | Layer Norm | RMS Norm (LLaMA) |
|------|-----------|------------------|
| **计算步骤** | 1. 减均值<br>2. 除以标准差<br>3. 缩放+平移 | 1. 除以RMS<br>2. 缩放 |
| **可学习参数** | γ (缩放), β (平移) | 仅 γ (缩放) |
| **计算量** | 较多 | 较少 |
| **均值** | 强制为 0 | 不强制 |
| **效果** | 略好 | 相当 |
| **速度** | 慢 | 快 ✓ |

### 数学对比

```python
# Layer Norm
mean = x.mean()
std = x.std()
normalized = (x - mean) / std
output = gamma * normalized + beta

# RMS Norm
rms = sqrt((x**2).mean())
normalized = x / rms
output = gamma * normalized
```

**LLaMA 为什么选择 RMS Norm？**
- 速度快 15-20%
- 效果相当
- 对于大模型，任何节省都很重要

---

## 代码实现

### llama.cpp 中的实现

```cpp
// ggml/src/ggml.c

struct ggml_tensor * ggml_rms_norm(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    float                 eps) {  // epsilon 防止除0
    
    // 创建结果张量
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);
    
    result->op = GGML_OP_RMS_NORM;
    result->src[0] = a;
    
    return result;
}

// 实际计算（简化）
static void ggml_compute_forward_rms_norm(
    const struct ggml_tensor * src0,
    struct ggml_tensor * dst) {
    
    const int64_t ne00 = src0->ne[0];  // 向量维度
    
    for (int i1 = 0; i1 < src0->ne[1]; i1++) {  // 对每个 token
        float sum = 0.0;
        
        // 计算平方和
        for (int i0 = 0; i0 < ne00; i0++) {
            float val = src0->data[i1 * ne00 + i0];
            sum += val * val;
        }
        
        // RMS
        const float mean_squared = sum / ne00;
        const float rms = sqrtf(mean_squared + eps);
        
        // 归一化
        for (int i0 = 0; i0 < ne00; i0++) {
            dst->data[i1 * ne00 + i0] = src0->data[i1 * ne00 + i0] / rms;
        }
    }
}
```

### Python 参考实现

```python
import numpy as np

def rms_norm(x, weight, eps=1e-5):
    """
    RMS Normalization
    
    Args:
        x: 输入张量 [batch, seq_len, hidden_dim]
        weight: 可学习的缩放参数 [hidden_dim]
        eps: 防止除0的小数
    
    Returns:
        归一化后的张量
    """
    # 计算 RMS (对最后一个维度)
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    
    # 归一化
    x_norm = x / rms
    
    # 应用可学习的缩放
    return weight * x_norm

# 示例
x = np.random.randn(1, 3, 8)  # [batch=1, tokens=3, dim=8]
weight = np.ones(8)  # 初始化为1
output = rms_norm(x, weight)

print(f"输入形状: {x.shape}")
print(f"输出形状: {output.shape}")
print(f"输入RMS: {np.sqrt(np.mean(x**2, axis=-1))}")
print(f"输出RMS: {np.sqrt(np.mean(output**2, axis=-1))}")  # 应该接近1
```

---

## 可视化理解

### 归一化的效果

```python
import matplotlib.pyplot as plt
import numpy as np

# 生成测试数据
np.random.seed(42)
n_tokens = 100
dim = 4096

# 模拟经过多层后的数据（分布变化）
data_before = []
data_after = []

for layer in range(5):
    if layer == 0:
        x = np.random.randn(n_tokens, dim) * 0.5
    else:
        # 模拟数值累积
        x = data_before[-1] @ np.random.randn(dim, dim) * 0.1
    
    data_before.append(x.flatten())
    
    # 应用 RMS Norm
    rms = np.sqrt(np.mean(x**2, axis=-1, keepdims=True))
    x_norm = x / rms
    data_after.append(x_norm.flatten())

# 绘制分布
fig, axes = plt.subplots(2, 5, figsize=(15, 6))

for i in range(5):
    # 归一化前
    axes[0, i].hist(data_before[i], bins=50, alpha=0.7)
    axes[0, i].set_title(f'Layer {i} (Before)')
    axes[0, i].set_xlim(-10, 10)
    
    # 归一化后
    axes[1, i].hist(data_after[i], bins=50, alpha=0.7, color='green')
    axes[1, i].set_title(f'Layer {i} (After RMS Norm)')
    axes[1, i].set_xlim(-10, 10)

plt.tight_layout()
plt.savefig('normalization_effect.png')
print("保存图片: normalization_effect.png")
```

---

## 常见问题

### Q1: 为什么不对整个 batch 归一化？

**A: Batch Norm vs Layer Norm**

```python
# Batch Normalization（不适合 Transformer）
# 对 batch 维度归一化
batch = [[vec1], [vec2], [vec3], ...]  # 多个样本
mean_across_batch = mean([vec1, vec2, vec3, ...])
# 问题：推理时batch=1，无法归一化！

# Layer Normalization（Transformer 使用）
# 对 feature 维度归一化
vec = [x1, x2, x3, ..., xₙ]  # 一个向量
mean_across_features = mean([x1, x2, ..., xₙ])
# 优势：每个样本独立，batch大小无影响
```

### Q2: 归一化会丢失信息吗？

**A: 不会！有可学习参数恢复**

```python
# 归一化：x̂ = x / rms  （强制 RMS=1）
# 但有可学习参数 γ：
y = γ · x̂

# 训练时，γ 可以学到最优的缩放
# 例如：γ = [2.0, 0.5, 1.0, ...]
# 让重要的维度放大，不重要的缩小
```

### Q3: 为什么叫"预归一化"（Pre-Norm）？

**A: 归一化的位置**

```python
# Post-Norm（旧设计）
x = input
attn_out = self_attention(x)
x = x + attn_out
x = layer_norm(x)  # 在残差后

# Pre-Norm（现代设计，LLaMA）
x = input
x_norm = layer_norm(x)  # 在自注意力前！
attn_out = self_attention(x_norm)
x = x + attn_out

优势：
• 训练更稳定
• 梯度流动更好
• 可以训练更深的网络
```

### Q4: epsilon (ε) 有什么用？

**A: 防止除0**

```python
# 如果 RMS 很小（接近0）
rms = 0.0000001
x_norm = x / rms  # 会得到很大的数！

# 加上 epsilon
rms = sqrt(mean_squared + 1e-5)
# 即使 mean_squared = 0
# rms 至少是 sqrt(1e-5) ≈ 0.003
# 避免除0和数值爆炸
```

### Q5: 归一化增加了多少计算量？

**A: 很少！而且值得**

```python
# RMS Norm 的计算量
# 对于 [batch, seq_len, hidden_dim] 的张量

# 1. 平方：O(batch × seq_len × hidden_dim)
# 2. 求和：O(batch × seq_len × hidden_dim)
# 3. 开方：O(batch × seq_len)
# 4. 除法：O(batch × seq_len × hidden_dim)

# 总计：O(batch × seq_len × hidden_dim)

# 相比矩阵乘法 O(seq_len² × hidden_dim²)
# 归一化的开销很小（< 1%）
```

### Q6: 训练时归一化参数如何初始化？

**A: 通常初始化为 1**

```python
# γ (gamma) 初始化为 1
gamma = np.ones(hidden_dim)

# 这样归一化后：
y = gamma * (x / rms)
  = 1 * (x / rms)  
  = x / rms

# 训练过程中，γ 会调整到最优值
# 例如：gamma = [1.2, 0.8, 1.5, ...]
```

---

## 💡 关键要点

### 记住这三点

1. **为什么需要？** 
   - 防止数值爆炸/消失
   - 稳定训练和推理

2. **做了什么？**
   - 让每个向量的 RMS = 1
   - 保持相对大小关系

3. **什么时候用？**
   - 每个 Transformer 子层之前
   - 总共 32层 × 2 = 64次（LLaMA-7B）

### 实践建议

```python
# ✅ 推荐：理解归一化的效果
x = np.random.randn(3, 8) * 10  # 大数值
x_norm = x / np.sqrt((x**2).mean(axis=1, keepdims=True))
print("归一化前范围:", x.min(), "到", x.max())
print("归一化后范围:", x_norm.min(), "到", x_norm.max())

# ✅ 推荐：在 llama.cpp 中找到 RMS Norm
grep -r "rms_norm" src/llama.cpp

# ✅ 推荐：对比有无归一化
# 修改代码，注释掉归一化，观察输出变化
```

---

**下一步**: 理解了归一化后，继续学习 [04_self_attention.md](04_self_attention.md) - 自注意力机制！
