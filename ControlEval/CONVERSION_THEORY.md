# ControlEval to ControlEval_new_metrics Conversion Theory

## 学术理论基础

本文档说明从 ControlEval（旧指标）转换到 ControlEval_new_metrics（新指标）的理论依据和转换逻辑。

## 1. Rise Time（上升时间）与 Settling Time（调节时间）的关系

### 理论依据

根据经典控制理论（Ogata, K. "Modern Control Engineering", Franklin et al. "Feedback Control of Dynamic Systems"）：

#### 二阶系统标准关系

对于标准二阶系统传递函数：
```
G(s) = ωn² / (s² + 2ζωn·s + ωn²)
```

其中：
- `ζ` (zeta) 是阻尼比
- `ωn` 是自然频率

**标准时域指标公式：**

1. **Rise Time (Tr)**：从 10% 到 90% 稳态值
   ```
   Tr ≈ 1.8 / (ζ·ωn)  (对于 0.5 < ζ < 0.8)
   ```

2. **Settling Time (Ts)**：进入并保持在 ±2% 容差带内
   ```
   Ts ≈ 4 / (ζ·ωn)  (对于 2% 容差)
   ```

**因此，理论关系为：**
```
Tr / Ts ≈ 1.8 / 4 ≈ 0.45
```

即：**Rise Time ≈ 0.45 × Settling Time**（对于典型欠阻尼系统）

#### 一阶系统关系

对于一阶系统 `G(s) = 1/(τs + 1)`：
- Rise Time: `Tr ≈ 2.2τ`
- Settling Time: `Ts ≈ 4τ`
- 因此：`Tr / Ts ≈ 0.55`

#### 实际转换因子

考虑到：
1. 系统类型多样（一阶、二阶、高阶）
2. 阻尼比变化范围
3. 保守设计原则

**我们采用转换因子：0.4**（介于 0.45 和 0.55 之间，偏保守）

```
rise_time_min = settling_time_min × 0.4
rise_time_max = settling_time_max × 0.4
```

### 更精确的方法

脚本提供了基于实际系统计算的选项，通过以下步骤：
1. 构建系统传递函数
2. 计算闭环阶跃响应
3. 使用 `control.step_info()` 直接提取 Rise Time
4. 设置合理的设计范围（min = 0.5×实际值，max = 2.0×实际值）

## 2. Stability Margin（稳定性裕度）与 Gain Margin（增益裕度）的关系

### 理论依据

稳定性裕度（Stability Margin, SM）是一个综合的鲁棒性指标，结合了增益裕度和相位裕度。

#### 定义

根据鲁棒控制理论（Zhou, K. & Doyle, J. "Essentials of Robust Control"）：

稳定性裕度定义为系统距离不稳定边界的**最小距离**，可以表示为：
```
SM = min(GM, PM_normalized)
```

其中：
- `GM` 是增益裕度（Gain Margin）
- `PM_normalized` 是归一化的相位裕度（通常 PM/60）

#### 经验关系

对于设计良好的控制系统：
- **GM ≥ 5 dB** 通常对应 **SM ≥ 0.3**
- **GM ≥ 10 dB** 通常对应 **SM ≥ 0.5**

这是因为：
- 增益裕度 5 dB 意味着系统可以承受约 1.78 倍的增益变化
- 这对应于稳定性裕度约 0.3-0.4

#### 转换策略

**保守方法（推荐）：**
```python
if gain_margin_min >= 5:
    stability_margin_min = 0.3  # 标准鲁棒设计目标
else:
    stability_margin_min = max(0.2, gain_margin_min / 20.0)
```

**理由：**
- 0.3 是控制工程中广泛接受的鲁棒性设计目标
- 对于 GM < 5 的系统，按比例缩放但保持最小值 0.2

## 3. ITAE（积分时间加权绝对误差）

### 理论依据

ITAE（Integral of Time-weighted Absolute Error）是控制工程中的标准性能指标。

#### 定义

```
ITAE = ∫₀^∞ t · |e(t)| dt
```

其中 `e(t) = r(t) - y(t)` 是跟踪误差。

#### 学术意义

1. **时间加权**：对后期误差给予更大权重，强调快速响应
2. **绝对误差**：避免正负误差抵消
3. **标准指标**：在控制工程文献中广泛使用（Graham & Lathrop, 1953）

#### 计算方法

脚本使用 `util.compute_ITAE()` 函数，该方法：
1. 计算系统闭环阶跃响应
2. 计算误差：`e(t) = 1 - y(t)`
3. 使用梯形积分法计算：`ITAE = ∫ t·|e(t)| dt`

#### 设计范围设置

```python
ITAE_max = ITAE_actual × 2.5
```

这为控制器设计提供了合理的性能空间。

## 4. 转换方法选择

### 方法一：基于公式估算（快速）

**优点：**
- 速度快
- 不需要系统仿真
- 基于控制理论标准关系

**缺点：**
- 精度较低
- 不适用于非标准系统

**适用场景：**
- 大规模数据集
- 初步转换
- 系统类型已知且标准

### 方法二：基于实际计算（推荐）

**优点：**
- 精度高
- 适用于各种系统类型
- 直接使用系统模型

**缺点：**
- 计算时间较长
- 需要系统传递函数

**适用场景：**
- 需要高精度
- 系统类型多样
- 最终数据集生成

## 5. 参考文献

1. **Ogata, K.** (2010). *Modern Control Engineering* (5th ed.). Prentice Hall.
   - Chapter 5: Transient and Steady-State Response Analyses
   - Section 5.3: Second-Order Systems

2. **Franklin, G. F., Powell, J. D., & Workman, M. L.** (1998). *Digital Control of Dynamic Systems* (3rd ed.). Addison-Wesley.
   - Chapter 3: Review of Continuous Control

3. **Zhou, K., & Doyle, J. C.** (1998). *Essentials of Robust Control*. Prentice Hall.
   - Chapter 2: Robust Stability

4. **Graham, D., & Lathrop, R. C.** (1953). "The synthesis of optimum transient response: Criteria and standard forms." *Transactions of the American Institute of Electrical Engineers*, 72(5), 273-288.
   - ITAE criterion introduction

5. **Dorf, R. C., & Bishop, R. H.** (2017). *Modern Control Systems* (13th ed.). Pearson.
   - Chapter 5: The Performance of Feedback Control Systems

## 6. 验证建议

转换后建议进行以下验证：

1. **统计检查**：
   - 检查 rise_time 是否在合理范围内（通常 < settling_time）
   - 检查 stability_margin 是否在 [0.2, 0.6] 范围内
   - 检查 ITAE_max 是否为正且有限

2. **样本验证**：
   - 随机选择几个系统，手动计算指标
   - 对比转换前后的系统特性

3. **一致性检查**：
   - 确保相同系统在不同场景下的一致性
   - 验证指标之间的逻辑关系

## 7. 使用说明

运行转换脚本：
```bash
cd ControlEval
python convert_to_new_metrics.py
```

选择计算模式：
- **y**: 使用实际系统计算（推荐，更准确）
- **N**: 使用公式估算（快速，适合大规模数据）

## 总结

本转换方案基于经典控制理论和鲁棒控制理论，提供了：
1. **理论支持**：基于标准控制工程教材和文献
2. **实用方法**：提供估算和精确计算两种选项
3. **保守设计**：确保转换后的指标要求是可实现的
4. **灵活性**：可根据需要选择计算精度

转换后的数据集保持了与原数据集相同的系统特性，同时提供了更现代的性能指标，便于控制器设计和评估。
