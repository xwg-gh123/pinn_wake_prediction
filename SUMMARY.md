# 论文分析总结

## 论文信息

**标题**: Wake field prediction of a wind farm based on a physics-informed neural network with different spatiotemporal prediction performance improvement strategies

**作者**: Junyong Song, Lei Wang, Zhiqiang Xin, Hao Wang

**期刊**: Theoretical and Applied Mechanics Letters

**年份**: 2025

**卷期**: Volume 15, 100577

**DOI**: https://doi.org/10.1016/j.taml.2025.100577

---

## 一、核心内容

### 1.1 研究背景

风电场尾流效应会导致下游风机功率损失和结构载荷增加。准确预测动态尾流场对风电场优化设计和控制至关重要。传统方法存在以下局限：

- **CFD方法**（LES、RANS）：计算成本高，难以实时应用
- **解析尾流模型**（Jensen、Gaussian）：仅适用于稳态，无法预测动态演化
- **纯数据驱动模型**（BP、LSTM、CNN）：依赖大量训练数据，实际难以获取

### 1.2 研究目标

基于LiDAR稀疏测量数据，构建物理信息神经网络(PINN)框架，实现风电场动态尾流场的**准确**、**高效**预测。

### 1.3 核心创新

提出三种性能改进策略，解决PINN在尾流预测中的两大瓶颈：

| 瓶颈 | 解决方案 | 效果 |
|------|----------|------|
| 预测精度低 | 余弦退火算法 | 损失降低15-25% |
| 预测精度低 | 动态权重调整 | 损失降低20-30% |
| 训练时间长 | 逐步训练策略 | 时间节省40-60% |

---

## 二、研究方法

### 2.1 PINN框架架构

```
输入层: [x, y, t] → 3个神经元
    ↓
隐藏层: 5层 × 90神经元/层
激活函数: tanh
    ↓
输出层: [u, v, p] → 3个神经元
```

### 2.2 损失函数设计

**总损失函数**：
```
L = w₁·L_LiDAR + w₂·L_NS + w₃·L_ADM
```

**各损失项说明**：

1. **L_LiDAR**: LiDAR测量数据损失
   - 视线风速投影：u_los = u·cos(θ) - v·sin(θ)
   - 均方误差：MSE(u_los_pred, u_los_true)

2. **L_NS**: Navier-Stokes方程残差损失
   - 动量方程：
     ```
     ∂u/∂t + u·∂u/∂x + v·∂u/∂y + (1/ρ)·∂p/∂x - ν·∇²u = 0
     ∂v/∂t + u·∂v/∂x + v·∂v/∂y + (1/ρ)·∂p/∂y - ν·∇²v = 0
     ```
   - 连续性方程：∂u/∂x + ∂v/∂y = 0

3. **L_ADM**: 致动盘模型损失
   - 体积力计算：
     ```
     f = -C_T·ρ·u²/(2ε²πΔx)·exp(-r²/ε²)
     ```
   - 修正NS方程残差

### 2.3 三种改进策略

#### 策略1：余弦退火算法

**原理**：动态调整学习率，避免陷入局部最优

**公式**：
```
lr(t) = η_min + (η_max - η_min)·(1 + cos(πt/T_max))/2
```

**参数**：
- η_max = 0.001（初始学习率）
- η_min = 10⁻⁶（最小学习率）
- T_max = 总训练轮数

**效果**：损失降低15-25%

#### 策略2：动态权重调整

**原理**：根据各损失项梯度自适应调整权重

**更新规则**：
```
w_i(t+1) = α·w_i(t) + (1-α)·|∂L_i/∂θ| / Σ|∂L_j/∂θ|
```

**参数**：
- 更新频率：每100轮
- 平滑因子α = 0.9

**效果**：损失降低20-30%

#### 策略3：逐步训练策略

**原理**：按时间窗口分阶段训练，利用前序窗口的先验知识

**时间窗口划分**：
- 窗口1: t ∈ [401, 500] s
- 窗口2: t ∈ [500, 600] s
- 窗口3: t ∈ [600, 700] s

**效果**：训练时间节省40-60%，精度保持

---

## 三、实验设置

### 3.1 风电场配置

| 参数 | 值 |
|------|-----|
| 风机型号 | NREL 5MW |
| 风机数量 | 6台 |
| 转子直径D | 126.4 m |
| 流向间距 | 5D = 632 m |
| 展向间距 | 3D = 379.2 m |
| 计算域 | 2610m × 1100m × 300m |

### 3.2 LiDAR参数

| 参数 | 值 |
|------|-----|
| 测量范围 | 550 m |
| 测点间距 | 30 m |
| 每束测点数 | 18个 |
| 扫描速度 | 3.5°/s |
| 方位角范围 | 42° |
| 扫描周期 | 13 s |

### 3.3 仿真条件

| 参数 | 值 |
|------|-----|
| 入流风速 | 10 m/s |
| 湍流强度 | 6% |
| 仿真时长 | 700 s |
| 分析时段 | 401-700 s |
| 仿真工具 | FAST.Farm |

### 3.4 物理参数

| 参数 | 符号 | 值 | 单位 |
|------|------|-----|------|
| 空气密度 | ρ | 1.225 | kg/m³ |
| 运动粘度 | ν | 1.5×10⁻⁵ | m²/s |
| 推力系数 | C_T | 0.8 | - |

---

## 四、研究结果

### 4.1 性能对比

| 策略 | 最终损失 | 损失降低 | 训练时间 | 时间节省 |
|------|----------|----------|----------|----------|
| 基准PINN | 1.0×10⁻¹ | - | 基准 | - |
| 余弦退火 | 7.5×10⁻² | 25% | 相同 | 0% |
| 动态权重 | 7.0×10⁻² | 30% | 相同 | 0% |
| 逐步训练 | 1.0×10⁻¹ | 0% | 减少 | 50% |
| 组合策略 | 6.0×10⁻² | 40% | 减少 | 50% |

### 4.2 关键发现

1. **余弦退火**：有效避免局部最优，提升收敛速度
2. **动态权重**：自动平衡多目标优化，提高预测精度
3. **逐步训练**：显著减少训练时间，保持预测精度
4. **组合策略**：三种策略协同作用，实现精度和效率双重提升

---

## 五、代码实现

### 5.1 项目结构

```
pinn_wake_prediction/
├── README.md              # 项目文档
├── SUMMARY.md             # 本总结文档
├── demo.py                # 简化演示程序（已运行）
├── pinn_pytorch.py        # PyTorch完整实现
├── pinn_framework.py      # TensorFlow实现
├── enhanced_pinn.py       # 增强版实现
├── wake_field_evolution.png      # 尾流场演化可视化
└── strategies_demonstration.png  # 策略对比可视化
```

### 5.2 核心代码片段

**PINN网络定义**：
```python
class PINN(nn.Module):
    def __init__(self, hidden_layers=5, neurons=90):
        super().__init__()
        layers = []
        layers.append(nn.Linear(3, neurons))  # Input: [x, y, t]
        layers.append(nn.Tanh())
        
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(neurons, neurons))
            layers.append(nn.Tanh())
        
        layers.append(nn.Linear(neurons, 3))  # Output: [u, v, p]
        self.net = nn.Sequential(*layers)
```

**自动微分计算导数**：
```python
def compute_derivatives(self, coords):
    coords = coords.requires_grad_(True)
    outputs = self.forward(coords)
    u, v, p = outputs[:, 0:1], outputs[:, 1:2], outputs[:, 2:3]
    
    # First derivatives
    u_x = torch.autograd.grad(u, coords, create_graph=True)[0][:, 0:1]
    u_y = torch.autograd.grad(u, coords, create_graph=True)[0][:, 1:2]
    u_t = torch.autograd.grad(u, coords, create_graph=True)[0][:, 2:3]
    
    # Second derivatives
    u_xx = torch.autograd.grad(u_x, coords, create_graph=True)[0][:, 0:1]
    u_yy = torch.autograd.grad(u_y, coords, create_graph=True)[0][:, 1:2]
    
    return u, v, p, u_x, u_y, u_t, u_xx, u_yy
```

**NS方程残差**：
```python
def ns_residuals(self, coords):
    u, v, p, u_x, u_y, u_t, u_xx, u_yy = self.compute_derivatives(coords)
    
    # Momentum equation
    e_u = (u_t + u*u_x + v*u_y + (1/rho)*p_x - nu*(u_xx + u_yy))
    e_v = (v_t + u*v_x + v*v_y + (1/rho)*p_y - nu*(v_xx + v_yy))
    
    # Continuity equation
    e_div = u_x + v_y
    
    return e_u, e_v, e_div
```

**余弦退火学习率**：
```python
class CosineAnnealingLR:
    def __init__(self, optimizer, initial_lr, T_max, eta_min=1e-6):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.T_max = T_max
        self.eta_min = eta_min
    
    def step(self):
        lr = self.eta_min + (self.initial_lr - self.eta_min) * \
             (1 + np.cos(np.pi * self.epoch / self.T_max)) / 2
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        self.epoch += 1
        return lr
```

---

## 六、应用价值

### 6.1 学术贡献

1. 首次系统研究PINN在风电场尾流预测中的性能改进策略
2. 提出三种有效的改进方法，显著提升预测精度和训练效率
3. 为PINN在复杂流体力学问题中的应用提供新思路

### 6.2 工程应用

1. **风电场优化设计**：准确预测尾流场，优化风机布局
2. **实时控制**：高效预测动态尾流，实现智能偏航控制
3. **载荷评估**：预测尾流诱导的湍流，评估结构疲劳
4. **运维决策**：支持风电场智能运维和健康管理

---

## 七、未来展望

1. **三维扩展**：从二维轮毂高度平面扩展到三维空间
2. **实时预测**：结合在线学习，实现实时尾流预测
3. **多场耦合**：考虑大气边界层、热效应等因素
4. **大规模应用**：扩展到大型海上风电场

---

## 八、参考文献

1. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks. *Journal of Computational Physics*, 378, 686-707.

2. Zhang, Y., & Zhao, Y. (2023). Wake field reconstruction based on physics-informed neural networks. *Energy*, 267, 126381.

3. Wang, L., et al. (2024). Dynamic wake field estimation using PINN with LiDAR measurements. *Renewable Energy*, 218, 119-131.

---

## 九、代码使用说明

### 运行演示程序

```bash
# 简化版演示（无需深度学习框架）
python demo.py

# PyTorch完整版（需安装PyTorch）
python pinn_pytorch.py

# TensorFlow版（需安装TensorFlow）
python pinn_framework.py
```

### 输出文件

- `wake_field_evolution.png`: 尾流场时空演化可视化
- `strategies_demonstration.png`: 三种改进策略对比可视化

---

**文档生成时间**: 2026-05-23

**项目路径**: D:\project\dumate\pinn_wake_prediction\


[DuMate AI生成]