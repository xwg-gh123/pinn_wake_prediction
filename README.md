# PINN Wind Farm Wake Field Prediction

基于物理信息神经网络(PINN)的风电场尾流场预测框架

## 论文来源

Song, J., Wang, L., Xin, Z., & Wang, H. (2025). Wake field prediction of a wind farm based on a physics-informed neural network with different spatiotemporal prediction performance improvement strategies. *Theoretical and Applied Mechanics Letters*, 15, 100577.

## 核心内容

### 研究目标

基于LiDAR稀疏测量数据，构建PINN框架实现风电场动态尾流场的准确高效预测。

### 主要创新

提出三种性能改进策略：

1. **余弦退火算法 (Cosine Annealing)**
   - 动态调整学习率
   - 公式：`lr(t) = η_min + (η_max - η_min) · (1 + cos(πt/T_max)) / 2`
   - 避免陷入局部最优

2. **损失函数动态权重 (Dynamic Weight)**
   - 根据各损失项梯度自适应调整权重
   - 平衡LiDAR数据、NS方程、ADM三者的贡献

3. **逐步训练策略 (Step-by-Step Training)**
   - 按时间窗口分阶段训练
   - 显著减少总训练时间

### 研究方法

#### 1. 神经网络架构

```
输入: [x, y, t] (时空坐标)
  ↓
隐藏层: 5层 × 90神经元
激活函数: tanh
  ↓
输出: [u, v, p] (风速分量和压力)
```

#### 2. 损失函数

```
L = w1·L_LiDAR + w2·L_NS + w3·L_ADM
```

- **L_LiDAR**: LiDAR测量数据损失
  - 视线风速投影: `u_los = u·cos(θ) - v·sin(θ)`
  - 均方误差

- **L_NS**: Navier-Stokes方程残差
  - 动量方程: `∂u/∂t + u·∂u/∂x + v·∂u/∂y + (1/ρ)·∂p/∂x - ν·∇²u = 0`
  - 连续性方程: `∂u/∂x + ∂v/∂y = 0`

- **L_ADM**: 致动盘模型损失
  - 体积力: `f = -C_T·ρ·u²/(2ε²πΔx)·exp(-r²/ε²)`
  - 模拟风机对风场的影响

#### 3. 物理参数

| 参数 | 值 | 说明 |
|------|-----|------|
| ρ | 1.225 kg/m³ | 空气密度 |
| ν | 1.5×10⁻⁵ m²/s | 运动粘度 |
| D | 126.4 m | 转子直径 |
| C_T | 0.8 | 推力系数 |

#### 4. 风电场配置

- 风机型号: NREL 5MW
- 风机数量: 6台
- 布局: 流向间距5D，展向间距3D
- 计算域: 2610m × 1100m × 300m

#### 5. LiDAR参数

- 测量范围: 550m
- 测点间距: 30m
- 扫描速度: 3.5°/s
- 方位角范围: 42°
- 扫描周期: 13s

## 代码结构

```
pinn_wake_prediction/
├── pinn_framework.py      # 基础PINN框架
├── enhanced_pinn.py       # 增强版PINN(含三种改进策略)
├── README.md              # 本文档
└── requirements.txt       # 依赖包
```

## 安装依赖

```bash
pip install numpy tensorflow matplotlib
```

## 使用方法

### 1. 基础PINN训练

```python
from pinn_framework import PINNWakePrediction, generate_synthetic_lidar_data

# 初始化PINN
pinn = PINNWakePrediction(
    hidden_layers=5,
    neurons_per_layer=90,
    learning_rate=0.001
)
pinn.build_network()

# 生成训练数据
data = generate_synthetic_lidar_data(n_points=500)

# 训练
losses = pinn.train(train_data, epochs=10000)

# 预测
u, v, p = pinn.predict(coords)
```

### 2. 使用余弦退火学习率

```python
from enhanced_pinn import EnhancedPINN, CosineAnnealingScheduler

pinn = EnhancedPINN()

# 创建余弦退火调度器
lr_schedule = CosineAnnealingScheduler(
    initial_lr=0.001,
    T_max=10000,
    eta_min=1e-6
)

pinn.optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
```

### 3. 使用动态权重调整

```python
from enhanced_pinn import DynamicWeightAdjuster

weight_adjuster = DynamicWeightAdjuster(
    initial_weights=(1.0, 1.0, 1.0),
    update_freq=100,
    alpha=0.9,
    method='gradient'
)

# 在训练循环中更新权重
for epoch in range(epochs):
    # ... 计算损失 ...
    w1, w2, w3 = weight_adjuster.update(epoch, L_lidar, L_ns, L_adm)
    pinn.w1, pinn.w2, pinn.w3 = w1, w2, w3
```

### 4. 使用逐步训练策略

```python
from enhanced_pinn import StepByStepTrainer

# 定义时间窗口
time_windows = [(401, 500), (500, 600), (600, 700)]

trainer = StepByStepTrainer(
    pinn=pinn,
    time_windows=time_windows,
    epochs_per_window=2000
)

# 执行训练
history = trainer.train(data_generator, verbose=100)
```

### 5. 运行对比实验

```python
from enhanced_pinn import run_comparison_study

results = run_comparison_study()
```

## 预期结果

根据论文，三种改进策略的效果：

| 策略 | 精度提升 | 时间节省 |
|------|----------|----------|
| 余弦退火 | 15-25% | - |
| 动态权重 | 20-30% | - |
| 逐步训练 | 保持精度 | 40-60% |
| 组合策略 | 30-40% | 40-60% |

## 关键技术点

### 自动微分

使用TensorFlow的自动微分计算空间和时间导数：

```python
with tf.GradientTape(persistent=True) as tape:
    tape.watch(coords)
    outputs = model(coords)
    u = outputs[:, 0]
    
# 一阶导数
u_x = tape.gradient(u, coords)[:, 0]

# 二阶导数
u_xx = tape.gradient(u_x, coords)[:, 0]
```

### 物理约束嵌入

将Navier-Stokes方程作为软约束嵌入损失函数：

```python
def ns_residuals(coords):
    # 计算导数
    u, v, p, u_x, u_y, u_t, ... = compute_derivatives(coords)
    
    # NS方程残差
    e_u = u_t + u*u_x + v*u_y + (1/rho)*p_x - nu*(u_xx + u_yy)
    e_v = v_t + u*v_x + v*v_y + (1/rho)*p_y - nu*(v_xx + v_yy)
    e_div = u_x + v_y
    
    return e_u, e_v, e_div
```

### 致动盘模型

使用高斯核平滑的体积力模拟风机：

```python
def compute_turbine_force(x, y, x_t, y_t, u_in, C_T):
    r_sq = (x - x_t)**2 + (y - y_t)**2
    
    f = -C_T * rho * u_in**2 / (2*epsilon**2*pi*delta_x) * \
        exp(-r_sq / epsilon**2)
    
    return f * cos(gamma), f * sin(gamma)
```

## 文献引用

如果您使用本代码，请引用：

```bibtex
@article{song2025wake,
  title={Wake field prediction of a wind farm based on a physics-informed neural network with different spatiotemporal prediction performance improvement strategies},
  author={Song, Junyong and Wang, Lei and Xin, Zhiqiang and Wang, Hao},
  journal={Theoretical and Applied Mechanics Letters},
  volume={15},
  pages={100577},
  year={2025},
  publisher={Elsevier}
}
```

## 许可证

本代码仅供学术研究使用。


[DuMate AI生成]