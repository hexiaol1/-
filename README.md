[说明书.md](https://github.com/user-attachments/files/29672355/default.md)
# 常压区页岩气产能预测系统 使用说明书

> **版本**: v1.0 | **更新日期**: 2026年7月 | **适用平台**: Windows / Linux / macOS

---

## 目录

- [1. 程序概述](#1-程序概述)
- [2. 系统环境与安装](#2-系统环境与安装)
- [3. 数据需求与格式](#3-数据需求与格式)
- [4. 快速上手](#4-快速上手)
- [5. 详细操作指南](#5-详细操作指南)
- [6. 模型原理](#6-模型原理)
- [7. 常压区页岩气特点与预测要点](#7-常压区页岩气特点与预测要点)
- [8. 结果解读](#8-结果解读)
- [9. 常见问题与注意事项](#9-常见问题与注意事项)
- [10. 参考文献](#10-参考文献)

---

## 1. 程序概述

### 1.1 开发背景

页岩气作为重要的非常规天然气资源，其产能预测是开发方案编制的核心环节。常压区页岩气藏（压力系数 0.9~1.2）与超压区页岩气藏相比，具有**初始产量较低、递减更快、吸附气贡献更大**等特点，对产能预测方法提出了更高的要求。

本程序专门针对常压区页岩气藏开发，集成了多种国际主流的递减分析方法和物质平衡模型，提供从数据加载、物性计算、模型拟合、产能预测到可视化的一站式解决方案。

### 1.2 主要功能

| 功能模块 | 说明 |
|---------|------|
| **数据管理** | 支持 CSV/Excel 格式生产数据加载、异常值自动剔除、时间范围筛选 |
| **天然气物性计算** | Z 因子、粘度、体积系数、压缩系数、拟压力 (含非烃组分校正) |
| **Arps 递减模型** | 指数 (b=0)、双曲 (0<b<1)、调和 (b=1) 三种递减模式 |
| **Duong 模型** | 专为页岩气设计的递减模型 (2011)，适用于非常规储层 |
| **SEPD 模型** | 扩展指数递减模型 (Valko & Lee, 2010) |
| **物质平衡分析** | p/Z 法求 OGIP，考虑自由气膨胀 + 吸附气解吸 + 孔隙压缩性 |
| **产能预测** | 基于最优模型外推 1~30 年产量，估算 EUR |
| **经济极限分析** | 基于最小经济产量确定可采年限 |
| **可视化** | 生产历史、拟合对比、预测曲线、模型对比、Duong 诊断图等 8 种专业图件 |

### 1.3 应用限制

- ✅ **适用对象**: 页岩气井、致密气井等非常规气藏
- ✅ **适用阶段**: 已具备 6 个月以上生产数据的井
- ⚠️ **注意**: 本程序基于单井递减分析，不适用于多井干扰严重的情况
- ⚠️ **注意**: 对于早期生产数据（<3 个月），预测结果不确定性较大

---

## 2. 系统环境与安装

### 2.1 运行环境

| 项目 | 要求 |
|------|------|
| **Python** | ≥ 3.8 |
| **操作系统** | Windows 10+/Linux/macOS |
| **内存** | ≥ 2 GB (推荐 4 GB) |
| **磁盘空间** | ≥ 100 MB |

### 2.2 依赖包

程序依赖以下 Python 包（详见 `requirements.txt`）：

```
numpy>=1.20.0     # 数值计算
pandas>=1.3.0     # 数据处理
scipy>=1.7.0      # 曲线拟合、特殊函数
matplotlib>=3.4.0 # 绘图
openpyxl>=3.0.0   # Excel 支持
```

### 2.3 安装步骤

**第一步：确认 Python 环境**

```bash
python --version
# 应显示: Python 3.8.x 或更高
```

**第二步：安装依赖包**

在程序目录下执行：

```bash
pip install -r requirements.txt
```

如遇网络问题，可使用国内镜像：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**第三步：验证安装**

```bash
python main.py --quick
```

如无报错并能正常显示图表，即表示安装成功。

---

## 3. 数据需求与格式

### 3.1 所需数据清单

#### 核心数据 (必需)

| 数据项 | 符号 | 单位 | 说明 |
|-------|------|------|------|
| **生产时间** | `time` | 天 | 从投产起算的生产天数 (≥1) |
| **产气量** | `rate` | 万方/天 或 m³/d | 日产气量，推荐使用稳定产量 |

#### 建议数据 (推荐)

| 数据项 | 符号 | 单位 | 说明 |
|-------|------|------|------|
| **累计产气量** | `cum_prod` | 万方 或 m³ | 如缺失，程序会自动累计 |
| **井口压力** | `pressure` | MPa | 套压或油压，用于物质平衡分析 |
| **井底流压** | `pressure_bhp` | MPa | BHP，可选 |

#### 储层参数 (用于物质平衡分析)

| 参数 | 符号 | 单位 | 常压区典型范围 |
|------|------|------|---------------|
| 孔隙度 | `phi` | 小数 | 0.03 ~ 0.08 |
| 含水饱和度 | `Sw` | 小数 | 0.20 ~ 0.45 |
| 有效厚度 | `h` | m | 10 ~ 60 |
| 含气面积 | `A` | km² | 按井控面积估算 |
| 岩石密度 | `rho_b` | g/cm³ | 2.4 ~ 2.6 |
| 孔隙压缩系数 | `cf` | MPa⁻¹ | (3~6)×10⁻⁴ |
| Langmuir 体积 | `VL` | m³/ton | 1.0 ~ 3.5 |
| Langmuir 压力 | `pL` | MPa | 3 ~ 8 |
| 天然气相对密度 | `gamma_g` | — | 0.55 ~ 0.72 |
| 储层温度 | `T` | K | 340 ~ 380 |
| 原始地层压力 | `p_i` | MPa | 20 ~ 35 |

### 3.2 数据文件格式

#### CSV 格式 (推荐)

```csv
time,rate,cum_prod,pressure
1,7.82,7.82,27.85
30,6.14,202.35,26.74
60,5.08,361.50,25.92
...
```

#### Excel 格式

支持 `.xlsx` / `.xls`，列名要求同上。

#### 列名映射 (中英文均可)

程序会自动识别以下常用的列名变体：

| 标准名 | 可接受的别名 |
|-------|-------------|
| `time` | t, 时间, 生产时间, days, 天数 |
| `rate` | q, 产量, 产气量, 日产量, gas_rate, 日产气量 |
| `cum_prod` | gp, 累积产量, 累计产量, cum_production, cumulative_gas |
| `pressure` | p, 套压, 井口压力 |
| `pressure_bhp` | pwf, 流压, 井底流压 |

### 3.3 数据质量要求

1. **时间单调递增** — 程序会自动排序
2. **产气量 > 0** — 零或负值会被视为异常
3. **最少数据量** — 建议 ≥ 6 个数据点（至少 3 个月以上生产数据）
4. **压力数据** — 仅当需要进行物质平衡分析时需要
5. **异常处理** — 程序内置 Z-score 异常检测（默认阈值 3），可自动剔除异常点

### 3.4 示例数据

程序内置了基于四川盆地长宁-威远区块典型常压页岩气井特征生成的示例数据，包含 5 年（60 个月）的生产数据。使用 `--quick` 模式即可直接体验。

如需生成示例数据文件，可运行：

```bash
python main.py --save-example --example-output example_data.csv
```

---

## 4. 快速上手

### 4.1 快速模式（无需数据，直接体验）

```bash
python main.py --quick
```

使用内置示例数据一键运行，自动完成：
1. 数据加载 → 2. 储层参数设置 → 3. 五种模型拟合 → 4. 最优模型选择 → 5. 20 年产能预测 → 6. 四张专业图件展示

适合首次使用、快速了解程序功能。

### 4.2 使用自己的数据

准备符合格式要求的数据文件（CSV 或 Excel），然后运行：

```bash
python main.py --data 你的数据文件.csv
```

程序将进入交互式模式，自动完成全部分析流程并弹出图表。

### 4.3 命令行参数速查

| 参数 | 缩写 | 说明 |
|------|------|------|
| `--data FILE` | `-d` | 指定数据文件路径 |
| `--quick` | `-q` | 快速演示模式 |
| `--batch` | `-b` | 批处理模式 (静默运行) |
| `--output FILE` | `-o` | 输出文件路径 |
| `--save-example` | — | 生成示例数据文件 |
| `--example-output PATH` | — | 示例数据输出路径 |

### 4.4 运行示例

```bash
# 使用示例数据的交互式模式（最常用）
python main.py

# 使用自己的数据
python main.py --data well_A_production.csv

# 批处理模式，输出报告
python main.py --batch --data data.csv --output report.pdf

# 快速体验
python main.py --quick
```

---

## 5. 详细操作指南

### 5.1 交互式模式工作流

```
┌────────────────────────────────────────────────────────────┐
│  1. 加载数据                                               │
│     ├── 自动识别中英文列名                                  │
│     ├── 异常值检测与剔除                                    │
│     └── 生成数据概览信息                                    │
├────────────────────────────────────────────────────────────┤
│  2. 设置储层参数                                           │
│     ├── 基本参数 (phi, Sw, h, A, etc.)                     │
│     ├── 物性参数 (gamma_g, T)                              │
│     └── 吸附参数 (VL, pL)                                  │
├────────────────────────────────────────────────────────────┤
│  3. 递减模型拟合                                           │
│     ├── Arps 递减 (指数/双曲/调和)                          │
│     ├── Duong 模型                                         │
│     ├── SEPD 模型                                          │
│     └── 自动选择最优模型 (基于 AIC)                         │
├────────────────────────────────────────────────────────────┤
│  4. 产能预测                                               │
│     ├── 基于最优模型外推未来产量                            │
│     ├── 计算 EUR                                           │
│     └── 经济极限分析                                       │
├────────────────────────────────────────────────────────────┤
│  5. 物质平衡分析 (可选)                                    │
│     ├── 静态法 OGIP 估算                                   │
│     └── 动态 p/Z 法 OGIP 估算                              │
├────────────────────────────────────────────────────────────┤
│  6. 可视化与输出                                           │
│     ├── 8 种专业图件                                       │
│     ├── 控制台摘要                                         │
│     └── 可导出 PDF/PNG 报告                                │
└────────────────────────────────────────────────────────────┘
```

### 5.2 批处理模式

适合批量处理多口井的场景：

```bash
# 批量处理
for file in well_*.csv; do
    python main.py --batch --data "$file" --output "${file%.csv}_report.png"
done
```

批处理模式自动完成全部流程，并将 EUR 汇总保存为 CSV 文件。

### 5.3 Python API 调用

程序采用模块化设计，可在自己的 Python 代码中直接导入使用：

```python
from shale_gas_predictor import ShaleGasPredictor, GasProperties
from shale_gas_predictor import DeclineModels, MaterialBalance

# 1. 加载数据
predictor = ShaleGasPredictor(data_file='production.csv')

# 2. 设置储层参数
predictor.set_reservoir_params(
    phi=0.055, Sw=0.30, h=35.0, A=8.0,
    gamma_g=0.62, T=355, p_i=28.0
)

# 3. 拟合模型
predictor.fit_all_models()
best = predictor.fit_best_model()

# 4. 预测
predictor.predict_all(forecast_days=7300)  # 20年

# 5. 查看结果
summary = predictor.eur_summary()
print(summary)

# 6. 绘图
fig = predictor.plot_forecast('best')
plt.show()

# 7. 导出报告
predictor.generate_report('report.pdf')
```

### 5.4 单独使用天然气物性计算

```python
from shale_gas_predictor import GasProperties

gas = GasProperties(gamma_g=0.62)

# 计算 Z 因子
z = gas.z_factor(p=28.0, T=355)
print(f"Z 因子: {z:.4f}")

# 计算粘度
mu = gas.gas_viscosity(p=28.0, T=355)
print(f"气体粘度: {mu:.4f} mPa·s")

# 计算体积系数
bg = gas.gas_formation_volume_factor(p=28.0, T=355)
print(f"体积系数 Bg: {bg:.6f} m³/m³")

# 计算压缩系数
cg = gas.gas_compressibility(p=28.0, T=355)
print(f"压缩系数: {cg:.6f} MPa⁻¹")
```

### 5.5 单独使用递减模型

```python
from shale_gas_predictor import DeclineModels

# 准备数据
import numpy as np
t = np.array([1, 30, 60, 90, 120])
q = np.array([8.0, 6.5, 5.2, 4.3, 3.7])

# 拟合 Arps 双曲递减
result = DeclineModels.fit_arps(t, q, 'hyperbolic')
print(f"qi={result['params']['qi']:.2f}, "
      f"Di={result['params']['Di']:.4f}, "
      f"b={result['params']['b']:.3f}")

# 预测未来产量
q_pred = result['func'](np.array([180, 365]))
print(f"半年后产量: {q_pred[0]:.2f} 万方/天")
print(f"一年后产量: {q_pred[1]:.2f} 万方/天")
```

---

## 6. 模型原理

### 6.1 Arps 递减模型

Arps (1945) 递减模型是最经典的产量递减分析方法，其通用形式为：

$$q(t) = \frac{q_i}{(1 + b D_i t)^{1/b}}$$

其中：
- $q_i$ — 初始产量
- $D_i$ — 初始递减率
- $b$ — 递减指数

根据 $b$ 值的不同，分为三种类型：

| 类型 | b 值 | 公式 | 适用场景 |
|------|------|------|---------|
| **指数递减** | $b=0$ | $q = q_i e^{-D_i t}$ | 裂缝性气藏、边界控制流 |
| **双曲递减** | $0 < b < 1$ | $q = q_i / (1 + b D_i t)^{1/b}$ | **常规页岩气 (推荐)** |
| **调和递减** | $b=1$ | $q = q_i / (1 + D_i t)$ | 强水驱气藏 |

**⚠️ 注意事项**:
- 对于页岩气，$b$ 值常大于 1，但物理上 $b > 1$ 会导致 EUR 无限大
- 本程序将双曲递减的 b 限制在 [0.01, 0.99] 区间
- 常压区页岩气 b 值通常在 **0.5 ~ 0.85** 之间

### 6.2 Duong 模型 (2011)

Duong (2011) 针对页岩气等非常规储层的长期线性流特征，提出了专用的递减模型：

**速率-时间关系**：
$$q(t) = q_1 \cdot t^{-m} \cdot \exp\left[\frac{a}{1-m}(t^{1-m} - 1)\right]$$

**累计产量**：
$$G_p(t) = \frac{q_1}{a} \cdot \exp\left[\frac{a}{1-m}(t^{1-m} - 1)\right]$$

其中：
- $q_1$ — $t=1$ 时的产量
- $m$ — 双对数图 $q/G_p$ vs $t$ 的斜率（通常 0.7 ~ 1.2）
- $a$ — 截距参数

**诊断方法**:
1. 绘制 $\ln(q/G_p)$ vs $\ln(t)$ 关系图
2. 若呈线性关系，则适用 Duong 模型
3. 斜率为 $-m$，截距为 $\ln(a)$

**适用范围**: 长期线性流为主的页岩气井，特别是 SRV 区域较大、裂缝发育的井。

### 6.3 SEPD 模型 (Valko & Lee, 2010)

Stretched Exponential Production Decline (SEPD) 模型：

$$q(t) = q_i \cdot \exp\left[-\left(\frac{t}{\tau}\right)^n\right]$$

其中：
- $q_i$ — 初始产量
- $\tau$ — 特征时间常数（控制递减快慢）
- $n$ — 拉伸指数（$0 < n \leq 1$，控制曲线形态）

**累计产量**：
$$G_p(t) = \frac{q_i \tau}{n} \cdot \gamma\left(\frac{1}{n}, \left(\frac{t}{\tau}\right)^n\right)$$

式中 $\gamma$ 为下不完全 Gamma 函数。

**EUR (当 $t \to \infty$)**：
$$EUR = \frac{q_i \tau}{n} \cdot \Gamma\left(\frac{1}{n}\right)$$

**特点**:
- 适用于多重尺度流动的页岩气藏
- $n$ 越接近 0，递减越慢，长期产量越高
- $n$ 越接近 1，趋近于指数递减

### 6.4 物质平衡法

#### 常规气藏物质平衡方程

$$G_p B_g + W_p B_w = G(B_g - B_{gi}) + W_e B_w$$

对于纯气藏（无水侵），简化为：

$$G_p B_g = G(B_g - B_{gi})$$

即：

$$\frac{p}{Z} = \frac{p_i}{Z_i}\left(1 - \frac{G_p}{G}\right)$$

通过 $\frac{p}{Z}$ vs $G_p$ 线性回归，外推至 $\frac{p}{Z} = 0$ 得到 OGIP。

#### 页岩气物质平衡 (吸附气修正)


$$G_p = G_f \left(1 - \frac{B_{gi}}{B_g}\right) + G_a \cdot \frac{V_L p_i}{p_L + p_i} \cdot \left(1 - \frac{p}{p_i} \cdot \frac{p_L + p_i}{p_L + p}\right)$$

其中：
- $G_f$ — 自由气地质储量
- $G_a$ — 吸附气地质储量
- $V_L$ — Langmuir 体积
- $p_L$ — Langmuir 压力

本程序同时计算自由气 OGIP 和吸附气 OGIP，并考虑孔隙压缩性修正。

### 6.5 最优模型选择准则

程序使用 **AIC (Akaike Information Criterion)** 作为模型选择标准：

$$AIC = n \cdot \ln\left(\frac{RSS}{n}\right) + 2k$$

其中：
- $RSS = \sum(q_{obs} - q_{pred})^2$ — 残差平方和
- $n$ — 数据点数
- $k$ — 模型参数个数

**AIC 越小 → 模型越优** (兼顾拟合精度与模型复杂度)

### 6.6 经济极限分析

基于 Arps 递减模型，求解产量降至经济极限产量 $q_{limit}$ 所需的时间：

$$q(t_{limit}) = q_{limit}$$

然后计算对应的 EUR：

$$EUR_{limit} = \int_0^{t_{limit}} q(t) dt$$

经济极限产量通常取峰值产量的 3%~10%。

---

## 7. 常压区页岩气特点与预测要点

### 7.1 常压区页岩气藏特征

| 特征 | 常压区 | 超压区 (对比) |
|------|--------|--------------|
| **压力系数** | 0.9 ~ 1.2 | 1.3 ~ 2.0 |
| **初始产量** | 较低 (3~10 万方/天) | 较高 (10~30+ 万方/天) |
| **递减率** | 初期递减快 (年递减 40~60%) | 初期慢 (年递减 20~40%) |
| **吸附气占比** | 较高 (30~60%) | 较低 (10~30%) |
| **EUR** | 相对较低 | 相对较高 |
| **典型区块** | 长宁、威远部分区域、涪陵部分 | 涪陵焦石坝、蜀南部分 |

### 7.2 常压区产能预测要点

1. **优选 Duong 模型**: 常压区页岩气线性流特征明显，Duong 模型往往拟合效果优于经典 Arps
2. **重视吸附气贡献**: 吸附气占比高，需通过物质平衡法评估其对长期产量的贡献
3. **慎用高 b 值**: Arps 双曲递减中 b 值不宜过高（建议 < 0.85），否则 EUR 偏乐观
4. **数据质量**: 常压井产量低，产量波动相对更大，建议先进行异常值处理
5. **多模型交叉验证**: 不依赖单一模型，通过多种模型对比得出合理区间

### 7.3 常压页岩气预测参数参考范围

| 参数 | 参考范围 | 备注 |
|------|---------|------|
| 初始递减率 $D_i$ | 0.003 ~ 0.015 /天 | 初期较高，后逐渐降低 |
| Arps b 值 | 0.5 ~ 0.85 | 常压区中等偏高 |
| Duong m 值 | 0.8 ~ 1.2 | 反映裂缝复杂程度 |
| SEPD n 值 | 0.3 ~ 0.7 | 越小递减越慢 |
| 首年递减率 | 40% ~ 65% | 常压区典型值 |

---

## 8. 结果解读

### 8.1 输出图表说明

| 图表 | 内容 | 用途 |
|------|------|------|
| **图1: 生产历史曲线** | 日产气量 + 累计产气量 | 快速了解生产现状 |
| **图2: 递减模型拟合对比** | 各模型在历史数据上的拟合效果 | 评估各模型适用性 |
| **图3: 产能预测** | (a) 线性坐标预测, (b) 双对数预测, (c) 累计产量预测, (d) 年度产量 | 综合评估未来产能 |
| **图4: 模型 EUR 对比** | 各模型 EUR 柱状图 + RMSE | 对比不同模型结果 |
| **图5: Duong 诊断图** | ln(q/Gp) vs ln(t) | 判断 Duong 模型适用性 |

### 8.2 关键指标解读

**EUR (Estimated Ultimate Recovery)** — 最终可采储量
- 不同模型给出的 EUR 可能有差异
- 建议取中值或加权平均值作为基准
- 常压区单井 EUR 通常在 **0.3~1.5 亿方**

**RMSE — 拟合精度指标**
- 越小表示模型拟合历史数据越好
- 单位与产量单位相同（万方/天）

**AIC — 模型选择准则**
- 最低 AIC 对应最优模型
- 不同模型的 AIC 差值 > 2 才有显著差异

**OGIP — 原始地质储量**
- 物质平衡法估算的总含气量
- 自由气 + 吸附气之和
- 通常大于 EUR，采收率 = EUR / OGIP

### 8.3 EUR 可信度判断

| 生产数据时间 | 预测可信度 | 说明 |
|-------------|-----------|------|
| < 6 个月 | ⚠️ 较低 | 早期递减信息不足，建议每月更新 |
| 6 个月 ~ 2 年 | 中等 | 可识别主要递减趋势，但长期预测不确定性大 |
| 2 ~ 5 年 | 较高 | 已过早期递减阶段，预测相对可靠 |
| > 5 年 | 高 | 已进入边界控制流，预测稳定 |

### 8.4 输出示例

```
══════════════════════════════════════════════════════════════
      常压区页岩气产能预测结果摘要
══════════════════════════════════════════════════════════════

📊 生产数据概况:
   • 数据点数: 60
   • 生产时间: 1 ~ 1800 天 (4.9 年)
   • 最高日产: 7.82 万方/天
   • 当前日产: 0.63 万方/天
   • 累计产气: 3874.29 万方 (0.3874 亿方)

📈 递减模型拟合结果:
   • Arps 指数递减 (b=0)
     参数: qi=7.4682, Di=0.0037
     RMSE: 0.6542, AIC: -119.34
   • Arps 双曲递减 (b=0.643)
     参数: qi=7.4679, Di=0.0077, b=0.6432
     RMSE: 0.1146, AIC: -345.21
   • Arps 调和递减 (b=1)
     参数: qi=7.4669, Di=0.0167
     RMSE: 0.4342, AIC: -168.33
   • Duong 模型 (m=1.023, a=0.0845)
     参数: qi=7.2541, m=1.0231, a=0.0845
     RMSE: 0.1249, AIC: -339.68
   • SEPD (n=0.542, τ=856d)
     参数: qi=7.1684, tau=856.23, n=0.5421
     RMSE: 0.1181, AIC: -342.56

🔮 产能预测 (20年 EUR):
   • Arps 双曲递减: 9250.34 万方 (0.93 亿方)
   • Duong 模型: 9750.45 万方 (0.98 亿方)
   • SEPD: 9012.78 万方 (0.90 亿方)
```

---

## 9. 常见问题与注意事项

### 9.1 常见错误及解决方法

| 错误 | 原因 | 解决方法 |
|------|------|---------|
| `缺少必需列: time` | 数据文件中缺少时间列 | 检查列名，参考 3.2 节重命名 |
| `拟合失败` | 数据量不足或模型不适配 | 增加数据点，尝试其他模型 |
| `Z 因子计算不收敛` | 压力或温度超出范围 | 检查输入参数的合理性 |
| 图表中无中文显示 | 系统缺少中文字体 | 安装 SimHei 或 Microsoft YaHei 字体 |
| `p/Z 分析跳过` | 数据中无压力列 | 补充压力数据，或忽略此分析 |

### 9.2 重要注意事项

1. **数据频率**: 建议使用月均数据，避免单日产量波动带来的拟合偏差
2. **作业影响**: 关井、压裂等作业前后的产量异常应在拟合前剔除
3. **压力数据**: 如使用井口压力代替井底流压，需进行重力损失校正
4. **井控面积**: 多井开发时，A 的取值需考虑井网密度
5. **EUR 区间**: 建议给出 P10/P50/P90 三个区间，而非单一值
6. **参数敏感性**: 建议对 VL、pL、b 值做敏感性分析
7. **局限性**: 所有递减模型均假设工作制度不变，重大改变（如增压）后需重新拟合

### 9.3 精度提升建议

- **积累更多生产数据**: 6 个月以上的数据可显著提高预测精度
- **结合地质认识**: 根据裂缝发育程度和 SRV 范围选择最合适的模型
- **使用压力数据**: 如具备压力监测，物质平衡法可提供更可靠的 OGIP 估算
- **多井对比分析**: 同区块多口井的对比有助于识别异常井
- **定期更新**: 每新增 3~6 个月数据后重新拟合，更新预测

### 9.4 软件限制

- 本程序不模拟多相流动（气水同产）
- 不处理井间干扰和井网问题
- 不包含经济评价功能（可自行结合 EUR 和价格参数计算）
- 不包含地质建模功能

---

## 10. 参考文献

1. **Arps, J.J.** (1945). Analysis of decline curves. *Transactions of the AIME*, 160(01), 228-247.

2. **Duong, A.N.** (2011). Rate-decline analysis for fracture-dominated shale reservoirs. *SPE Reservoir Evaluation & Engineering*, 14(03), 377-387.

3. **Valkó, P.P. and Lee, W.J.** (2010). A better way to forecast production from unconventional gas wells. *SPE Annual Technical Conference and Exhibition*, SPE-134231-MS.

4. **Ilk, D., Rushing, J.A., Perego, A.D., and Blasingame, T.A.** (2008). Exponential vs. hyperbolic decline in tight gas sands: understanding the origin and implications for reserve estimates using Arps' decline curves. *SPE Annual Technical Conference and Exhibition*, SPE-116731-MS.

5. **Fetkovich, M.J.** (1980). Decline curve analysis using type curves. *Journal of Petroleum Technology*, 32(06), 1065-1077.

6. **Lee, W.J. and Wattenbarger, R.A.** (1996). Gas reservoir engineering. *SPE Textbook Series*, Vol. 5.

7. **Clarkson, C.R.** (2013). Production data analysis of unconventional gas wells: Review of theory and best practices. *International Journal of Coal Geology*, 109, 101-146.

8. **Dranchuk, P.M. and Abu-Kassem, J.H.** (1975). Calculation of Z-factors for natural gases using equations of state. *Journal of Canadian Petroleum Technology*, 14(03), 34-36.

9. **Sutton, R.P.** (1985). Compressibility factors for high-molecular-weight reservoir gases. *SPE Annual Technical Conference and Exhibition*, SPE-14265-MS.

10. **Wichert, E. and Aziz, K.** (1972). Calculate Z's for sour gases. *Hydrocarbon Processing*, 51(5), 119-122.

---

## 附录 A: 文件结构

```
shale_gas_prediction/
│
├── main.py                 # 主程序入口 (命令行接口)
├── shale_gas_predictor.py  # 核心模块 (所有功能实现)
├── requirements.txt        # Python 依赖包
├── example_data.csv        # 示例数据 (常压页岩气井)
├── 说明书.md               # 本说明书
│
└── output/                 # 输出目录 (自动创建)
    ├── report.pdf          # 综合报告
    └── eur_summary.csv     # EUR 汇总表
```

## 附录 B: 名词缩写

| 缩写 | 英文 | 中文 |
|------|------|------|
| AIC | Akaike Information Criterion | 赤池信息准则 |
| BHP | Bottom Hole Pressure | 井底流压 |
| EUR | Estimated Ultimate Recovery | 最终可采储量 |
| OGIP | Original Gas In Place | 原始地质储量 |
| RMSE | Root Mean Square Error | 均方根误差 |
| SEPD | Stretched Exponential Production Decline | 扩展指数递减 |
| SRV | Stimulated Reservoir Volume | 改造储层体积 |
| TOC | Total Organic Carbon | 总有机碳含量 |

---

> **免责声明**: 本程序提供的预测结果仅供参考，不构成工程决策的唯一依据。实际的产能评价应结合地质研究、数值模拟和开发动态综合判断。
