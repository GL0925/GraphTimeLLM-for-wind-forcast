# WindForcast - 风速预测项目

[English](README.md) | 中文

基于多站点风电场数据的风速预测项目，支持多种 SOTA 时序预测模型，包括自研 GraphTimeLLM 系列模型。本项目使用真实公开的 [SDWPF 数据集](https://arxiv.org/abs/2208.04360)（KDD Cup 2022）。

> **数据集引用**: Zhou, J., Lu, X., Xiao, Y., Su, J., Lyu, J., Ma, Y., & Dou, D. (2022). SDWPF: A Dataset for Spatial Dynamic Wind Power Forecasting Challenge at KDD Cup 2022. *arXiv preprint arXiv:2208.04360*.

## 项目特点

- 🚀 **多模型对比**：集成 13 种主流时序预测模型，覆盖线性、Transformer、LLM-based、CNN 等方向
- 🌐 **多站点联合建模**：自研 GraphTimeLLM 系列，支持空间图建模与站点间交互
- ⚡ **统一训练框架**：支持 DDP 分布式训练、AMP 混合精度、早停、学习率调度等
- 📊 **完整实验管理**：自动保存 checkpoint、loss 曲线、实验结果记录

## 快速开始

### 1. 🛠️ 环境准备

```bash
# 安装依赖
pip install torch numpy pandas scikit-learn matplotlib tqdm
```

### 2. 📦 下载预训练模型

```bash
# 下载 GPT-2 预训练权重（用于 GPT4TS/TimeLLM/LLMTime 等 LLM-based 模型）
python utils/download_llm.py
```

### 3. 📁 数据准备

```bash
# 预处理原始 CSV 数据，生成 wind_data_clean.npz
python utils/preprocess_csv_to_npz.py
```

### 4. 🏋️ 训练模型

首先在 `config.py` 中设置要训练的模型：

```python
ACTIVE_MODEL = "GPT4TS"  # 改成你需要的模型
```

然后运行训练：

```bash
# 普通模型（DLinear、GPT4TS、TimeLLM 等）
bash run.sh

# 站点联合预测模型（GraphTimeLLM 系列）
bash run.sh --joint
```

### 5. 🔍 推理与评估

```bash
# 普通模型（DLinear、GPT4TS、TimeLLM 等）
python inference.py --model DLinear

# 站点联合预测模型（GraphTimeLLM 系列）
python inference_joint.py --model GraphTimeLLMv3
```

推理结果保存在：
- `checkpoints/`：模型权重
- `inference_plots/`：可视化图表
- `实验结果.json`：实验记录

## 🧩 模型清单

| 简称 | 论文名 | 状态 | 来源 |
| --- | --- | --- | --- |
| DLinear | Are Transformers Effective for Time Series Forecasting? | ✅ 已实现 | AAAI 2023 |
| GPT4TS | One Fits All: Power General Time Series Analysis by Pretrained LM | ✅ 已实现 | NeurIPS 2023 |
| TimeLLM | Time-LLM: Time Series Forecasting by Reprogramming Large Language Models | ✅ 已实现 | ICLR 2024 |
| LLMTime | Large Language Models Are Zero-Shot Time Series Forecasters | ✅ 已实现 | NeurIPS 2023 |
| iTransformer | iTransformer: Inverted Transformers Are Effective for Time Series Forecasting | ✅ 已实现 | ICLR 2024 |
| TimeMixer | TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting | ✅ 已实现 | ICLR 2024 |
| ModernTCN | ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis | ✅ 已实现 | ICLR 2024 |
| OLinear | OLinear: A Linear Model for Time Series Forecasting in Orthogonally Transformed Domain | ✅ 已实现 | NeurIPS 2025 |
| xLSTM-Mixer | Multivariate Time Series Forecasting by Mixing via Scalar Memories | ✅ 已实现 | NeurIPS 2025 |
| FlowMixer | A Depth-Agnostic Neural Architecture for Interpretable Spatiotemporal Forecasting | ✅ 已实现 | NeurIPS 2025 |
| GraphTimeLLMv1 | 自研：基线图建模 + 时序分解 | ✅ 已实现 | - |
| GraphTimeLLMv2 | 自研：+ 空间注入 (Spatial Injection) | ✅ 已实现 | - |
| GraphTimeLLMv3 | 自研：+ 空间融合 (Attn-Graph Fusion) | ✅ 已实现 | - |

## 📈 实验结果

### 主要指标对比

| 模型 | RMSE↓ | MAE↓ | 参数量 | 备注 |
| --- | --- | --- | --- | --- |
| **GraphTimeLLMv3** | **2.0534** | **1.4202** | 22.3M | 自研 SOTA |
| GraphTimeLLMv2 | 2.1069 | 1.4458 | 22.2M | + 空间注入 |
| GraphTimeLLMv1 | 2.1157 | 1.4511 | 60.8M | 基线 |
| DLinear | 2.0918 | 1.4391 | 4.7K | 纯线性基线 |
| TimeLLM | 2.1119 | 1.4712 | 132.3M | LLM-based |
| TimeMixer | 2.1280 | 1.4909 | 113.5K | 多尺度混合 |
| OLinear | 2.1220 | 1.4602 | 48.0K | 正交变换 |
| iTransformer | 2.1371 | 1.4701 | 74.8K | 变量反转 |
| xLSTM-Mixer | 2.1278 | 1.4862 | 286.7K | 纯 backbone |
| ModernTCN | 2.1344 | 1.4623 | 22.8K | 纯卷积 |
| FlowMixer | 2.1360 | 1.4630 | 11.5K | 可解释时空 |
| GPT4TS | 2.1907 | 1.5524 | 82.2M | 冻结 LLM |
| LLMTime | 2.2761 | 1.6440 | 83.4M | 数值序列化 |

### 🔬 消融实验

#### 特征选择消融（GraphTimeLLMv1）

| 特征组合 | MAE | RMSE |
| --- | --- | --- |
| Wspd | 1.4578 | 2.1209 |
| Wspd + Patv | 1.4592 | 2.1192 |
| **Wspd + Patv + Pab1** | **1.4511** | **2.1157** |
| Wspd + Pab1 + Patv + Prtv | 1.4820 | 2.1043 |
| Wspd + Pab1 + Patv + Prtv + Itmp | 1.4925 | 2.1193 |
| 全特征 | 1.5008 | 2.1354 |

#### 模型演进消融

| 版本 | 配置 | MAE | RMSE |
| --- | --- | --- | --- |
| v1 | 基线 | 1.4511 | 2.1157 |
| v2 | + 空间注入 | 1.4458 | 2.1069 |
| **v3** | **+ 空间注入 + 空间融合** | **1.4202** | **2.0534** |
| v3 w/o dec | 去除分解模块 | 1.4326 | 2.0661 |

#### 特征与风速相关性

| 特征 | 皮尔逊相关系数 r | 强度 |
| --- | --- | --- |
| Patv | +0.7968 | ⭐⭐⭐ 强正相关 |
| Pab1/Pab2/Pab3 | -0.3977 | ⭐⭐ 中等负相关 |
| Prtv | +0.2086 | ⭐ 弱正相关 |
| Itmp | +0.1481 | 弱正相关 |
| Etmp | +0.1215 | 弱正相关 |
| Ndir | -0.0557 | 几乎无关 |
| Wdir | -0.0183 | 几乎无关 |

## 📂 项目结构

```
windforcast/
├── config.py              # 统一配置文件
├── train.py               # 普通模型训练脚本
├── train_joint.py         # 站点联合预测模型训练脚本
├── inference.py           # 推理脚本
├── inference_joint.py     # 站点联合预测模型推理脚本
├── run.sh                 # DDP 启动脚本
├── model/                 # 模型实现
│   ├── DLinear.py
│   ├── GPT4TS.py
│   ├── TimeLLM.py
│   ├── LLMTime.py
│   ├── TimeMixer.py
│   ├── iTransformer.py
│   ├── ModernTCN.py
│   ├── OLinear.py
│   ├── xLSTM_Mixer.py
│   ├── FlowMixer.py
│   ├── GraphTimeLLMv1.py
│   ├── GraphTimeLLMv2.py
│   └── GraphTimeLLMv3.py
├── utils/                 # 工具模块
│   ├── dataset.py         # 数据集加载与预处理
│   └── preprocess_csv_to_npz.py
├── data/                  # 数据目录
├── pretrained/            # 预训练模型
│   └── gpt2/
├── checkpoints/           # 训练 checkpoint
├── training_logs/         # 训练日志
└── inference_plots/       # 推理可视化
```

## ⚙️ 配置说明

主要配置在 `config.py` 中：

```python
# 数据配置
DATA_CONFIG = {
    "seq_length": 96,       # 输入序列长度（960分钟）
    "pred_length": 24,      # 预测长度（240分钟）
    "num_stations": 64,     # 使用站点数
    "split_mode": "weekly", # 按周期切分
}

# 特征配置
FEATURE_NAMES = ['Wspd', 'Patv', 'Pab1']  # 风速、有功功率、桨叶角

# 模型切换
ACTIVE_MODEL = "GraphTimeLLMv3"
```

## 📚 参考文献

- [DLinear](https://ojs.aaai.org/index.php/AAAI/article/view/26317) - AAAI 2023
- [GPT4TS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/86c17de05579cde52025f9984e6e2ebb-Abstract-Conference.html) - NeurIPS 2023
- [TimeLLM](https://proceedings.iclr.cc/paper_files/paper/2024/hash/680b2a8135b9c71278a09cafb605869e-Abstract-Conference.html) - ICLR 2024
- [LLMTime](https://arxiv.org/abs/2310.07820) - NeurIPS 2023
- [iTransformer](https://proceedings.iclr.cc/paper_files/paper/2024/hash/2ea18fdc667e0ef2ad82b2b4d65147ad-Abstract-Conference.html) - ICLR 2024
- [TimeMixer](https://proceedings.iclr.cc/paper_files/paper/2024/hash/a7ac8a21e5a27e7ab31a5f42a0117bdb-Abstract-Conference.html) - ICLR 2024
- [ModernTCN](https://openreview.net/forum?id=vpJMJerXHU) - ICLR 2024
- [OLinear](https://proceedings.neurips.cc/paper_files/paper/2025/hash/571c7e164fb1ffbcf2f84a63784451ec-Abstract-Conference.html) - NeurIPS 2025
- [xLSTM-Mixer](https://proceedings.neurips.cc/paper_files/paper/2025/hash/09e38101e74a89129ccd0d0756ed36b3-Abstract-Conference.html) - NeurIPS 2025
- [FlowMixer](https://proceedings.neurips.cc/paper_files/paper/2025/hash/803485352e61e3ebf41221e4776c9fd4-Abstract-Conference.html) - NeurIPS 2025
