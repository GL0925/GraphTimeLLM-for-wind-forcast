# WindForcast - Wind Speed Prediction

English | [中文](README_cn.md)

A wind speed prediction project based on multi-station wind farm data, supporting various SOTA time series prediction models, including the self-developed GraphTimeLLM series. This project uses the real-world [SDWPF dataset](https://arxiv.org/abs/2208.04360) from KDD Cup 2022.

> **Dataset Citation**: Zhou, J., Lu, X., Xiao, Y., Su, J., Lyu, J., Ma, Y., & Dou, D. (2022). SDWPF: A Dataset for Spatial Dynamic Wind Power Forecasting Challenge at KDD Cup 2022. *arXiv preprint arXiv:2208.04360*.

## Features

- 🚀 **Multi-Model Comparison**: Integrates 13 mainstream time series prediction models, covering linear, Transformer, LLM-based, and CNN approaches
- 🌐 **Multi-Station Joint Modeling**: Self-developed GraphTimeLLM series supporting spatial graph modeling and inter-station interaction
- ⚡ **Unified Training Framework**: Supports DDP distributed training, AMP mixed precision, early stopping, learning rate scheduling, etc.
- 📊 **Complete Experiment Management**: Auto-saves checkpoints, loss curves, and experiment records

## Quick Start

### 1. 🛠️ Environment Setup

```bash
# Install dependencies
pip install torch numpy pandas scikit-learn matplotlib tqdm
```

### 2. 📦 Download Pretrained Models

```bash
# Download GPT-2 pretrained weights (for GPT4TS/TimeLLM/LLMTime and other LLM-based models)
python utils/download_llm.py
```

### 3. 📁 Data Preparation

```bash
# Preprocess raw CSV data to generate wind_data_clean.npz
python utils/preprocess_csv_to_npz.py
```

### 4. 🏋️ Training

First, set the model to train in `config.py`:

```python
ACTIVE_MODEL = "GPT4TS"  # Change to your target model
```

Then run training:

```bash
# For standard models (DLinear, GPT4TS, TimeLLM, etc.)
bash run.sh

# For joint station prediction models (GraphTimeLLM series)
bash run.sh --joint
```

### 5. 🔍 Inference & Evaluation

```bash
# For standard models (DLinear, GPT4TS, TimeLLM, etc.)
python inference.py --model DLinear

# For joint station prediction models (GraphTimeLLM series)
python inference_joint.py --model GraphTimeLLMv3
```

Results are saved to:
- `checkpoints/`: Model weights
- `inference_plots/`: Visualization charts
- `实验结果.json`: Experiment records

## 🧩 Model Zoo

| Name | Paper | Status | Venue |
| --- | --- | --- | --- |
| DLinear | Are Transformers Effective for Time Series Forecasting? | ✅ Implemented | AAAI 2023 |
| GPT4TS | One Fits All: Power General Time Series Analysis by Pretrained LM | ✅ Implemented | NeurIPS 2023 |
| TimeLLM | Time-LLM: Time Series Forecasting by Reprogramming Large Language Models | ✅ Implemented | ICLR 2024 |
| LLMTime | Large Language Models Are Zero-Shot Time Series Forecasters | ✅ Implemented | NeurIPS 2023 |
| iTransformer | iTransformer: Inverted Transformers Are Effective for Time Series Forecasting | ✅ Implemented | ICLR 2024 |
| TimeMixer | TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting | ✅ Implemented | ICLR 2024 |
| ModernTCN | ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis | ✅ Implemented | ICLR 2024 |
| OLinear | OLinear: A Linear Model for Time Series Forecasting in Orthogonally Transformed Domain | ✅ Implemented | NeurIPS 2025 |
| xLSTM-Mixer | Multivariate Time Series Forecasting by Mixing via Scalar Memories | ✅ Implemented | NeurIPS 2025 |
| FlowMixer | A Depth-Agnostic Neural Architecture for Interpretable Spatiotemporal Forecasting | ✅ Implemented | NeurIPS 2025 |
| GraphTimeLLMv1 | Self-developed: Baseline Graph Modeling + Temporal Decomposition | ✅ Implemented | - |
| GraphTimeLLMv2 | Self-developed: + Spatial Injection | ✅ Implemented | - |
| GraphTimeLLMv3 | Self-developed: + Attn-Graph Fusion | ✅ Implemented | - |

## 📈 Experimental Results

### Main Metrics Comparison

| Model | RMSE↓ | MAE↓ | Params | Notes |
| --- | --- | --- | --- | --- |
| **GraphTimeLLMv3** | **2.0534** | **1.4202** | 22.3M | Self-developed SOTA |
| GraphTimeLLMv2 | 2.1069 | 1.4458 | 22.2M | + Spatial Injection |
| GraphTimeLLMv1 | 2.1157 | 1.4511 | 60.8M | Baseline |
| DLinear | 2.0918 | 1.4391 | 4.7K | Linear baseline |
| TimeLLM | 2.1119 | 1.4712 | 132.3M | LLM-based |
| TimeMixer | 2.1280 | 1.4909 | 113.5K | Multiscale mixing |
| OLinear | 2.1220 | 1.4602 | 48.0K | Orthogonal transform |
| iTransformer | 2.1371 | 1.4701 | 74.8K | Variable inversion |
| xLSTM-Mixer | 2.1278 | 1.4862 | 286.7K | Backbone only |
| ModernTCN | 2.1344 | 1.4623 | 22.8K | Pure convolution |
| FlowMixer | 2.1360 | 1.4630 | 11.5K | Interpretable spatiotemporal |
| GPT4TS | 2.1907 | 1.5524 | 82.2M | Frozen LLM |
| LLMTime | 2.2761 | 1.6440 | 83.4M | Numerical serialization |

### 🔬 Ablation Studies

#### Feature Selection Ablation (GraphTimeLLMv1)

| Feature Combination | MAE | RMSE |
| --- | --- | --- |
| Wspd | 1.4578 | 2.1209 |
| Wspd + Patv | 1.4592 | 2.1192 |
| **Wspd + Patv + Pab1** | **1.4511** | **2.1157** |
| Wspd + Pab1 + Patv + Prtv | 1.4820 | 2.1043 |
| Wspd + Pab1 + Patv + Prtv + Itmp | 1.4925 | 2.1193 |
| All features | 1.5008 | 2.1354 |

#### Model Evolution Ablation

| Version | Configuration | MAE | RMSE |
| --- | --- | --- | --- |
| v1 | Baseline | 1.4511 | 2.1157 |
| v2 | + Spatial Injection | 1.4458 | 2.1069 |
| **v3** | **+ Spatial Injection + Attn-Graph Fusion** | **1.4202** | **2.0534** |
| v3 w/o dec | Without decomposition module | 1.4326 | 2.0661 |

#### Feature Correlation with Wind Speed

| Feature | Pearson r | Strength |
| --- | --- | --- |
| Patv | +0.7968 | ⭐⭐⭐ Strong positive |
| Pab1/Pab2/Pab3 | -0.3977 | ⭐⭐ Moderate negative |
| Prtv | +0.2086 | ⭐ Weak positive |
| Itmp | +0.1481 | Weak positive |
| Etmp | +0.1215 | Weak positive |
| Ndir | -0.0557 | Negligible |
| Wdir | -0.0183 | Negligible |

## 📂 Project Structure

```
windforcast/
├── config.py              # Unified configuration file
├── train.py               # Training script for standard models
├── train_joint.py         # Training script for joint station prediction models
├── inference.py           # Inference script
├── inference_joint.py     # Inference script for joint station prediction models
├── run.sh                 # DDP launch script
├── model/                 # Model implementations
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
├── utils/                 # Utility modules
│   ├── dataset.py         # Dataset loading and preprocessing
│   └── preprocess_csv_to_npz.py
├── data/                  # Data directory
├── pretrained/            # Pretrained models
│   └── gpt2/
├── checkpoints/           # Training checkpoints
├── training_logs/         # Training logs
└── inference_plots/       # Inference visualizations
```

## ⚙️ Configuration

Main configuration is in `config.py`:

```python
# Data configuration
DATA_CONFIG = {
    "seq_length": 96,       # Input sequence length (960 minutes)
    "pred_length": 24,      # Prediction length (240 minutes)
    "num_stations": 64,     # Number of stations
    "split_mode": "weekly", # Split by cycle
}

# Feature configuration
FEATURE_NAMES = ['Wspd', 'Patv', 'Pab1']  # Wind speed, active power, blade pitch

# Model switching
ACTIVE_MODEL = "GraphTimeLLMv3"
```

## 📚 References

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
