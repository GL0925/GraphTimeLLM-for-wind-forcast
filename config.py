#!/usr/bin/env python3
"""
风速预测项目 - 统一配置文件

所有超参数、路径、模型注册集中管理。
新增模型只需：
  1. 在 model/ 下新建模型文件
  2. 在 MODEL_REGISTRY 中注册工厂函数
  3. 修改 ACTIVE_MODEL 即可切换
"""

import os
import torch

# ==================== 离线模式配置 ====================
# 强制 transformers 只使用本地文件，不访问 HuggingFace Hub
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR = os.path.join(BASE_DIR, "training_logs")
LOSS_CURVE_DIR = os.path.join(BASE_DIR, "loss_curve")

# ==================== 设备配置 ====================
GPU_IDS = "2,3"                # 可见的 GPU 编号，逗号分隔
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_IDS
PARALLEL_MODE = "ddp"          # "ddp": DistributedDataParallel / "dp": DataParallel
MASTER_PORT = 11127   # torchrun 通信用端口，仅 ddp 模式使用
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================== 数据配置 ====================
DATA_CONFIG = {
    "data_file": os.path.join(BASE_DIR, "data", "wind_data_clean.npz"),
    "split_mode": "weekly",     # "weekly": 按星期切分 / "ratio": 按比例划分
    "train_ratio": 0.8,         # 仅 ratio 模式使用
    "random_seed": 42,
    "seq_length": 96,           # 输入序列长度（input_wind 的时间步数）
    "pred_length": 24,          # 预测序列长度（output_wind 的时间步数）
    "num_stations": 64,         # 风电站数量
    # Dataset 默认返回所有特征，模型通过 feature_names 参数选择使用哪些
    "cycle_length": 15,         # 周期长度（15 天）
    "test_days_per_cycle": 3,   # 每周期中用于测试的天数（后 3 天）
    "train_slide_step": 6,      # 训练集滑动步长（默认1，增大可减少冗余样本）
    "test_slide_step": 24,      # 测试集滑动步长（默认=pred_length，方便画图不重叠）
}
# ==================== 模型 ====================
ACTIVE_MODEL = "GraphTimeLLMv3"   # 当前使用的模型名称
# ["GPT4TS", "DLinear", "TimeLLM", "LLMTime", "TimeMixer", "iTransformer",
# ["ModernTCN", "OLinear", "xLSTM-Mixer", "FlowMixer"]
# ["GraphTimeLLMv1","GraphTimeLLMv2","GraphTimeLLMv3"]

# ==================== 特征配置 ====================
# FEATURE_NAMES = ['Wspd', 'Pab1', 'Patv', 'Prtv', 'Itmp', 'Etmp']
FEATURE_NAMES = ['Wspd', 'Patv' ,'Pab1']
# GraphTimeLLM / joint model 的固定站点顺序：索引 0-63 对应的真实 TurbID。
STATION_ID_ORDER = [
    75, 11, 133, 116, 69, 128, 115, 15, 90, 119, 98, 70, 74, 132, 78, 131,
    92, 47, 125, 117, 71, 94, 127, 91, 114, 77, 120, 124, 123, 16, 73, 100,
    134, 95, 99, 101, 62, 96, 5, 44, 84, 85, 42, 103, 39, 32, 76, 56, 12,
    88, 93, 87, 34, 51, 28, 130, 64, 52, 41, 72, 31, 45, 48, 86,
]


# ==================== 公共模型参数 ====================
# 这些参数是所有普通时序模型都会复用的，后面各个 builder 只补自己特有的参数即可。
FORECAST_COMMON_CONFIG = {
    "seq_len": DATA_CONFIG["seq_length"],
    "pred_len": DATA_CONFIG["pred_length"],
    "feature_names": FEATURE_NAMES,
}

# 这些参数是 GPT2 作为 backbone 时复用的公共参数。
GPT2_BACKBONE_CONFIG = {
    "llm_model_name": "GPT2",
    "llm_path": os.path.join(BASE_DIR, "pretrained", "gpt2"),
    "llm_layers": 6,
    "dropout": 0.15,
}

# ==================== 推理配置 ====================
INFERENCE_CONFIG = {
    "batch_size": 256,
    "model_name": ACTIVE_MODEL,
    "mode": "auto",              # auto / stationwise / joint
    "checkpoint_dir": CHECKPOINT_DIR,
    "checkpoint_name": "best.pth",
    "max_plot_steps": 336,           # 连续预测图最多绘制多少步（0=全部）
    "plot_samples": 5,              # 随机抽样绘制多少个样本对比图
    "plot_samples_seed": 42,        # 画样本图时使用的随机种子，保证不同模型抽到同一组样本
    "plot_station_indices": [0],    # 连续预测图绘制哪几个站点（多个则子图从上往下排列）
}
# ==================== 公共训练参数 ====================
# 这些参数对普通模型和未来的自研模型训练都通用。
TRAIN_COMMON_CONFIG = {
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "early_stop_patience": 15,
    "num_workers": 8,
    "grad_clip": 1.0,
    "use_amp": True,
    "find_unused_parameters": True,
    "feature_names": FEATURE_NAMES,
    # 学习率调度器
    "scheduler_type": "cosine",   # "plateau" / "cosine" / "exponential"
    # ReduceLROnPlateau 参数
    "scheduler_patience": 5,
    "scheduler_factor": 0.5,
    # CosineAnnealingLR 参数
    "cosine_T_max": 70,
    "cosine_eta_min": 1e-6,
    # ExponentialLR 参数
    "exponential_gamma": 0.95,
}



# ==================== 训练配置（普通模型） ====================
# 普通模型对应当前 train.py 的处理方式：
#   训练脚本把输入 [B, S, T, F] 按 S 维拆开，循环送入模型 [B, T, F]
#   这些模型本身不做站点联合建模，只做单站点时序预测
TRAIN_CONFIG = {
    "epochs": 200,
    "batch_size": 32,  # 基准 batch：单卡= n；DDP=每个进程 n（总batch=n × 进程数）；DP=总batch=n × 显卡数
    "batch_accum_steps": 1,     # batch 维梯度累计步数
    "station_accum_steps": 8,   # 站点维梯度累计步数（普通模型默认 1）
    **TRAIN_COMMON_CONFIG,
}

# ==================== 训练配置（站点级模型） ====================
# 这个配置专门给“自研模型的新训练脚本”用：
#   训练脚本一次性接收 [B, S, T, F]
#   模型内部自行处理 S 维（例如做图建模 / 空间交互 / 联合编码）
#   普通模型继续使用当前 train.py，它们不走这套配置
#   只对 batch 维做梯度累计；不对 S 维做累计，因为 S 维要参与空间建模
JOINT_TRAIN_CONFIG = {
    "epochs": 200,
    "batch_size": 32,           # micro-batch；新脚本里可按需覆盖
    "batch_accum_steps": 1,     # 只累计 b 维梯度
    **TRAIN_COMMON_CONFIG,
}

# ==================== 损失函数配置 ====================
LOSS_CONFIG = {
    "loss_type": "mse",   # "mse" / "mae" / "huber"
    "huber_delta": 1.0,
}


# ==================== 模型注册表 ====================
# 每个模型注册为一个工厂函数，返回 nn.Module 实例
# 模型接口约定：
#   forward(x: Tensor) -> prediction
#   普通模型 x: (B, T, F) 单站点多特征输入，F 按 TRAIN_CONFIG["feature_names"] 顺序 stack
#   普通模型 prediction: (B, pred_length)  预测结果（第一个特征的预测）
#   GraphTimeLLMv1 x: (B, S, T, F)
#   GraphTimeLLMv1 prediction: (B, S, pred_length)



def _build_gpt4ts():
    from model.GPT4TS import GPT4TS
    return GPT4TS(
        **FORECAST_COMMON_CONFIG,
        patch_size=16,
        stride=8,
        freeze=True,
        dropout=GPT2_BACKBONE_CONFIG["dropout"],
        llm_model_name=GPT2_BACKBONE_CONFIG["llm_model_name"],
        llm_path=GPT2_BACKBONE_CONFIG["llm_path"],
        llm_layers=GPT2_BACKBONE_CONFIG["llm_layers"],
    )

def _build_dlinear():
    from model.DLinear import DLinear
    num_features = len(TRAIN_CONFIG["feature_names"])
    return DLinear(
        seq_len=FORECAST_COMMON_CONFIG["seq_len"],
        pred_len=FORECAST_COMMON_CONFIG["pred_len"],
        individual=False,
        feature_size=num_features,  # 单站点多特征输入
        feature_names=FORECAST_COMMON_CONFIG["feature_names"],
        moving_avg=25,
    )

def _build_olinear():
    from model.OLinear import OLinear
    num_features = len(TRAIN_CONFIG["feature_names"])
    return OLinear(
        seq_len=FORECAST_COMMON_CONFIG["seq_len"],
        pred_len=FORECAST_COMMON_CONFIG["pred_len"],
        feature_size=num_features,
        feature_names=FORECAST_COMMON_CONFIG.get("feature_names"),
        d_model=64,
        d_ff=128,
        e_layers=2,
        dropout=0.1,
        embed_size=1,
        activation="gelu",
        q_chan_indep=False,
        q_mat_file="",
        q_out_mat_file="",
        Q_MAT_file="",
        Q_OUT_MAT_file="",
        root_path=BASE_DIR,
        temp_patch_len=16,
        temp_stride=8,
        CKA_flag=False,
        individual=False,
    )

def _build_timellm():
    from model.TimeLLM import TimeLLM
    return TimeLLM(
        **FORECAST_COMMON_CONFIG,
        d_model=32,
        d_ff=128,
        patch_len=16,
        stride=8,
        n_heads=8,
        num_source_tokens=1000,
        prompt_domain=True,
        description=f"Wind power dataset with {DATA_CONFIG['num_stations']} turbines, 10-minute intervals, predicting wind speed.",
        **GPT2_BACKBONE_CONFIG,
        gradient_checkpointing=False,
    )

def _build_llmtime():
    from model.LLMTime import LLMTime
    return LLMTime(
        **FORECAST_COMMON_CONFIG,
        num_bins=128,
        **GPT2_BACKBONE_CONFIG,
        gradient_checkpointing=False,
        llm_chunk_size=256,
    )

def _build_timemixer():
    from model.TimeMixer import TimeMixer
    return TimeMixer(
        **FORECAST_COMMON_CONFIG,
        d_model=32,
        d_ff=64,
        e_layers=3,
        down_sampling_layers=3,
        down_sampling_window=2,
        down_sampling_method="avg",
        moving_avg=25,
        dropout=0.1,
        use_norm=True,
        channel_independence=False,
    )

def _build_itransformer():
    from model.iTransformer import Model as ITransformer
    return ITransformer(
        **FORECAST_COMMON_CONFIG,
        d_model=64,
        d_ff=128,
        e_layers=2,
        factor=3,
        n_heads=8,
        dropout=0.1,
        embed="timeF",
        freq="h",
        use_norm=True,
        task_name="long_term_forecast",
        num_class=7,
    )

def _build_graph_timellm_v1():
    from model.GraphTimeLLMv1 import GraphTimeLLMv1
    return GraphTimeLLMv1(
        seq_len=DATA_CONFIG["seq_length"],
        pred_len=DATA_CONFIG["pred_length"],
        num_stations=DATA_CONFIG["num_stations"],
        feature_names=FEATURE_NAMES,
        d_model=64,
        d_ff=128,
        patch_len=8,
        stride=4,
        use_decomposition=True,
        decomposition="moving_avg",
        decomp_kernel=25,
        decomp_cutoff_ratio=0.2,
        use_norm=True,
    )

def _build_graph_timellm_v2():
    from model.GraphTimeLLMv2 import GraphTimeLLMv2
    return GraphTimeLLMv2(
        seq_len=DATA_CONFIG["seq_length"],
        pred_len=DATA_CONFIG["pred_length"],
        num_stations=DATA_CONFIG["num_stations"],
        feature_names=FEATURE_NAMES,
        d_model=64,
        d_ff=128,
        patch_len=8,
        stride=4,
        use_decomposition=True,
        decomposition="moving_avg",
        decomp_kernel=25,
        decomp_cutoff_ratio=0.2,
        coord_csv_path=os.path.join(BASE_DIR, "data", "sdwpf_baidukddcup2022_turb_location.CSV"),
        turb_ids=STATION_ID_ORDER,
        use_norm=True,
        station_embed=True,
        use_coord_encoding=True,
    )

def _build_graph_timellm_v3():
    from model.GraphTimeLLMv3 import GraphTimeLLMv3
    return GraphTimeLLMv3(
        seq_len=DATA_CONFIG["seq_length"],
        pred_len=DATA_CONFIG["pred_length"],
        num_stations=DATA_CONFIG["num_stations"],
        feature_names=FEATURE_NAMES,
        d_model=64,
        d_ff=128,
        patch_len=8,
        stride=4,
        use_decomposition=True,
        decomposition="moving_avg",
        decomp_kernel=25,
        decomp_cutoff_ratio=0.2,
        coord_csv_path=os.path.join(BASE_DIR, "data", "sdwpf_baidukddcup2022_turb_location.CSV"),
        turb_ids=STATION_ID_ORDER,
        knn_k=5,
        gat_heads=4,
        gat_layers=2,
        use_norm=True,
        station_embed=True,
        use_coord_encoding=True,
    )
def _build_modern_tcn():
    from model.ModernTCN import ModernTCN
    return ModernTCN(
        **FORECAST_COMMON_CONFIG,
        num_stations=DATA_CONFIG["num_stations"],
        patch_size=16,
        patch_stride=8,
        stem_ratio=1,
        downsample_ratio=2,
        ffn_ratio=1,
        num_blocks=[1],
        large_size=[51],
        small_size=[5],
        dims=[32],
        dw_dims=[32],
        small_kernel_merged=False,
        backbone_dropout=0.3,
        head_dropout=0.0,
        use_multi_scale=False,
        revin=True,
        affine=False,
        subtract_last=False,
        individual=False,
    )

def _build_xlstm_mixer():
    from model.xLSTM_Mixer import xLSTMMixer
    num_features = len(TRAIN_CONFIG["feature_names"])
    return xLSTMMixer(
        seq_len=FORECAST_COMMON_CONFIG["seq_len"],
        pred_len=FORECAST_COMMON_CONFIG["pred_len"],
        feature_size=num_features,
        feature_names=FORECAST_COMMON_CONFIG.get("feature_names"),
        d_model=64,
        d_ff=128,
        num_layers=2,
        dropout=0.1,
        use_revin=True,
    )

def _build_flowmixer():
    from model.FlowMixer import FlowMixer
    num_features = len(TRAIN_CONFIG["feature_names"])
    return FlowMixer(
        seq_len=FORECAST_COMMON_CONFIG["seq_len"],
        pred_len=FORECAST_COMMON_CONFIG["pred_len"],
        feature_size=num_features,
        feature_names=FORECAST_COMMON_CONFIG["feature_names"],
        mixer_type="standard",
        dropout=0.0,
        use_revin=True,
        revin_affine=True,
    )

MODEL_REGISTRY = {
    "GPT4TS": _build_gpt4ts,
    "DLinear": _build_dlinear,
    "OLinear": _build_olinear,
    "TimeLLM": _build_timellm,
    "LLMTime": _build_llmtime,
    "TimeMixer": _build_timemixer,
    "iTransformer": _build_itransformer,
    "GraphTimeLLMv1": _build_graph_timellm_v1,
    "GraphTimeLLMv2": _build_graph_timellm_v2,
    "GraphTimeLLMv3": _build_graph_timellm_v3,
    "ModernTCN": _build_modern_tcn,
    "xLSTM-Mixer": _build_xlstm_mixer,
    "FlowMixer": _build_flowmixer,
}


def get_model(model_name: str = "") -> torch.nn.Module:
    """
    根据模型名称创建模型实例。

    Args:
        model_name: 模型名称，为 None 时使用 ACTIVE_MODEL

    Returns:
        nn.Module 实例
    """
    name = model_name if model_name else ACTIVE_MODEL
    if name not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"未知模型: {name}，可选: {available}")
    return MODEL_REGISTRY[name]()
