#!/usr/bin/env python3
"""
风速预测项目 - 统一推理脚本

功能：
  - 加载 best checkpoint 并在测试集上评估
  - 输出 RMSE / MAE 等指标
  - 可视化预测结果（随机抽样若干样本绘图）
  - 支持导出预测结果到 npz 文件

用法：
  python inference.py
  python inference.py --model GPT4TS --checkpoint checkpoints/GPT4TS_best.pth
    python inference.py --mode stationwise   # 普通模型按 S 拆分推理
    python inference.py --mode joint         # GraphTimeLLMv1 一次性输入 [B,S,T,F]
  python inference.py --plot_samples 10
  python inference.py --export_path results/predictions.npz
"""

import os
import sys
import argparse

import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    DATA_CONFIG, INFERENCE_CONFIG, DEVICE,
    CHECKPOINT_DIR, BASE_DIR,
    get_model, ACTIVE_MODEL,
)
from utils.dataset import create_data_loaders

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_station_metadata(data_config: dict):
    data_file = data_config["data_file"]
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"数据文件不存在: {data_file}")

    npz = np.load(data_file, allow_pickle=True)
    expected_stations = int(data_config.get("num_stations", 0))
    if "turb_ids" in npz:
        turb_ids = [int(v) for v in npz["turb_ids"].tolist()]
        station_ids = turb_ids[:expected_stations] if expected_stations > 0 else turb_ids
        station_id_source = "npz.turb_ids[:num_stations]" if expected_stations > 0 else "npz.turb_ids"
    else:
        num_stations = expected_stations
        station_ids = list(range(1, num_stations + 1))
        station_id_source = "sequential_fallback"

    station_id_order = [
        {"index": idx, "station_id": station_id}
        for idx, station_id in enumerate(station_ids)
    ]
    return station_ids, station_id_order, station_id_source


def print_station_mapping(station_id_order: list, station_id_source: str):
    print(f"Station id mapping source: {station_id_source}")
    print("Station order mapping (index -> station_id):")
    for item in station_id_order:
        print(f"  {item['index']:02d} -> {item['station_id']}")


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str, device: torch.device):
    """
    加载 checkpoint 到模型。

    Args:
        model: 模型实例
        checkpoint_path: checkpoint 文件路径
        device: 目标设备

    Returns:
        checkpoint 字典（包含训练历史等元信息）
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint 不存在: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # 兼容 DataParallel 保存的 state_dict（key 带 "module." 前缀）
    state_dict = checkpoint["model_state_dict"]
    cleaned_state_dict = {}
    for key, value in state_dict.items():
        clean_key = key.replace("module.", "") if key.startswith("module.") else key
        cleaned_state_dict[clean_key] = value

    model.load_state_dict(cleaned_state_dict)
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"  Trained epoch: {checkpoint.get('epoch', 'N/A')}")

    best_loss = checkpoint.get("best_loss", None)
    best_rmse = checkpoint.get("best_rmse", None)
    best_mae = checkpoint.get("best_mae", None)
    print(f"  Best loss: {best_loss:.4f}" if isinstance(best_loss, (int, float)) else f"  Best loss: {best_loss}")
    print(f"  Best RMSE: {best_rmse:.4f}" if isinstance(best_rmse, (int, float)) else f"  Best RMSE: {best_rmse}")
    print(f"  Best MAE:  {best_mae:.4f}" if isinstance(best_mae, (int, float)) else f"  Best MAE:  {best_mae}")

    return checkpoint


def run_inference(model, test_loader, device):
    """
    在测试集上运行推理。

    Returns:
        dict: {
            "predictions": np.ndarray,  # (N, ...)
            "labels": np.ndarray,       # (N, ...)
            "rmse": float,
            "mae": float,
        }
    """
    model.eval()
    all_predictions = []
    all_labels = []
    all_inputs = []

    feature_names = getattr(model, "feature_names", ["Wspd"])
    print(f"Model feature_names: {feature_names}")

    with torch.no_grad():
        progress_bar = tqdm(test_loader, desc="Inference", leave=False)
        for batch in progress_bar:
            features_input = torch.stack(
                [batch[f"{name}_before"] for name in feature_names], dim=-1
            ).to(device)
            target = batch[f"{feature_names[0]}_next"].to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                predictions = model(features_input)

            all_predictions.append(predictions.cpu().numpy())
            all_labels.append(target.cpu().numpy())
            all_inputs.append(features_input[:, :, :, 0].cpu().numpy())

    all_predictions = np.concatenate(all_predictions, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_inputs = np.concatenate(all_inputs, axis=0)

    rmse = float(np.sqrt(mean_squared_error(all_labels.flatten(), all_predictions.flatten())))
    mae = float(mean_absolute_error(all_labels.flatten(), all_predictions.flatten()))

    return {
        "predictions": all_predictions,
        "labels": all_labels,
        "inputs": all_inputs,
        "rmse": rmse,
        "mae": mae,
    }


def run_inference_stationwise(model, test_loader, device):
    """按站点拆分推理，和普通模型 train.py 的测试路径保持一致。"""
    model.eval()
    all_predictions = []
    all_labels = []
    all_inputs = []

    feature_names = getattr(model, "feature_names", ["Wspd"])
    print(f"Model feature_names: {feature_names}")

    with torch.no_grad():
        progress_bar = tqdm(test_loader, desc="Inference", leave=False)
        for batch in progress_bar:
            features_input = torch.stack(
                [batch[f"{name}_before"] for name in feature_names], dim=-1
            ).to(device)
            target = batch[f"{feature_names[0]}_next"].to(device)

            num_stations = features_input.shape[1]
            batch_predictions = []
            batch_labels = []
            for station_idx in range(num_stations):
                station_input = features_input[:, station_idx, :, :]
                station_target = target[:, station_idx, :]

                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    station_pred = model(station_input)

                batch_predictions.append(station_pred.cpu().numpy())
                batch_labels.append(station_target.cpu().numpy())

            all_predictions.append(np.stack(batch_predictions, axis=1))
            all_labels.append(np.stack(batch_labels, axis=1))
            all_inputs.append(features_input[:, :, :, 0].cpu().numpy())

    all_predictions = np.concatenate(all_predictions, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_inputs = np.concatenate(all_inputs, axis=0)

    rmse = float(np.sqrt(mean_squared_error(all_labels.flatten(), all_predictions.flatten())))
    mae = float(mean_absolute_error(all_labels.flatten(), all_predictions.flatten()))

    return {
        "predictions": all_predictions,
        "labels": all_labels,
        "inputs": all_inputs,
        "rmse": rmse,
        "mae": mae,
    }


def plot_samples(
    inputs: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    num_samples: int = 5,
    input_steps: int = 48,
    seed: int | None = None,
    save_dir: str = "",
):
    """
    随机抽样若干样本，绘制预测 vs 真实值对比图。

    支持多维数据（多站点），取第一个站点绘制。
    """
    if not save_dir:
        save_dir = os.path.join(BASE_DIR, "inference_plots")
    os.makedirs(save_dir, exist_ok=True)

    total_samples = len(predictions)
    num_samples = min(num_samples, total_samples)
    rng = np.random.default_rng(seed)
    indices = rng.choice(total_samples, size=num_samples, replace=False)
    indices.sort()

    fig, axes = plt.subplots(num_samples, 1, figsize=(12, 3 * num_samples))
    if num_samples == 1:
        axes = [axes]

    for plot_idx, sample_idx in enumerate(indices):
        input_series = inputs[sample_idx]
        pred = predictions[sample_idx]
        label = labels[sample_idx]

        # 多维数据取第一个维度（第一个站点）
        if input_series.ndim > 1:
            input_series = input_series[0]
        if pred.ndim > 1:
            pred = pred[0]
            label = label[0]

        input_series = input_series[-input_steps:]
        total_len = len(input_series) + len(pred)
        time_steps = np.arange(1, total_len + 1)
        input_time_steps = np.arange(1, len(input_series) + 1)
        pred_time_steps = np.arange(len(input_series) + 1, total_len + 1)
        sample_rmse = float(np.sqrt(np.mean((pred - label) ** 2)))

        axes[plot_idx].plot(input_time_steps, input_series, "k-", linewidth=1.5, label="Input History")
        axes[plot_idx].plot(pred_time_steps, label, "b-o", markersize=3, linewidth=1.5, label="Ground Truth")
        axes[plot_idx].plot(pred_time_steps, pred, "r--s", markersize=3, linewidth=1.5, label="Prediction")
        axes[plot_idx].axvline(x=len(input_series), color="gray", linestyle=":", linewidth=1.0, alpha=0.8)
        axes[plot_idx].set_title(
            f"Sample #{sample_idx} (Input={len(input_series)}, Pred={len(pred)}, RMSE={sample_rmse:.4f})",
            fontsize=11,
        )
        axes[plot_idx].set_xlabel("Time Step")
        axes[plot_idx].set_ylabel("Wind Speed")
        axes[plot_idx].legend(fontsize=9)
        axes[plot_idx].grid(True, alpha=0.3)

    plt.suptitle(f"Inference Results - {model_name}", fontsize=14, y=1.01)
    plt.tight_layout()

    save_path = os.path.join(save_dir, f"inference_{model_name}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Sample plots saved: {save_path}")

def _build_continuous_series(predictions, labels, pred_length, station_idx, max_steps):
    """
    将测试集预测结果按样本顺序拼接为连续时间序列（单站点）。

    数据集在构造 test_loader 时已经按测试步长切好了窗口，
    因此这里直接把同一站点的 [N, pred_length] 窗口按顺序串接即可。

    Returns:
        continuous_pred, continuous_label: 拼接后的一维数组
        num_selected: 选取的窗口数
    """
    total_samples = len(predictions)
    selected_indices = list(range(total_samples))

    continuous_pred = []
    continuous_label = []
    for idx in selected_indices:
        pred = predictions[idx]
        label = labels[idx]
        if pred.ndim > 1:
            pred = pred[station_idx]
            label = label[station_idx]
        continuous_pred.append(pred)
        continuous_label.append(label)

    continuous_pred = np.concatenate(continuous_pred)
    continuous_label = np.concatenate(continuous_label)

    if max_steps > 0:
        continuous_pred = continuous_pred[:max_steps]
        continuous_label = continuous_label[:max_steps]

    return continuous_pred, continuous_label, len(selected_indices)


def plot_continuous(
    predictions: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    pred_length: int,
    station_indices=None,
    max_steps: int = 0,
    save_dir: str = "",
):
    """
    ratio 模式专用：将测试集预测结果拼接为连续时间序列画图。

    多站点从上往下子图排列，只画预测 vs 真实值（不含 error）。

    Args:
        predictions:     (N, S, pred_length) 所有测试样本的预测
        labels:          (N, S, pred_length) 所有测试样本的真实值
        model_name:      模型名称
        pred_length:     预测长度（用于确定采样间隔）
        station_indices: 绘制哪些站点（默认 [0]）
        max_steps:       最多绘制多少个时间步（0=全部）
        save_dir:        保存目录
    """
    if station_indices is None:
        station_indices = [0]
    if not save_dir:
        save_dir = os.path.join(BASE_DIR, "inference_plots")
    os.makedirs(save_dir, exist_ok=True)

    num_stations = len(station_indices)
    fig, axes = plt.subplots(num_stations, 1, figsize=(18, 4 * num_stations), squeeze=False)

    for plot_idx, station_idx in enumerate(station_indices):
        continuous_pred, continuous_label, num_selected = _build_continuous_series(
            predictions, labels, pred_length, station_idx, max_steps
        )
        total_steps = len(continuous_pred)
        station_rmse = float(np.sqrt(np.mean((continuous_pred - continuous_label) ** 2)))
        station_mae = float(np.mean(np.abs(continuous_pred - continuous_label)))
        time_steps = np.arange(1, total_steps + 1)

        ax = axes[plot_idx, 0]
        ax.plot(time_steps, continuous_label, "b-", linewidth=1.0, alpha=0.8, label="Ground Truth")
        ax.plot(time_steps, continuous_pred, "r-", linewidth=1.0, alpha=0.8, label="Prediction")

        for boundary in range(pred_length, total_steps, pred_length):
            ax.axvline(x=boundary, color="gray", linestyle=":", linewidth=0.5, alpha=0.4)

        steps_per_day = 144
        seq_length = DATA_CONFIG.get("seq_length", 96)
        test_days_per_cycle = DATA_CONFIG.get("test_days_per_cycle", 1)
        test_slide_step = DATA_CONFIG.get("test_slide_step", pred_length)
        test_segment_steps = steps_per_day * test_days_per_cycle
        window_size = seq_length + pred_length
        windows_per_cycle = max(1, (test_segment_steps - window_size) // test_slide_step + 1)
        cycle_boundary = windows_per_cycle * pred_length
        for boundary in range(cycle_boundary, total_steps, cycle_boundary):
            ax.axvline(x=boundary, color="black", linestyle="--", linewidth=0.8, alpha=0.45)

        ax.set_ylabel("Wind Speed (m/s)")
        ax.set_title(
            f"Station #{station_idx} ({num_selected} windows, "
            f"RMSE={station_rmse:.4f}, MAE={station_mae:.4f})",
            fontsize=11,
        )
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel("Time Step")
    plt.suptitle(f"Continuous Prediction — {model_name}", fontsize=14, y=1.01)
    plt.tight_layout()
    save_path = os.path.join(save_dir, f"continuous_{model_name}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Continuous prediction plot saved: {save_path}")


def plot_continuous_error(
    predictions: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    pred_length: int,
    station_indices: list = None,  # pyright: ignore[reportArgumentType]
    max_steps: int = 0,
    save_dir: str = "",
):
    """
    独立的 error 图：多站点从上往下子图排列。

    Args:
        与 plot_continuous 相同
    """
    if station_indices is None:
        station_indices = [0]
    if not save_dir:
        save_dir = os.path.join(BASE_DIR, "inference_plots")
    os.makedirs(save_dir, exist_ok=True)

    num_stations = len(station_indices)
    fig, axes = plt.subplots(num_stations, 1, figsize=(18, 3 * num_stations), squeeze=False)

    for plot_idx, station_idx in enumerate(station_indices):
        continuous_pred, continuous_label, _ = _build_continuous_series(
            predictions, labels, pred_length, station_idx, max_steps
        )
        total_steps = len(continuous_pred)
        time_steps = np.arange(1, total_steps + 1)
        errors = continuous_pred - continuous_label

        ax = axes[plot_idx, 0]
        ax.fill_between(time_steps, errors, 0, alpha=0.4, color="orange", label="Error")
        ax.plot(time_steps, errors, "orange", linewidth=0.5, alpha=0.6)
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.set_ylabel("Error")
        ax.set_title(f"Station #{station_idx} Prediction Error (Pred - Truth)", fontsize=11)
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel("Time Step")
    plt.suptitle(f"Prediction Error — {model_name}", fontsize=14, y=1.01)
    plt.tight_layout()
    save_path = os.path.join(save_dir, f"error_{model_name}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Error plot saved: {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Wind Speed Prediction Inference")
    parser.add_argument("--model", type=str, default=None,
                        help="Override model name (default from INFERENCE_CONFIG)")
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["auto", "stationwise", "joint"],
        help="Override inference mode (default from INFERENCE_CONFIG)",
    )
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint path (default: checkpoints/<model>_best.pth)")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override batch size")
    parser.add_argument("--plot_samples", type=int, default=None,
                        help="Number of samples to plot (0 to skip, default from config)")
    parser.add_argument("--max_plot_steps", type=int, default=None,
                        help="Max time steps for continuous plot (0 = all, default from config)")
    parser.add_argument("--export_path", type=str, default=None,
                        help="Export predictions to npz file")
    parser.add_argument("--no_normalize", action="store_true",
                        help="Disable data normalization")
    return parser.parse_args()


def main():
    args = parse_args()

    model_name = args.model or INFERENCE_CONFIG.get("model_name", ACTIVE_MODEL)
    batch_size = args.batch_size or INFERENCE_CONFIG["batch_size"]
    mode = args.mode or INFERENCE_CONFIG.get("mode", "auto")
    if mode == "auto":
        mode = "joint" if model_name == "GraphTimeLLMv1" else "stationwise"

    # 确定 checkpoint 路径
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    else:
        checkpoint_name = INFERENCE_CONFIG.get("checkpoint_name", "best.pth")
        checkpoint_path = os.path.join(INFERENCE_CONFIG.get("checkpoint_dir", CHECKPOINT_DIR), f"{model_name}_{checkpoint_name}")

    print(f"{'=' * 60}")
    print(f"Wind Speed Prediction Inference")
    print(f"Model: {model_name}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {DEVICE}")
    print(f"Inference mode: {mode}")
    print(f"{'=' * 60}")

    # 加载测试数据
    print("\nLoading data...")
    _, test_loader, scaler = create_data_loaders(
        data_config=DATA_CONFIG,
        batch_size=batch_size,
        num_workers=INFERENCE_CONFIG.get("num_workers", 4),
        apply_normalize=False,
        shuffle_split=False,
    )
    print(f"Test batches: {len(test_loader)}")

    # 创建模型并加载 checkpoint
    print(f"\nCreating model: {model_name}")
    model = get_model(model_name).to(DEVICE)
    checkpoint = load_checkpoint(model, checkpoint_path, DEVICE)

    station_ids, station_id_order, station_id_source = load_station_metadata(DATA_CONFIG)
    print_station_mapping(station_id_order, station_id_source)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,}")

    # 推理
    print("\nRunning inference...")
    if mode == "joint":
        results = run_inference(model, test_loader, DEVICE)
    else:
        results = run_inference_stationwise(model, test_loader, DEVICE)

    # 计算各站点指标
    predictions = results["predictions"]  # (N, S, pred_length)
    labels = results["labels"]            # (N, S, pred_length)
    num_stations = predictions.shape[1] if predictions.ndim == 3 else 1
    per_station_rmse = []
    per_station_mae = []
    for s_idx in range(num_stations):
        s_pred = predictions[:, s_idx, :].flatten() if predictions.ndim == 3 else predictions.flatten()
        s_label = labels[:, s_idx, :].flatten() if labels.ndim == 3 else labels.flatten()
        per_station_rmse.append(float(np.sqrt(mean_squared_error(s_label, s_pred))))
        per_station_mae.append(float(mean_absolute_error(s_label, s_pred)))

    print(f"\n{'=' * 40}")
    print(f"  Test RMSE: {results['rmse']:.4f}")
    print(f"  Test MAE:  {results['mae']:.4f}")
    print(f"{'=' * 40}")

    # 保存实验结果到 jsonl
    from utils.experiment_results import build_result, save_result
    experiment_record = build_result(
        model_name=model_name,
        rmse=results["rmse"],
        mae=results["mae"],
        num_params=total_params,
        per_station_rmse=per_station_rmse,
        per_station_mae=per_station_mae,
        station_ids=station_ids,
        station_id_source=station_id_source,
    )
    save_result(experiment_record)

    # 从 config 或命令行读取画图参数
    plot_samples_count = args.plot_samples if args.plot_samples is not None else INFERENCE_CONFIG.get("plot_samples", 5)
    max_plot_steps = args.max_plot_steps if args.max_plot_steps is not None else INFERENCE_CONFIG.get("max_plot_steps", 0)
    plot_samples_seed = INFERENCE_CONFIG.get("plot_samples_seed", 42)

    # 绘制样本对比图
    if plot_samples_count > 0:
        print(f"\nPlotting {plot_samples_count} sample comparisons...")
        plot_samples(
            results["inputs"],
            results["predictions"],
            results["labels"],
            model_name=model_name,
            num_samples=plot_samples_count,
            input_steps=48,
            seed=plot_samples_seed,
        )

    # 连续预测图 + 独立 error 图（所有模式都画）
    pred_length = DATA_CONFIG["pred_length"]
    station_indices = INFERENCE_CONFIG.get("plot_station_indices", [0])
    print(f"\nPlotting continuous prediction (stations={station_indices})...")
    plot_continuous(
        results["predictions"],
        results["labels"],
        model_name=model_name,
        pred_length=pred_length,
        station_indices=station_indices,
        max_steps=max_plot_steps,
    )

    # 导出预测结果
    if args.export_path:
        export_dir = os.path.dirname(args.export_path)
        if export_dir:
            os.makedirs(export_dir, exist_ok=True)
        np.savez(
            args.export_path,
            predictions=results["predictions"],
            labels=results["labels"],
        )
        print(f"Predictions exported: {args.export_path}")

    # 打印训练历史摘要（如果 checkpoint 中有）
    if "train_losses" in checkpoint and checkpoint["train_losses"]:
        train_losses = checkpoint["train_losses"]
        test_losses = checkpoint["test_losses"]
        print(f"\nTraining history: {len(train_losses)} epochs")
        print(f"  Final train loss: {train_losses[-1]:.4f}")
        print(f"  Final test loss:  {test_losses[-1]:.4f}")


if __name__ == "__main__":
    main()
