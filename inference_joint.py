#!/usr/bin/env python3
"""
GraphTimeLLMv1 联合推理脚本。

这个脚本只面向 GraphTimeLLMv1：
  - 输入:  (B, S, T, F)
  - 输出:  (B, S, pred_len)
  - 不拆分站点，保持与 train.py 普通模型一致的站点顺序来源
  - 结果会追加/覆盖写入实验结果 JSON 文件

用法：
    python inference_joint.py
    python inference_joint.py --plot_samples 0
    python inference_joint.py --export_path results/graphtimellm_predictions.npz
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from config import (  # noqa: E402
    ACTIVE_MODEL,
    BASE_DIR,
    CHECKPOINT_DIR,
    DATA_CONFIG,
    DEVICE,
    INFERENCE_CONFIG,
    get_model,
)
from utils.dataset import create_data_loaders  # noqa: E402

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
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint 不存在: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"]
    cleaned_state_dict = {}
    for key, value in state_dict.items():
        clean_key = key.replace("module.", "") if key.startswith("module.") else key
        cleaned_state_dict[clean_key] = value

    model.load_state_dict(cleaned_state_dict)
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"  Trained epoch: {checkpoint.get('epoch', 'N/A')}")
    return checkpoint


def run_inference_joint(model, test_loader, device):
    """GraphTimeLLMv1 联合推理，输入/输出都保留完整站点维度顺序。"""
    model.eval()
    all_predictions = []
    all_labels = []
    all_inputs = []

    feature_names = getattr(model, "feature_names", ["Wspd"])
    print(f"Model feature_names: {feature_names}")

    with torch.no_grad():
        progress_bar = tqdm(test_loader, desc="Joint Inference", leave=False)
        for batch in progress_bar:
            features_input = torch.stack(
                [batch[f"{name}_before"] for name in feature_names], dim=-1
            ).to(device)
            target = batch[f"{feature_names[0]}_next"].to(device)

            expected_stations = DATA_CONFIG.get("num_stations")
            if expected_stations is not None and features_input.shape[1] != expected_stations:
                raise ValueError(
                    f"GraphTimeLLMv1 联合推理收到的站点数 {features_input.shape[1]} 与 DATA_CONFIG['num_stations']={expected_stations} 不一致"
                )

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


def _build_continuous_series(predictions, labels, pred_length, station_idx, max_steps):
    continuous_pred = []
    continuous_label = []
    for idx in range(len(predictions)):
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

    return continuous_pred, continuous_label, len(predictions)


def plot_samples(inputs, predictions, labels, model_name, num_samples=5, input_steps=48, seed=None, save_dir=""):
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

        if input_series.ndim > 1:
            input_series = input_series[0]
        if pred.ndim > 1:
            pred = pred[0]
            label = label[0]

        input_series = input_series[-input_steps:]
        total_len = len(input_series) + len(pred)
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


def plot_continuous(predictions, labels, model_name, pred_length, station_indices=None, max_steps=0, save_dir=""):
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
            f"Station #{station_idx} ({num_selected} windows, RMSE={station_rmse:.4f}, MAE={station_mae:.4f})",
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


def plot_continuous_error(predictions, labels, model_name, pred_length, station_indices=None, max_steps=0, save_dir=""):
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
    parser = argparse.ArgumentParser(description="GraphTimeLLMv1 Joint Inference")
    parser.add_argument("--model", type=str, default=None, help="Override model name (default: ACTIVE_MODEL in config)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--plot_samples", type=int, default=None, help="Number of samples to plot (0 to skip)")
    parser.add_argument("--max_plot_steps", type=int, default=None, help="Max time steps for continuous plot (0 = all)")
    parser.add_argument("--export_path", type=str, default=None, help="Export predictions to npz file")
    parser.add_argument("--no_normalize", action="store_true", help="Disable data normalization")
    return parser.parse_args()


def main():
    args = parse_args()

    model_name = args.model or INFERENCE_CONFIG.get("model_name", ACTIVE_MODEL)
    if not model_name.startswith("GraphTimeLLM"):
        raise ValueError(f"这个脚本只用于 GraphTimeLLM 系列模型，当前收到: {model_name}")

    batch_size = args.batch_size or INFERENCE_CONFIG["batch_size"]
    checkpoint_path = args.checkpoint or os.path.join(
        INFERENCE_CONFIG.get("checkpoint_dir", CHECKPOINT_DIR),
        f"{model_name}_{INFERENCE_CONFIG.get('checkpoint_name', 'best.pth')}",
    )

    print(f"{'=' * 60}")
    print("GraphTimeLLM Joint Inference")
    print(f"Model: {model_name}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {DEVICE}")
    print(f"{'=' * 60}")

    print("\nLoading data...")
    _, test_loader, _ = create_data_loaders(
        data_config=DATA_CONFIG,
        batch_size=batch_size,
        num_workers=INFERENCE_CONFIG.get("num_workers", 4),
        apply_normalize=False,
        shuffle_split=False,
    )
    print(f"Test batches: {len(test_loader)}")

    print(f"\nCreating model: {model_name}")
    model = get_model(model_name).to(DEVICE)
    checkpoint = load_checkpoint(model, checkpoint_path, DEVICE)

    station_ids, station_id_order, station_id_source = load_station_metadata(DATA_CONFIG)
    print_station_mapping(station_id_order, station_id_source)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,}")

    print("\nRunning joint inference...")
    results = run_inference_joint(model, test_loader, DEVICE)

    predictions = results["predictions"]
    labels = results["labels"]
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
        note="joint inference",
    )
    save_result(experiment_record)

    plot_samples_count = args.plot_samples if args.plot_samples is not None else INFERENCE_CONFIG.get("plot_samples", 5)
    max_plot_steps = args.max_plot_steps if args.max_plot_steps is not None else INFERENCE_CONFIG.get("max_plot_steps", 0)
    plot_samples_seed = INFERENCE_CONFIG.get("plot_samples_seed", 42)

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

    plot_continuous_error(
        results["predictions"],
        results["labels"],
        model_name=model_name,
        pred_length=pred_length,
        station_indices=station_indices,
        max_steps=max_plot_steps,
    )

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

    if "train_losses" in checkpoint and checkpoint["train_losses"]:
        train_losses = checkpoint["train_losses"]
        test_losses = checkpoint["test_losses"]
        print(f"\nTraining history: {len(train_losses)} epochs")
        print(f"  Final train loss: {train_losses[-1]:.4f}")
        print(f"  Final test loss:  {test_losses[-1]:.4f}")


if __name__ == "__main__":
    main()
