#!/usr/bin/env python3
"""
风速预测项目 - 统一训练脚本（DDP 分布式版本）

功能：
  - 通过 config.py 中的 ACTIVE_MODEL 切换模型
  - 支持 DDP 分布式训练（多卡显存均分）
  - 支持 AMP 混合精度训练
  - 支持多种学习率调度器（plateau / cosine / exponential）
  - 早停机制
  - 自动保存 best checkpoint
  - 训练日志同时输出到控制台和文件
  - 自动绘制 loss 曲线

用法：
  python train.py                                          # 自动检测GPU数量，多卡自动走DDP
  python train.py --model GPT4TS --batch_size 32 --epochs 100

  torchrun --nproc_per_node=2 train.py                     # 也支持手动 torchrun 启动
"""

import os
import sys
import argparse
import random
import time
from datetime import datetime
from contextlib import nullcontext

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from config import PARALLEL_MODE

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from typing import Optional
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tqdm import tqdm

from config import (
    DATA_CONFIG, TRAIN_CONFIG, LOSS_CONFIG,
    CHECKPOINT_DIR, LOG_DIR, LOSS_CURVE_DIR, BASE_DIR,
    get_model, ACTIVE_MODEL,
)
from utils.dataset import create_data_loaders

# ==================== DDP 工具函数 ====================

def setup_ddp():
    """初始化 DDP 分布式环境，返回 (local_rank, world_size, is_main_process)"""
    if "LOCAL_RANK" not in os.environ:
        return 0, 1, True

    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)

    is_main = local_rank == 0
    return local_rank, world_size, is_main


def cleanup_ddp():
    """清理 DDP 进程组"""
    if dist.is_initialized():
        dist.destroy_process_group()


def ddp_print(*args, **kwargs):
    """DDP 下所有进程都打印，并自动带上 rank 前缀。"""
    if dist.is_initialized():
        rank = dist.get_rank()
        if rank != 0:
            return
        if args:
            first, *rest = args
            print(f"[rank{rank}] {first}", *rest, **kwargs)
        else:
            print(f"[rank{rank}]", **kwargs)
    else:
        print(*args, **kwargs)


def ddp_all_print(*args, **kwargs):
    """DDP 下所有进程都打印；非主进程绕过 SilentOutput 直接写到真实终端。"""
    if dist.is_initialized():
        rank = dist.get_rank()
        stream = sys.stdout if rank == 0 else sys.__stdout__
        if args:
            first, *rest = args
            print(f"[rank{rank}] {first}", *rest, file=stream, flush=True, **kwargs)
        else:
            print(f"[rank{rank}]", file=stream, flush=True, **kwargs)
    else:
        print(*args, **kwargs)


def ddp_test_loss_consistent(loss_value: float, device: torch.device, atol: float = 1e-6) -> bool:
    """判断各 rank 的 test loss 是否一致。"""
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return True

    loss_tensor = torch.tensor([loss_value], device=device, dtype=torch.float64)
    gathered = [torch.zeros_like(loss_tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, loss_tensor)
    reference = gathered[0]
    return all(torch.isclose(t, reference, atol=atol, rtol=0.0).item() for t in gathered[1:])


def main_print(is_main: bool, *args, **kwargs):
    """仅主进程用于启动阶段日志。"""
    if is_main:
        print(*args, **kwargs)


def get_effective_batch_size(base_batch_size: int, parallel_mode: str) -> int:
        """返回 DataLoader 实际使用的 batch size。

        约定：
            - 单卡 / 普通模式：batch_size 就是单卡 batch
            - DDP：batch_size 是每个进程（每张卡）的 batch
            - DP：batch_size 是总 batch，需要按可见卡数放大后再喂给 DataLoader
        """
        if parallel_mode == "dp":
                gpu_count = torch.cuda.device_count()
                if gpu_count > 1:
                        return base_batch_size * gpu_count
        return base_batch_size


# ==================== 工具类 ====================

class TeeOutput:
    """同时输出到控制台和文件"""

    def __init__(self, file_path: str, mode: str = "w"):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        self.file = open(file_path, mode)
        self.console = sys.stdout

    def write(self, message: str):
        self.console.write(message)
        self.file.write(message)

    def flush(self):
        self.console.flush()
        self.file.flush()

    def isatty(self):
        return self.console.isatty()

    @property
    def encoding(self):
        return getattr(self.console, "encoding", "utf-8")

    def fileno(self):
        return self.console.fileno()

    def close(self):
        self.file.close()


class SilentOutput:
    """静默输出，用于非主进程"""

    def write(self, message: str):
        pass

    def flush(self):
        pass

    def isatty(self):
        return False

    @property
    def encoding(self):
        return "utf-8"

    def fileno(self):
        return 2

    def close(self):
        pass


def set_random_seed(seed: int):
    """固定所有随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    main_print(not dist.is_initialized() or dist.get_rank() == 0, f"Random seed fixed to {seed}")


def get_loss_function(loss_config: dict) -> nn.Module:
    """根据配置创建损失函数"""
    loss_type = loss_config.get("loss_type", "mse")
    if loss_type == "mse":
        return nn.MSELoss()
    elif loss_type == "mae":
        return nn.L1Loss()
    elif loss_type == "huber":
        return nn.HuberLoss(delta=loss_config.get("huber_delta", 1.0))
    else:
        raise ValueError(f"未知损失函数: {loss_type}，可选: mse / mae / huber")


# ==================== 训练器 ====================

class Trainer:
    """统一训练器，支持 DDP 分布式训练"""

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        test_loader,
        device: torch.device,
        train_config: dict,
        loss_config: dict,
        model_name: str,
        train_sampler: Optional[DistributedSampler] = None,
        is_main_process: bool = True,
    ):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.config = train_config
        self.model_name = model_name
        self.train_sampler = train_sampler
        self.is_main = is_main_process
        self.batch_accum_steps = max(int(train_config.get("batch_accum_steps", 1)), 1)
        self.station_accum_steps = max(int(train_config.get("station_accum_steps", 1)), 1)
        # 当前这版 train.py 主要给普通模型使用；GraphTimeLLM 系列统一走联合输入路径
        self.stationwise_training = not self.model_name.startswith("GraphTimeLLM")

        # DDP 包装后属性在 model.module 上
        raw_model = model.module if hasattr(model, "module") else model
        self.feature_names: list[str] = getattr(raw_model, "feature_names", ["Wspd"])
        ddp_print(f"Model feature_names: {self.feature_names}")

        # 损失函数
        self.loss_fn = get_loss_function(loss_config)
        ddp_print(f"Loss function: {loss_config.get('loss_type', 'mse')}")

        # 优化器
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=train_config["learning_rate"],
            weight_decay=train_config["weight_decay"],
        )

        # 学习率调度器
        self.scheduler_type = train_config.get("scheduler_type", "cosine")
        self.scheduler = self._create_scheduler()
        ddp_print(f"Scheduler: {self.scheduler_type}")

        # AMP 混合精度
        has_complex_params = self._has_complex_parameters(raw_model)
        self.use_amp = train_config.get("use_amp", True) and device.type == "cuda" and not has_complex_params
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)  # type: ignore
        if has_complex_params and train_config.get("use_amp", True):
            ddp_print("AMP disabled automatically: model contains complex-valued parameters, which are unsupported by GradScaler unscale.")
        main_print(self.is_main, f"AMP mixed precision: {'ENABLED' if self.use_amp else 'DISABLED'}")
        main_print(self.is_main, f"Train mode: {'stationwise split-S' if self.stationwise_training else 'joint'}")
        main_print(self.is_main, f"Accumulation: batch={self.batch_accum_steps}, station={self.station_accum_steps}")

        # 训练历史
        self.train_losses: list[float] = []
        self.test_losses: list[float] = []
        self.test_rmses: list[float] = []
        self.test_maes: list[float] = []
        self.best_rmse = float("inf")
        self.best_mae = float("inf")
        self.patience_counter = 0

    def _has_complex_parameters(self, model: nn.Module) -> bool:
        """检测模型是否包含复数参数；这类参数不能和 GradScaler.unscale_ 一起使用。"""
        for parameter in model.parameters():
            if torch.is_complex(parameter):
                return True
        return False

    def _create_scheduler(self):
        """根据配置创建学习率调度器"""
        scheduler_type = self.scheduler_type
        config = self.config

        if scheduler_type == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=config.get("scheduler_factor", 0.5),
                patience=config.get("scheduler_patience", 5),
            )
        elif scheduler_type == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config.get("cosine_T_max", config["epochs"]),
                eta_min=config.get("cosine_eta_min", 1e-6),
            )
        elif scheduler_type == "exponential":
            return optim.lr_scheduler.ExponentialLR(
                self.optimizer,
                gamma=config.get("exponential_gamma", 0.95),
            )
        else:
            raise ValueError(
                f"未知调度器: {scheduler_type}，可选: plateau / cosine / exponential"
            )

    def _optimizer_has_stepped(self) -> bool:
        """判断当前优化器是否已经发生过至少一次有效 step。"""
        # PyTorch 2.5 的 AdamW 不再暴露 _step_count，改为从 per-parameter state 读取 step。
        for group in self.optimizer.param_groups:
            for param in group["params"]:
                state = self.optimizer.state.get(param, None)
                if not state:
                    continue
                step = state.get("step", None)
                if step is None:
                    continue
                if isinstance(step, torch.Tensor):
                    if step.item() > 0:
                        return True
                elif step > 0:
                    return True
        return False

    def _build_model_batch(self, batch):
        """将一个 dataloader batch 组装成完整的 [B, S, T, F] 输入和 [B, S, pred] 标签。"""
        features_input = torch.stack(
            [batch[f"{name}_before"] for name in self.feature_names], dim=-1
        ).to(self.device)
        target = batch[f"{self.feature_names[0]}_next"].to(self.device)
        return features_input, target

    def _forward_single_station(self, features_input: torch.Tensor, target: torch.Tensor, station_idx: int):
        """取单个站点切片，送入模型并计算 loss。"""
        station_input = features_input[:, station_idx, :, :]
        station_target = target[:, station_idx, :]

        with torch.amp.autocast("cuda", enabled=self.use_amp):  # type: ignore
            predictions = self.model(station_input)
            loss = self.loss_fn(predictions, station_target)

        return predictions, station_target, loss

    def _is_last_batch_in_accum_window(self, batch_idx: int, total_batches: int) -> bool:
        return ((batch_idx + 1) % self.batch_accum_steps == 0) or (batch_idx + 1 == total_batches)

    def train_epoch(self, epoch: int) -> tuple[float, float]:
        """训练一个 epoch，返回 (avg_loss, elapsed_seconds)"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        start_time = time.time()

        # DDP 模式下需要设置 epoch 以保证每个 epoch 的 shuffle 不同
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)

        disable_tqdm = not self.is_main
        progress_bar = tqdm(self.train_loader, desc="Training", leave=False, disable=disable_tqdm)
        total_train_batches = len(self.train_loader)
        for batch_idx, batch in enumerate(progress_bar):
            features_input, target = self._build_model_batch(batch)

            if batch_idx % self.batch_accum_steps == 0:
                self.optimizer.zero_grad(set_to_none=True)

            if self.stationwise_training:
                num_stations = features_input.shape[1]
                batch_loss_value = 0.0
                is_last_batch_in_window = self._is_last_batch_in_accum_window(batch_idx, total_train_batches)

                for station_start in range(0, num_stations, self.station_accum_steps):
                    station_end = min(station_start + self.station_accum_steps, num_stations)
                    group_loss = None

                    for station_idx in range(station_start, station_end):
                        predictions, station_target, loss = self._forward_single_station(
                            features_input, target, station_idx
                        )
                        group_loss = loss if group_loss is None else group_loss + loss
                        batch_loss_value += float(loss.item()) / num_stations

                    group_size = station_end - station_start
                    scaled_group_loss = group_loss / max(group_size, 1) / self.batch_accum_steps
                    need_sync = is_last_batch_in_window and (station_end == num_stations)
                    sync_ctx = nullcontext()
                    if dist.is_initialized() and hasattr(self.model, "no_sync") and not need_sync:
                        sync_ctx = self.model.no_sync()
                    with sync_ctx:
                        self.scaler.scale(scaled_group_loss).backward()

                should_step = is_last_batch_in_window
                if should_step:
                    grad_clip = self.config.get("grad_clip", 0)
                    if grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)

                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                total_loss += batch_loss_value
            else:
                with torch.amp.autocast("cuda", enabled=self.use_amp):  # type: ignore
                    predictions = self.model(features_input)
                    loss = self.loss_fn(predictions, target)

                scaled_loss = loss / self.batch_accum_steps
                sync_ctx = nullcontext()
                is_last_batch_in_window = self._is_last_batch_in_accum_window(batch_idx, total_train_batches)
                if dist.is_initialized() and hasattr(self.model, "no_sync") and not is_last_batch_in_window:
                    sync_ctx = self.model.no_sync()
                with sync_ctx:
                    self.scaler.scale(scaled_loss).backward()

                if is_last_batch_in_window:
                    grad_clip = self.config.get("grad_clip", 0)
                    if grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)

                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                total_loss += loss.item()

            num_batches += 1
            if self.is_main:
                progress_bar.set_postfix(loss=f"{total_loss / num_batches:.4f}")

        avg_loss = total_loss / max(num_batches, 1)
        elapsed = time.time() - start_time
        return avg_loss, elapsed

    def evaluate(self) -> dict:
        """评估模型，返回 loss / rmse / mae / time"""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        start_time = time.time()

        disable_tqdm = not self.is_main
        with torch.no_grad():
            progress_bar = tqdm(self.test_loader, desc="Evaluating", leave=False, disable=disable_tqdm)
            for batch in progress_bar:
                features_input, target = self._build_model_batch(batch)

                if self.stationwise_training:
                    num_stations = features_input.shape[1]
                    batch_loss_value = 0.0
                    batch_predictions = []
                    batch_labels = []
                    for station_idx in range(num_stations):
                        predictions, station_target, loss = self._forward_single_station(
                            features_input, target, station_idx
                        )
                        batch_loss_value += float(loss.item()) / num_stations
                        batch_predictions.append(predictions.cpu().numpy())
                        batch_labels.append(station_target.cpu().numpy())

                    total_loss += batch_loss_value
                    all_predictions.append(np.stack(batch_predictions, axis=1))
                    all_labels.append(np.stack(batch_labels, axis=1))
                else:
                    with torch.amp.autocast("cuda", enabled=self.use_amp):  # type: ignore
                        predictions = self.model(features_input)
                        loss = self.loss_fn(predictions, target)

                    total_loss += loss.item()
                    all_predictions.append(predictions.cpu().numpy())
                    all_labels.append(target.cpu().numpy())

        all_predictions = np.concatenate(all_predictions, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)

        rmse = float(np.sqrt(mean_squared_error(all_labels.flatten(), all_predictions.flatten())))
        mae = float(mean_absolute_error(all_labels.flatten(), all_predictions.flatten()))
        avg_loss = total_loss / max(len(self.test_loader), 1)
        elapsed = time.time() - start_time

        return {"loss": avg_loss, "rmse": rmse, "mae": mae, "time": elapsed}

    def train(self):
        """完整训练流程"""
        epochs = self.config["epochs"]
        patience_limit = self.config["early_stop_patience"]

        main_print(self.is_main, f"Start training: {self.model_name}")
        main_print(self.is_main, f"Device: {self.device}, Epochs: {epochs}, "
              f"Early stop patience: {patience_limit}")
        main_print(self.is_main, f"LR: {self.config['learning_rate']}, "
              f"Weight decay: {self.config['weight_decay']}")
        main_print(self.is_main, f"DDP: {'ENABLED' if dist.is_initialized() else 'DISABLED'}")
        main_print(self.is_main, f"{'=' * 60}\n")

        for epoch in range(1, epochs + 1):
            train_loss, train_time = self.train_epoch(epoch)
            self.train_losses.append(train_loss)

            # cosine / exponential 是纯 epoch 调度，训练结束后即可推进；plateau 仍然依赖验证集指标
            if self.scheduler_type in {"cosine", "exponential"} and self._optimizer_has_stepped():
                self.scheduler.step()  # type: ignore

            eval_results = self.evaluate()
            self.test_losses.append(eval_results["loss"])
            self.test_rmses.append(eval_results["rmse"])
            self.test_maes.append(eval_results["mae"])

            current_lr = self.optimizer.param_groups[0]["lr"]

            # 学习率调度
            if self.scheduler_type == "plateau" and self._optimizer_has_stepped():
                self.scheduler.step(eval_results["loss"])

            # 只打印测试结果是否一致，不输出具体数值
            loss_consistent = ddp_test_loss_consistent(eval_results["loss"], self.device)
            if self.is_main:
                status_text = "equal--->normal" if loss_consistent else "unequal--->abnormal"
                print(f"[rank0] Epoch {epoch}/{epochs}: Test loss {status_text}, LR={current_lr:.1e}")

            # 智能保存机制：综合判断 rmse 和 mae
            cur_rmse = eval_results["rmse"]
            cur_mae = eval_results["mae"]
            rmse_delta = self.best_rmse - cur_rmse  # 正值=下降
            mae_delta = self.best_mae - cur_mae    # 正值=下降
            should_save = False
            if rmse_delta > 0 and mae_delta > 0:
                # 两个都下降
                should_save = True
            elif rmse_delta > 0 and mae_delta < 0:
                # rmse下降，mae上升 → 下降幅度 > 上升幅度才保存
                should_save = rmse_delta > abs(mae_delta)
            elif rmse_delta < 0 and mae_delta > 0:
                # rmse上升，mae下降 → 下降幅度 > 上升幅度才保存
                should_save = mae_delta > abs(rmse_delta)

            if should_save:
                self.best_rmse = cur_rmse
                self.best_mae = cur_mae
                self.patience_counter = 0
                if self.is_main:
                    self._save_checkpoint(epoch)
                ddp_print(f"  -> New best! MAE={self.best_mae:.4f}, RMSE={self.best_rmse:.4f}")
            else:
                self.patience_counter += 1
                ddp_print(f"  -> No improvement, patience: {self.patience_counter}/{patience_limit}")

            # 绘制 loss 曲线（仅主进程）
            if self.is_main:
                self._plot_loss_curve()

            # 早停
            if self.patience_counter >= patience_limit:
                ddp_print(f"\nEarly stopping at epoch {epoch}")
                break

        main_print(self.is_main, f"\nTraining completed! Best MAE={self.best_mae:.4f}, RMSE={self.best_rmse:.4f}")

    def _save_checkpoint(self, epoch: int):
        """保存 best checkpoint"""
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{self.model_name}_best.pth")

        model_state = (
            self.model.module.state_dict()  # type: ignore
            if hasattr(self.model, "module")
            else self.model.state_dict()
        )

        checkpoint = {
            "epoch": epoch,
            "model_name": self.model_name,
            "model_state_dict": model_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "train_losses": self.train_losses,
            "test_losses": self.test_losses,
            "test_rmses": self.test_rmses,
            "test_maes": self.test_maes,
            "best_rmse": self.best_rmse,
            "best_mae": self.best_mae,
            "train_config": self.config,
        }
        torch.save(checkpoint, checkpoint_path)
        main_print(self.is_main, f"  Saved checkpoint: {checkpoint_path}")

    def _plot_loss_curve(self):
        """绘制并保存 loss 曲线"""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        os.makedirs(LOSS_CURVE_DIR, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        epochs_range = range(1, len(self.train_losses) + 1)

        axes[0].plot(epochs_range, self.train_losses, "b-", linewidth=1.5, label="Train Loss")
        axes[0].plot(epochs_range, self.test_losses, "r-", linewidth=1.5, label="Test Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title(f"Loss Curve ({self.model_name})")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(epochs_range, self.test_rmses, "g-", linewidth=1.5, label="Test RMSE")
        axes[1].plot(epochs_range, self.test_maes, "m-", linewidth=1.5, label="Test MAE")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Metric")
        axes[1].set_title(f"RMSE & MAE ({self.model_name})")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        info_text = f"Best MAE: {self.best_mae:.4f}\nBest RMSE: {self.best_rmse:.4f}"
        axes[1].text(
            0.98, 0.98, info_text,
            transform=axes[1].transAxes, fontsize=9,
            verticalalignment="top", horizontalalignment="right",
            fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.5),
        )

        plt.tight_layout()
        save_path = os.path.join(LOSS_CURVE_DIR, f"loss_curve_{self.model_name}.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


# ==================== 主函数 ====================

def parse_args():
    parser = argparse.ArgumentParser(description="Wind Speed Prediction Training")
    parser.add_argument("--model", type=str, default=None,
                        help=f"Model name (default: {ACTIVE_MODEL})")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override batch size")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override max epochs")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override learning rate")
    parser.add_argument("--no_amp", action="store_true",
                        help="Disable AMP mixed precision")
    parser.add_argument("--no_normalize", action="store_true",
                        help="Disable data normalization")
    parser.add_argument("--anomaly", action="store_true",
                        help="Enable autograd anomaly detection")
    return parser.parse_args()


def main():
    args = parse_args()

    # ---------- DDP 初始化 ----------
    local_rank, world_size, is_main = setup_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if args.anomaly:
        torch.autograd.set_detect_anomaly(True)
        main_print(is_main, "Autograd anomaly detection: ENABLED")

    # 确定模型名称
    model_name = args.model or ACTIVE_MODEL

    # 覆盖配置
    train_config = TRAIN_CONFIG.copy()
    if args.batch_size is not None:
        train_config["batch_size"] = args.batch_size
    if args.epochs is not None:
        train_config["epochs"] = args.epochs
    if args.lr is not None:
        train_config["learning_rate"] = args.lr
    if args.no_amp:
        train_config["use_amp"] = False

    # 日志重定向（主进程写训练日志文件，所有进程都保留控制台输出）
    tee = None
    log_file = None
    if is_main:
        os.makedirs(LOG_DIR, exist_ok=True)
        log_file = os.path.join(LOG_DIR, f"train_{model_name}.txt")
        tee = TeeOutput(log_file, mode="w")
        sys.stdout = tee
    else:
        sys.stdout = SilentOutput()

    train_start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        main_print(is_main, f"\n{'=' * 60}")
        main_print(is_main, f"Wind Speed Prediction Training")
        main_print(is_main, f"Training Date: {train_start_time}")
        main_print(is_main, f"Model: {model_name}")
        main_print(is_main, f"World size: {world_size}, Local rank: {local_rank}")
        main_print(is_main, f"{'=' * 60}")

        # 固定随机种子
        set_random_seed(DATA_CONFIG["random_seed"])

        # 加载数据（所有进程都加载完整数据集，由 DistributedSampler 分片）
        main_print(is_main, "\nLoading data...")
        effective_batch_size = get_effective_batch_size(train_config["batch_size"], PARALLEL_MODE)
        main_print(
            is_main,
            f"Batch semantics: base={train_config['batch_size']}, "
            f"effective={effective_batch_size}, mode={PARALLEL_MODE}"
        )
        train_loader, test_loader, scaler = create_data_loaders(
            data_config=DATA_CONFIG,
            batch_size=effective_batch_size,
            num_workers=train_config["num_workers"],
            apply_normalize=False,
            shuffle_split=False,
        )

        # DDP 模式下训练集用 DistributedSampler 分片；测试集保持全量，保证每个进程都完整评估一次
        train_sampler = None
        if dist.is_initialized():
            train_sampler = DistributedSampler(
                train_loader.dataset, num_replicas=world_size, rank=local_rank, shuffle=True,
            )
            train_loader = DataLoader(
                train_loader.dataset,
                batch_size=train_config["batch_size"],
                sampler=train_sampler,
                num_workers=train_config["num_workers"],
                pin_memory=True,
                drop_last=True,
            )
            test_loader = DataLoader(
                test_loader.dataset,
                batch_size=effective_batch_size,
                shuffle=False,
                num_workers=train_config["num_workers"],
                pin_memory=True,
            )

        main_print(is_main, f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")

        # 创建模型
        main_print(is_main, f"\nCreating model: {model_name}")
        model = get_model(model_name).to(device)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        main_print(is_main, f"Parameters: {total_params:,} (trainable: {trainable_params:,})")

        # 多卡并行包装
        if dist.is_initialized():
            model = DDP(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=train_config.get("find_unused_parameters", False),
                broadcast_buffers=False,
            )
            main_print(is_main, f"Using DDP on {world_size} GPUs")
        elif PARALLEL_MODE == "dp" and torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
            main_print(is_main, f"Using DataParallel on {torch.cuda.device_count()} GPUs")

        # 训练
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,  # pyright: ignore[reportArgumentType]
            train_config=train_config,
            loss_config=LOSS_CONFIG,
            model_name=model_name,
            train_sampler=train_sampler,
            is_main_process=is_main,
        )
        trainer.train()

        # 训练完成后，将最佳结果摘要插入日志文件顶部
        if is_main and log_file is not None:
            best_epoch = trainer.test_maes.index(trainer.best_mae) + 1 if trainer.test_maes else 0
            summary_line = (
                f"[Best Result] Date={train_start_time}, Model={model_name}, "
                f"Epoch={best_epoch}, MAE={trainer.best_mae:.4f}, RMSE={trainer.best_rmse:.4f}"
            )
            # 先 flush 当前日志，再读取并在顶部插入摘要
            current_tee = tee
            if current_tee is not None:
                current_tee.flush()
            with open(log_file, "r") as f:
                original_content = f.read()
            with open(log_file, "w") as f:
                f.write(summary_line + "\n")
                f.write(original_content)

    except Exception as exc:
        main_print(is_main, f"\nTraining failed: {exc}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        if is_main and tee is not None:
            sys.stdout = tee.console
            tee.close()
        cleanup_ddp()


def auto_launch():
    """
    根据 PARALLEL_MODE 自动选择启动方式：
      - "ddp": 自动用 torchrun 重新启动自身（多卡 DDP）
      - "dp":  直接运行 main()（DataParallel）
    如果已经在 torchrun 环境中或只有单卡，直接运行 main()。
    """
    already_in_torchrun = "LOCAL_RANK" in os.environ
    num_gpus = torch.cuda.device_count()

    if already_in_torchrun or num_gpus <= 1 or PARALLEL_MODE == "dp":
        main()
        return

    import subprocess
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--nproc_per_node", str(num_gpus),
        os.path.abspath(__file__),
    ] + sys.argv[1:]

    print(f"Auto-launching DDP with {num_gpus} GPUs: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    auto_launch()
