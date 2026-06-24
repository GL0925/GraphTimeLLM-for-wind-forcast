#!/usr/bin/env python3
"""
GraphTimeLLMv1 联合训练脚本。

这个脚本只面向创新模型 GraphTimeLLMv1：
  - 输入:  (B, S, T, F)
  - 输出:  (B, S, pred_len)
  - 训练时不做站点拆分
  - 仅对 batch 维做梯度累计

用法：
    python train_joint.py
    torchrun --nproc_per_node=2 train_joint.py
"""

import argparse
import os
import random
import sys
import time
from contextlib import nullcontext
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from config import PARALLEL_MODE

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tqdm import tqdm

from config import (
    ACTIVE_MODEL,
    CHECKPOINT_DIR,
    DATA_CONFIG,
    JOINT_TRAIN_CONFIG,
    LOG_DIR,
    LOSS_CONFIG,
    LOSS_CURVE_DIR,
    get_model,
)
from utils.dataset import create_data_loaders


def setup_ddp():
    """初始化 DDP，返回 (local_rank, world_size, is_main_process)。"""
    if "LOCAL_RANK" not in os.environ:
        return 0, 1, True

    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    return local_rank, world_size, local_rank == 0


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def rank0_print(is_main: bool, *args, **kwargs):
    if is_main:
        print(*args, **kwargs)


def ddp_print(*args, **kwargs):
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    print(*args, **kwargs)


def ddp_all_print(*args, **kwargs):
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
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return True

    loss_tensor = torch.tensor([loss_value], device=device, dtype=torch.float64)
    gathered = [torch.zeros_like(loss_tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, loss_tensor)
    reference = gathered[0]
    return all(torch.isclose(t, reference, atol=atol, rtol=0.0).item() for t in gathered[1:])


def set_random_seed(seed: int, is_main: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rank0_print(is_main, f"Random seed fixed to {seed}")


def get_effective_batch_size(base_batch_size: int, parallel_mode: str) -> int:
    if parallel_mode == "dp":
        gpu_count = torch.cuda.device_count()
        if gpu_count > 1:
            return base_batch_size * gpu_count
    return base_batch_size


class TeeOutput:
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

    def close(self):
        self.file.close()


class SilentOutput:
    def write(self, message: str):
        pass

    def flush(self):
        pass

    def close(self):
        pass


def get_loss_function(loss_config: dict) -> nn.Module:
    loss_type = loss_config.get("loss_type", "mse")
    if loss_type == "mse":
        return nn.MSELoss()
    if loss_type == "mae":
        return nn.L1Loss()
    if loss_type == "huber":
        return nn.HuberLoss(delta=loss_config.get("huber_delta", 1.0))
    raise ValueError(f"未知损失函数: {loss_type}，可选: mse / mae / huber")


class GraphTimeLLMv1Trainer:
    """GraphTimeLLMv1 联合训练器。"""

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        test_loader,
        device: torch.device,
        train_config: dict,
        loss_config: dict,
        model_name: str,
        train_sampler: DistributedSampler | None = None,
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

        raw_model = model.module if hasattr(model, "module") else model
        self.feature_names: list[str] = getattr(raw_model, "feature_names", ["Wspd"])
        ddp_print(f"Model feature_names: {self.feature_names}")

        self.loss_fn = get_loss_function(loss_config)
        ddp_print(f"Loss function: {loss_config.get('loss_type', 'mse')}")

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=train_config["learning_rate"],
            weight_decay=train_config["weight_decay"],
        )

        self.scheduler_type = train_config.get("scheduler_type", "cosine")
        self.scheduler = self._create_scheduler()
        ddp_print(f"Scheduler: {self.scheduler_type}")

        self.use_amp = train_config.get("use_amp", True) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)  # type: ignore
        rank0_print(self.is_main, f"AMP mixed precision: {'ENABLED' if self.use_amp else 'DISABLED'}")
        rank0_print(self.is_main, f"Joint train mode: {self.model_name}")
        rank0_print(self.is_main, f"Batch accumulation: {self.batch_accum_steps}")

        self.train_losses: list[float] = []
        self.test_losses: list[float] = []
        self.test_rmses: list[float] = []
        self.test_maes: list[float] = []
        self.best_rmse = float("inf")
        self.best_mae = float("inf")
        self.patience_counter = 0

    def _create_scheduler(self):
        scheduler_type = self.scheduler_type
        config = self.config

        if scheduler_type == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=config.get("scheduler_factor", 0.5),
                patience=config.get("scheduler_patience", 5),
            )
        if scheduler_type == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config.get("cosine_T_max", config["epochs"]),
                eta_min=config.get("cosine_eta_min", 1e-6),
            )
        if scheduler_type == "exponential":
            return optim.lr_scheduler.ExponentialLR(
                self.optimizer,
                gamma=config.get("exponential_gamma", 0.95),
            )
        raise ValueError(f"未知调度器: {scheduler_type}，可选: plateau / cosine / exponential")

    def _build_model_batch(self, batch):
        """把 batch 拼成 [B, S, T, F] 输入和 [B, S, pred_len] 标签。"""
        features_input = torch.stack(
            [batch[f"{name}_before"] for name in self.feature_names], dim=-1
        ).to(self.device)
        target = batch[f"{self.feature_names[0]}_next"].to(self.device)

        expected_stations = DATA_CONFIG.get("num_stations")
        if expected_stations is not None and features_input.shape[1] != expected_stations:
            raise ValueError(
                f"GraphTimeLLMv1 联合训练收到的站点数 {features_input.shape[1]} 与 DATA_CONFIG['num_stations']={expected_stations} 不一致"
            )

        return features_input, target

    def _is_last_batch_in_accum_window(self, batch_idx: int, total_batches: int) -> bool:
        return ((batch_idx + 1) % self.batch_accum_steps == 0) or (batch_idx + 1 == total_batches)

    def train_epoch(self, epoch: int) -> tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        start_time = time.time()

        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)

        disable_tqdm = not self.is_main
        progress_bar = tqdm(self.train_loader, desc="Training", leave=False, disable=disable_tqdm)
        total_train_batches = len(self.train_loader)

        for batch_idx, batch in enumerate(progress_bar):
            features_input, target = self._build_model_batch(batch)

            if batch_idx % self.batch_accum_steps == 0:
                self.optimizer.zero_grad(set_to_none=True)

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
        epochs = self.config["epochs"]
        patience_limit = self.config["early_stop_patience"]

        rank0_print(self.is_main, f"Start training: {self.model_name}")
        rank0_print(self.is_main, f"Device: {self.device}, Epochs: {epochs}, Early stop patience: {patience_limit}")
        rank0_print(self.is_main, f"LR: {self.config['learning_rate']}, Weight decay: {self.config['weight_decay']}")
        rank0_print(self.is_main, f"DDP: {'ENABLED' if dist.is_initialized() else 'DISABLED'}")
        rank0_print(self.is_main, f"{'=' * 60}\n")

        for epoch in range(1, epochs + 1):
            train_loss, train_time = self.train_epoch(epoch)
            self.train_losses.append(train_loss)

            eval_results = self.evaluate()
            self.test_losses.append(eval_results["loss"])
            self.test_rmses.append(eval_results["rmse"])
            self.test_maes.append(eval_results["mae"])

            current_lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler_type == "plateau":
                self.scheduler.step(eval_results["loss"])
            else:
                self.scheduler.step()  # type: ignore

            loss_consistent = ddp_test_loss_consistent(eval_results["loss"], self.device)
            if self.is_main:
                status_text = "normal" if loss_consistent else "diverged"
                print(f"[rank0] Epoch {epoch}/{epochs}: Test loss equal--->{status_text}, LR={current_lr:.1e}")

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

            if self.is_main:
                self._plot_loss_curve()

            if self.patience_counter >= patience_limit:
                ddp_print(f"\nEarly stopping at epoch {epoch}")
                break

        rank0_print(self.is_main, f"\nTraining completed! Best MAE={self.best_mae:.4f}, RMSE={self.best_rmse:.4f}")

    def _save_checkpoint(self, epoch: int):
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
        rank0_print(self.is_main, f"  Saved checkpoint: {checkpoint_path}")

    def _plot_loss_curve(self):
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
            0.98,
            0.98,
            info_text,
            transform=axes[1].transAxes,
            fontsize=9,
            verticalalignment="top",
            horizontalalignment="right",
            fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.5),
        )

        plt.tight_layout()
        save_path = os.path.join(LOSS_CURVE_DIR, f"loss_curve_{self.model_name}.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="GraphTimeLLMv1 Joint Training")
    parser.add_argument("--model", type=str, default=None, help="Override model name (default: ACTIVE_MODEL in config)")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--no_amp", action="store_true", help="Disable AMP mixed precision")
    return parser.parse_args()


def main():
    args = parse_args()

    local_rank, world_size, is_main = setup_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    model_name = args.model or ACTIVE_MODEL
    if not model_name.startswith("GraphTimeLLM"):
        raise ValueError(f"这个脚本只用于 GraphTimeLLM 系列模型，当前收到: {model_name}")

    train_config = JOINT_TRAIN_CONFIG.copy()
    if args.batch_size is not None:
        train_config["batch_size"] = args.batch_size
    if args.epochs is not None:
        train_config["epochs"] = args.epochs
    if args.lr is not None:
        train_config["learning_rate"] = args.lr
    if args.no_amp:
        train_config["use_amp"] = False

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
        rank0_print(is_main, f"\n{'=' * 60}")
        rank0_print(is_main, f"{model_name} Joint Training")
        rank0_print(is_main, f"Training Date: {train_start_time}")
        rank0_print(is_main, f"Model: {model_name}")
        rank0_print(is_main, f"World size: {world_size}, Local rank: {local_rank}")
        rank0_print(is_main, f"Station count source: DATA_CONFIG['num_stations'] = {DATA_CONFIG['num_stations']}")
        rank0_print(is_main, f"{'=' * 60}")

        set_random_seed(DATA_CONFIG["random_seed"], is_main)

        rank0_print(is_main, "\nLoading data...")
        effective_batch_size = get_effective_batch_size(train_config["batch_size"], PARALLEL_MODE)
        rank0_print(
            is_main,
            f"Batch semantics: base={train_config['batch_size']}, effective={effective_batch_size}, mode={PARALLEL_MODE}",
        )

        train_loader, test_loader, _ = create_data_loaders(
            data_config=DATA_CONFIG,
            batch_size=train_config["batch_size"],
            num_workers=train_config["num_workers"],
            apply_normalize=False,
            shuffle_split=False,
            rank=local_rank,
            world_size=world_size,
        )

        # DataLoader 内部已创建 DistributedSampler（如果 world_size>1）
        # 提取出来给 trainer 在每个 epoch 调 set_epoch
        train_sampler = getattr(train_loader, "sampler", None)

        rank0_print(is_main, f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")

        rank0_print(is_main, f"\nCreating model: {model_name}")
        model = get_model(model_name).to(device)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        rank0_print(is_main, f"Parameters: {total_params:,} (trainable: {trainable_params:,})")

        if dist.is_initialized():
            model = DDP(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True,
            )
            rank0_print(is_main, f"Using DDP on {world_size} GPUs")
        elif PARALLEL_MODE == "dp" and torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
            rank0_print(is_main, f"Using DataParallel on {torch.cuda.device_count()} GPUs")

        trainer = GraphTimeLLMv1Trainer(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            train_config=train_config,
            loss_config=LOSS_CONFIG,
            model_name=model_name,
            train_sampler=train_sampler,
            is_main_process=is_main,
        )
        trainer.train()

        if is_main and log_file is not None:
            best_epoch = trainer.test_maes.index(trainer.best_mae) + 1 if trainer.test_maes else 0
            summary_line = (
                f"[Best Result] Date={train_start_time}, Model={model_name}, "
                f"Epoch={best_epoch}, MAE={trainer.best_mae:.4f}, RMSE={trainer.best_rmse:.4f}"
            )
            if tee is not None:
                tee.flush()
            with open(log_file, "r") as f:
                original_content = f.read()
            with open(log_file, "w") as f:
                f.write(summary_line + "\n")
                f.write(original_content)

    except Exception as exc:
        rank0_print(is_main, f"\nTraining failed: {exc}")
        import traceback

        traceback.print_exc()
        raise
    finally:
        if is_main and tee is not None:
            sys.stdout = tee.console
            tee.close()
        cleanup_ddp()


def auto_launch():
    already_in_torchrun = "LOCAL_RANK" in os.environ
    num_gpus = torch.cuda.device_count()

    if already_in_torchrun or num_gpus <= 1 or PARALLEL_MODE == "dp":
        main()
        return

    import subprocess

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        str(num_gpus),
        os.path.abspath(__file__),
    ] + sys.argv[1:]

    print(f"Auto-launching DDP with {num_gpus} GPUs: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    auto_launch()
