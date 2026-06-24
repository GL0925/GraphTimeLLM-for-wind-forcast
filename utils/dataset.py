#!/usr/bin/env python3
"""
风速预测项目 - 数据集类

支持三种数据加载方式：
  1. npz 格式（已切好的 input_wind / output_wind）
  2. npy 原始格式（多站点 npy 文件，滑动窗口切分）
  3. clean npz 格式（wind_data_clean.npz，按星期切分天数 + 独立滑窗，无数据泄漏）

数据集接口（clean npz 模式）：
  __getitem__ 返回 dict，包含所有特征的 _before / _next：
    - "Wspd_before":  (num_stations, seq_length)   历史风速
    - "Wspd_next":    (num_stations, pred_length)   未来风速
    - "Wdir_before":  (num_stations, seq_length)   历史风向
    - "Wdir_next":    (num_stations, pred_length)   未来风向
    - ... 共 10 个特征，全部返回
  模型通过 self.feature_names 决定使用哪些特征，由 train/inference 从 batch 中按特征名构建 dict
"""

import os
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple, Optional, List

# 特征名称列表，与 wind_data_clean.npz 中的 feature_names 一致
FEATURE_NAMES = ["Wspd", "Wdir", "Etmp", "Itmp", "Ndir", "Pab1", "Pab2", "Pab3", "Prtv", "Patv"]
_FEATURE_SUMMARY_PRINTED = False


class WindDataset(Dataset):
    """
    风速预测数据集，按特征字段返回。

    根据 config 中指定的特征名列表，返回对应特征的 _before / _next 序列。
    同时保留 input_wind / output_wind 兼容旧模型接口（指向第一个特征）。
    """

    def __init__(
        self,
        data_before: np.ndarray,
        data_next: np.ndarray,
        all_feature_names: List[str],
    ):
        """
        Args:
            data_before:      (N, num_stations, seq_length, num_features) 历史序列
            data_next:        (N, num_stations, pred_length, num_features) 未来序列
            all_feature_names: 所有特征名称列表（与最后一维对应），Dataset 返回全部特征
        """
        assert len(data_before) == len(data_next), \
            f"data_before ({len(data_before)}) 和 data_next ({len(data_next)}) 样本数不一致"
        self.data_before = data_before.astype(np.float32)
        self.data_next = data_next.astype(np.float32)

        # 返回所有特征，建立 特征名 → 索引 的映射
        self.feature_indices: List[Tuple[str, int]] = [
            (name, idx) for idx, name in enumerate(all_feature_names)
        ]

        global _FEATURE_SUMMARY_PRINTED
        if not _FEATURE_SUMMARY_PRINTED and (not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0):
            print(f"  WindDataset: returning {len(self.feature_indices)} features: "
                  f"{[name for name, _ in self.feature_indices]}")
            _FEATURE_SUMMARY_PRINTED = True

    def __len__(self) -> int:
        return len(self.data_before)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        before = self.data_before[index]  # (num_stations, seq_length, num_features)
        after = self.data_next[index]     # (num_stations, pred_length, num_features)

        result = {}

        # 按 config 指定的特征名返回，每个特征 shape: (num_stations, seq/pred_length)
        for feat_name, feat_idx in self.feature_indices:
            result[f"{feat_name}_before"] = torch.from_numpy(before[:, :, feat_idx])  # (S, T)
            result[f"{feat_name}_next"] = torch.from_numpy(after[:, :, feat_idx])     # (S, T)

        return result

def load_npz_data(file_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    从 npz 文件加载数据。

    npz 文件需包含：
      - input_wind:  (N, ..., seq_length)
      - output_wind: (N, ..., pred_length)

    Returns:
        (input_wind, output_wind) 两个 numpy 数组
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据文件不存在: {file_path}")

    data = np.load(file_path)
    required_keys = ["input_wind", "output_wind"]
    for key in required_keys:
        if key not in data:
            available = list(data.keys())
            raise KeyError(f"npz 文件缺少字段 '{key}'，可用字段: {available}")

    input_wind = data["input_wind"]
    output_wind = data["output_wind"]
    print(f"Loaded npz data: input_wind {input_wind.shape}, output_wind {output_wind.shape}")
    return input_wind, output_wind


def load_npy_multi_station(
    station_ids: List[int],
    data_dir: str,
    seq_length: int,
    pred_length: int,
    feature_index: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    从多个站点的 npy 文件加载数据，拼接后用滑动窗口切分。

    每个 npy 文件格式: (num_features, num_timesteps)
    拼接后: (num_stations, num_timesteps)
    滑动窗口切分为: input (num_stations, seq_length), output (num_stations, pred_length)

    Args:
        station_ids: 站点编号列表
        data_dir: npy 文件所在目录
        seq_length: 输入序列长度
        pred_length: 预测序列长度
        feature_index: 使用第几个特征（默认 0 = 风速）

    Returns:
        (input_wind, output_wind): 分别为 (N, num_stations, seq_length) 和 (N, num_stations, pred_length)
    """
    arrays = []
    for station_id in station_ids:
        file_path = os.path.join(data_dir, f"turbine_{station_id}.npy")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"站点数据文件不存在: {file_path}")
        station_data = np.load(file_path)
        arrays.append(station_data[feature_index, :].reshape(1, -1))

    combined = np.concatenate(arrays, axis=0)  # (num_stations, num_timesteps)
    print(f"Combined multi-station data: {combined.shape}")

    total_length = combined.shape[1]
    window_size = seq_length + pred_length

    input_list = []
    output_list = []
    for start in range(0, total_length - window_size + 1):
        input_list.append(combined[:, start:start + seq_length])
        output_list.append(combined[:, start + seq_length:start + window_size])

    input_wind = np.array(input_list)   # (N, num_stations, seq_length)
    output_wind = np.array(output_list)  # (N, num_stations, pred_length)
    print(f"Sliding window: {len(input_wind)} samples, "
          f"input {input_wind.shape}, output {output_wind.shape}")
    return input_wind, output_wind


def normalize_data(
    train_input: np.ndarray,
    train_output: np.ndarray,
    test_input: np.ndarray,
    test_output: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    使用训练集的统计量对所有数据进行 StandardScaler 归一化。

    支持任意维度，归一化沿最后一个轴展开后进行。

    Returns:
        (train_input, train_output, test_input, test_output, scaler)
    """
    original_shape = train_input.shape
    flat_dim = int(np.prod(original_shape[1:]))  # 除 batch 外的所有维度

    scaler = StandardScaler()
    scaler.fit(train_input.reshape(-1, flat_dim))

    train_input = scaler.transform(train_input.reshape(-1, flat_dim)).reshape(original_shape)  # pyright: ignore[reportAttributeAccessIssue]
    test_input = scaler.transform(test_input.reshape(-1, flat_dim)).reshape(  # pyright: ignore[reportAttributeAccessIssue]
        (test_input.shape[0],) + original_shape[1:]
    )

    # output 也用相同 scaler 归一化（假设 input/output 同一特征空间）
    output_shape = train_output.shape
    flat_dim_out = int(np.prod(output_shape[1:]))
    train_output = scaler.transform(train_output.reshape(-1, flat_dim_out)).reshape(output_shape)  # pyright: ignore[reportAttributeAccessIssue]
    test_output = scaler.transform(test_output.reshape(-1, flat_dim_out)).reshape(  # pyright: ignore[reportAttributeAccessIssue]
        (test_output.shape[0],) + output_shape[1:]
    )

    return train_input, train_output, test_input, test_output, scaler


def split_data(
    input_wind: np.ndarray,
    output_wind: np.ndarray,
    train_ratio: float = 0.8,
    random_seed: int = 42,
    shuffle: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    按比例划分训练集和测试集。

    Args:
        input_wind: (N, ...) 输入数据
        output_wind: (N, ...) 输出数据
        train_ratio: 训练集比例
        random_seed: 随机种子
        shuffle: 是否打乱（时序数据建议设为 False）

    Returns:
        (train_input, train_output, test_input, test_output)
    """
    num_samples = len(input_wind)
    indices = np.arange(num_samples)

    if shuffle:
        rng = np.random.RandomState(random_seed)
        rng.shuffle(indices)

    split_point = int(num_samples * train_ratio)
    train_indices = indices[:split_point]
    test_indices = indices[split_point:]

    return (
        input_wind[train_indices],
        output_wind[train_indices],
        input_wind[test_indices],
        output_wind[test_indices],
    )


def split_days_by_week(
    total_days: int,
    cycle_length: int = 7,
    test_days_per_cycle: int = 1,
) -> Tuple[List[int], List[int]]:
    """
    按星期周期切分天数为训练天和测试天。

    每个周期中前 (cycle_length - test_days_per_cycle) 天为训练，
    最后 test_days_per_cycle 天为测试。

    Args:
        total_days: 总天数（从 1 开始编号）
        cycle_length: 周期长度（默认 7 天一周）
        test_days_per_cycle: 每个周期中用于测试的天数

    Returns:
        (train_days, test_days): 天数编号列表（从 1 开始）
    """
    train_days_per_cycle = cycle_length - test_days_per_cycle
    train_days = []
    test_days = []

    for day in range(1, total_days + 1):
        position_in_cycle = (day - 1) % cycle_length
        if position_in_cycle < train_days_per_cycle:
            train_days.append(day)
        else:
            test_days.append(day)

    return train_days, test_days


def sliding_window_on_segments(
    series: np.ndarray,
    day_indices: List[int],
    steps_per_day: int,
    seq_length: int,
    pred_length: int,
    slide_step: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    在多个连续天段上独立执行滑动窗口切分。

    将 day_indices 拆分为若干连续段，每段内部独立滑窗，
    窗口不会跨越不连续的天边界。

    Args:
        series: (num_stations, total_timesteps, num_features) 完整时间序列
        day_indices: 天数编号列表（从 1 开始），如 [1,2,3,4,5,6, 8,9,...]
        steps_per_day: 每天的时间步数（144）
        seq_length: 输入序列长度
        pred_length: 预测序列长度
        slide_step: 滑动步长（训练集固定为 1，测试集可自定义）

    Returns:
        (data_before, data_next):
          data_before (N, num_stations, seq_length, num_features)
          data_next   (N, num_stations, pred_length, num_features)
    """
    window_size = seq_length + pred_length

    # 将天数列表拆分为连续段，如 [1,2,3,4,5,6, 8,9,10,11,12,13] → [[1..6], [8..13]]
    segments = []
    current_segment = [day_indices[0]]
    for i in range(1, len(day_indices)):
        if day_indices[i] == day_indices[i - 1] + 1:
            current_segment.append(day_indices[i])
        else:
            segments.append(current_segment)
            current_segment = [day_indices[i]]
    segments.append(current_segment)

    # 第一遍：统计总窗口数，预分配数组
    total_windows = 0
    seg_meta = []  # (start_step, end_step, num_windows) 缓存起来避免重复计算
    for segment in segments:
        start_step = (segment[0] - 1) * steps_per_day
        end_step = segment[-1] * steps_per_day
        segment_steps = end_step - start_step
        if segment_steps >= window_size:
            n = (segment_steps - window_size) // slide_step + 1
            seg_meta.append((start_step, end_step, n))
            total_windows += n
        else:
            seg_meta.append((start_step, end_step, 0))

    if total_windows == 0:
        empty_before = np.empty((0, series.shape[0], seq_length, series.shape[-1]), dtype=np.float32)
        empty_next = np.empty((0, series.shape[0], pred_length, series.shape[-1]), dtype=np.float32)
        return empty_before, empty_next

    # 第二遍：直接填入预分配数组，避免 list + np.array() 转换开销
    data_before = np.empty((total_windows, series.shape[0], seq_length, series.shape[-1]), dtype=np.float32)
    data_next = np.empty((total_windows, series.shape[0], pred_length, series.shape[-1]), dtype=np.float32)

    idx = 0
    for (start_step, end_step, n), segment in zip(seg_meta, segments):
        if n == 0:
            continue
        segment_data = series[:, start_step:end_step, :]
        segment_steps = segment_data.shape[1]
        end_range = segment_steps - window_size + 1

        for start in range(0, end_range, slide_step):
            data_before[idx] = segment_data[:, start:start + seq_length, :]
            data_next[idx] = segment_data[:, start + seq_length:start + window_size, :]
            idx += 1

    return data_before, data_next


def load_clean_npz_weekly(
    file_path: str,
    seq_length: int,
    pred_length: int,
    cycle_length: int = 14,
    test_days_per_cycle: int = 4,
    train_slide_step: int = 1,
    test_slide_step: int = 1,
    max_stations: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    从 wind_data_clean.npz 加载数据，按周期切分天数后独立滑窗，保留所有特征。

    流程：
      1. 加载 npz → (num_stations, total_timesteps, num_features)
      2. 按周期划分训练天和测试天
      3. 训练天连续段内滑窗（步长=1）→ 训练样本
      4. 测试天连续段内滑窗（步长=test_slide_step）→ 测试样本

    Args:
        file_path: wind_data_clean.npz 路径
        seq_length: 输入序列长度
        pred_length: 预测序列长度
        cycle_length: 周期长度（默认 14）
        test_days_per_cycle: 每周期测试天数（默认 4）
        test_slide_step: 测试集滑动步长（默认 1）

    Returns:
        (train_before, train_next, test_before, test_next, feature_names)
        train_before/test_before: (N, num_stations, seq_length, num_features)
        train_next/test_next:     (N, num_stations, pred_length, num_features)
        feature_names: 特征名称列表
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据文件不存在: {file_path}")

    npz = np.load(file_path, allow_pickle=True)
    data = npz["data"]              # (num_stations, total_timesteps, num_features)
    days = npz["days"]              # (total_timesteps,)
    feature_names = list(npz["feature_names"])

    if max_stations is not None and max_stations > 0:
        if max_stations < data.shape[0]:
            data = data[:max_stations]

    num_stations, total_timesteps, num_features = data.shape
    total_days = int(days.max())
    steps_per_day = total_timesteps // total_days

    print(f"Loaded clean npz: {data.shape} "
          f"({num_stations} stations, {total_timesteps} steps, {num_features} features)")
    print(f"Total days: {total_days}, steps per day: {steps_per_day}")

    # 按周期切分天数
    train_days, test_days = split_days_by_week(total_days, cycle_length, test_days_per_cycle)
    print(f"Weekly split: {len(train_days)} train days, {len(test_days)} test days "
          f"(cycle={cycle_length}, test_per_cycle={test_days_per_cycle})")

    # 训练集：滑动步长可自定义
    train_before, train_next = sliding_window_on_segments(
        data, train_days, steps_per_day, seq_length, pred_length, slide_step=train_slide_step,
    )
    # 测试集：滑动步长可自定义
    test_before, test_next = sliding_window_on_segments(
        data, test_days, steps_per_day, seq_length, pred_length, slide_step=test_slide_step,
    )

    print(f"Train samples: {len(train_before)}, "
          f"before {train_before.shape}, next {train_next.shape}")
    print(f"Test samples:  {len(test_before)}, "
          f"before {test_before.shape}, next {test_next.shape}")
    print(f"Train slide_step={train_slide_step}, Test slide_step={test_slide_step}")

    return train_before, train_next, test_before, test_next, feature_names


DATA_DIR = os.path.dirname(os.path.abspath(__file__)) + "/../data"


def _cache_path(data_config: dict) -> str:
    """根据配置参数生成缓存 npz 文件名，确保参数变了就自动重建。"""
    sta = data_config.get("num_stations", 64)
    seq = data_config["seq_length"]
    pred = data_config["pred_length"]
    cyc = data_config.get("cycle_length", 14)
    tpc = data_config.get("test_days_per_cycle", 4)
    tss = data_config.get("train_slide_step", 1)
    tts = data_config.get("test_slide_step", 1)
    return os.path.join(
        DATA_DIR,
        f"processed_S{sta}_L{seq}_P{pred}_C{cyc}_T{tpc}_ts{tss}_tt{tts}.npz",
    )


def load_clean_npz_weekly_cached(
    data_config: dict,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """带缓存的加载：npz 存在就直接读，不存在就生成了再存。

    参数全部从 data_config 取，避免手动传参出错。
    缓存文件名编码了所有影响输出的参数，改任一参数自动重建。
    """
    cache_file = _cache_path(data_config)

    if os.path.exists(cache_file):
        if verbose:
            print(f"  Loading cached data: {cache_file}")
        cached = np.load(cache_file, allow_pickle=True)
        return (
            cached["train_before"],
            cached["train_next"],
            cached["test_before"],
            cached["test_next"],
            list(cached["feature_names"]),
        )

    # 没有缓存，调用原始处理函数
    if verbose:
        print(f"  Processing data... (cache: {cache_file})")
    data_file = data_config["data_file"]
    result = load_clean_npz_weekly(
        file_path=data_file,
        seq_length=data_config["seq_length"],
        pred_length=data_config["pred_length"],
        cycle_length=data_config.get("cycle_length", 14),
        test_days_per_cycle=data_config.get("test_days_per_cycle", 4),
        train_slide_step=data_config.get("train_slide_step", 1),
        test_slide_step=data_config.get("test_slide_step", 1),
        max_stations=data_config.get("num_stations", None),
    )
    train_before, train_next, test_before, test_next, feature_names = result

    # 保存缓存（无压缩，加载快）
    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez(
        cache_file,
        train_before=train_before,
        train_next=train_next,
        test_before=test_before,
        test_next=test_next,
        feature_names=feature_names,
    )
    if verbose:
        print(f"  Cached saved: {cache_file}")

    return result


def create_data_loaders(
    data_config: dict,
    batch_size: int,
    num_workers: int = 4,
    apply_normalize: bool = True,
    shuffle_split: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> Tuple[DataLoader, DataLoader, Optional[StandardScaler]]:
    """
    一站式创建训练和测试 DataLoader。

    根据 data_config 中的 split_mode 选择数据划分方式：
      - "weekly": 按周期切分天数 + 独立滑窗，保留所有特征（推荐）
      - "ratio":  先滑窗再按比例划分（旧方式，仅向后兼容）

    当 world_size > 1 时，训练集自动使用 DistributedSampler 分片。

    Args:
        data_config: DATA_CONFIG 字典
        batch_size: 批大小
        num_workers: DataLoader 工作进程数
        apply_normalize: 是否归一化
        shuffle_split: 划分数据集时是否打乱
        rank: 当前 DDP 进程 ID
        world_size: DDP 总进程数（1 = 非 DDP）

    Returns:
        (train_loader, test_loader, scaler)
    """
    data_file = data_config["data_file"]
    split_mode = data_config.get("split_mode", "weekly")
    num_stations = data_config.get("num_stations", None)

    if split_mode == "weekly":
        train_before, train_next, test_before, test_next, feature_names = load_clean_npz_weekly_cached(
            data_config=data_config, verbose=True,
        )

        print(f"Train: {len(train_before)} samples, Test: {len(test_before)} samples")

        # 归一化：基于训练集的统计量，对所有特征统一归一化
        scaler = None
        if apply_normalize:
            # 展平为 (N * num_stations * seq_length, num_features) 来 fit scaler
            num_features = train_before.shape[-1]
            scaler = StandardScaler()
            scaler.fit(train_before.reshape(-1, num_features))

            train_before = scaler.transform(
                train_before.reshape(-1, num_features)
            ).reshape(train_before.shape).astype(np.float32)#type: ignore
            train_next = scaler.transform(
                train_next.reshape(-1, num_features)
            ).reshape(train_next.shape).astype(np.float32)#type: ignore
            test_before = scaler.transform(
                test_before.reshape(-1, num_features)
            ).reshape(test_before.shape).astype(np.float32)#type: ignore
            test_next = scaler.transform(
                test_next.reshape(-1, num_features)
            ).reshape(test_next.shape).astype(np.float32)#type: ignore
            print("Data normalized with StandardScaler (per-feature)")

        train_dataset = WindDataset(train_before, train_next, feature_names)
        test_dataset = WindDataset(test_before, test_next, feature_names)

    elif split_mode == "ratio":
        if data_file.endswith(".npz"):
            npz = np.load(data_file, allow_pickle=True)

            if "data" in npz:
                # clean npz 格式：先按时间比例划分，再各自独立滑窗（避免数据泄露）
                data = npz["data"]  # (num_stations, total_timesteps, num_features)
                feature_names = list(npz["feature_names"])
                if num_stations is not None and num_stations > 0 and num_stations < data.shape[0]:
                    data = data[:num_stations]
                num_stations, total_timesteps, num_features = data.shape
                seq_length = data_config["seq_length"]
                pred_length = data_config["pred_length"]
                window_size = seq_length + pred_length
                train_ratio = data_config.get("train_ratio", 0.8)

                print(f"Loaded clean npz: {data.shape} "
                      f"({num_stations} stations, {total_timesteps} steps, {num_features} features)")

                # 1. 先按时间比例划分原始时间序列
                split_step = int(total_timesteps * train_ratio)
                train_data = data[:, :split_step, :]       # (S, split_step, F)
                test_data = data[:, split_step:, :]         # (S, total-split_step, F)

                print(f"Time split: train steps={split_step}, test steps={total_timesteps - split_step}")

                # 2. 各自独立滑窗，彻底无泄露
                train_slide = data_config.get("train_slide_step", 1)
                test_slide = data_config.get("test_slide_step", 1)

                def sliding_window(segment, seq_len, pred_len, step=1):
                    win = seq_len + pred_len
                    num_steps = segment.shape[1]
                    before_list, next_list = [], []
                    for start in range(0, num_steps - win + 1, step):
                        before_list.append(segment[:, start:start + seq_len, :])
                        next_list.append(segment[:, start + seq_len:start + win, :])
                    return (np.array(before_list, dtype=np.float32),
                            np.array(next_list, dtype=np.float32))

                train_before, train_next = sliding_window(train_data, seq_length, pred_length, step=train_slide)
                test_before, test_next = sliding_window(test_data, seq_length, pred_length, step=test_slide)

            elif "input_wind" in npz:
                # 旧格式：已切好的 input_wind / output_wind
                input_wind = npz["input_wind"]
                output_wind = npz["output_wind"]
                feature_names = [FEATURE_NAMES[0]]

                total_samples = len(input_wind)
                train_ratio = data_config.get("train_ratio", 0.8)
                split_idx = int(total_samples * train_ratio)

                train_before = input_wind[:split_idx]
                train_next = output_wind[:split_idx]
                test_before = input_wind[split_idx:]
                test_next = output_wind[split_idx:]

                # 包装为 4D 格式
                if train_before.ndim == 3:
                    train_before = train_before[:, :, :, np.newaxis]
                    train_next = train_next[:, :, :, np.newaxis]
                    test_before = test_before[:, :, :, np.newaxis]
                    test_next = test_next[:, :, :, np.newaxis]
            else:
                available = list(npz.keys())
                raise KeyError(f"npz 文件缺少 'data' 或 'input_wind' 字段，可用字段: {available}")
        else:
            station_ids = data_config.get("station_ids", list(range(1, 17)))
            input_wind, output_wind = load_npy_multi_station(
                station_ids=station_ids,
                data_dir=data_file,
                seq_length=data_config["seq_length"],
                pred_length=data_config["pred_length"],
            )
            feature_names = [FEATURE_NAMES[0]]

            total_samples = len(input_wind)
            train_ratio = data_config.get("train_ratio", 0.8)
            split_idx = int(total_samples * train_ratio)

            train_before = input_wind[:split_idx]
            train_next = output_wind[:split_idx]
            test_before = input_wind[split_idx:]
            test_next = output_wind[split_idx:]

            if train_before.ndim == 3:
                train_before = train_before[:, :, :, np.newaxis]
                train_next = train_next[:, :, :, np.newaxis]
                test_before = test_before[:, :, :, np.newaxis]
                test_next = test_next[:, :, :, np.newaxis]

        print(f"Ratio split: Train {len(train_before)} samples, Test {len(test_before)} samples")

        scaler = None
        if apply_normalize:
            num_features = train_before.shape[-1]
            scaler = StandardScaler()
            scaler.fit(train_before.reshape(-1, num_features))

            train_before = scaler.transform(
                train_before.reshape(-1, num_features)
            ).reshape(train_before.shape).astype(np.float32)# pyright: ignore[reportAttributeAccessIssue]
            train_next = scaler.transform(
                train_next.reshape(-1, num_features)
            ).reshape(train_next.shape).astype(np.float32)  # pyright: ignore[reportAttributeAccessIssue]
            test_before = scaler.transform(
                test_before.reshape(-1, num_features)
            ).reshape(test_before.shape).astype(np.float32)# pyright: ignore[reportAttributeAccessIssue]
            test_next = scaler.transform(
                test_next.reshape(-1, num_features)
            ).reshape(test_next.shape).astype(np.float32)# pyright: ignore[reportAttributeAccessIssue]
            print("Data normalized with StandardScaler (per-feature)")

        train_dataset = WindDataset(train_before, train_next, feature_names)
        test_dataset = WindDataset(test_before, test_next, feature_names)
    else:
        raise ValueError(f"未知 split_mode: {split_mode}，可选: weekly / ratio")

    # DDP 模式下训练集用 DistributedSampler 分片，测试集各 rank 跑全量
    if world_size > 1:
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank, shuffle=True,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader, scaler
