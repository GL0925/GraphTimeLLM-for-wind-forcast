#!/usr/bin/env python3
"""
数据集分析脚本 — 生成简洁的分析报告

分析内容:
  1. 数据概览（站点数、时间步、特征）
  2. 站点坐标统计
  3. 各特征统计摘要
  4. 缺失值 & 异常值检查
  5. 特征相关性分析
  6. 时序特性分析（自相关、平稳性）
  7. 站点间相关性
  8. 训练/测试分布对比（weekly 模式）
"""

import os
import sys
import csv
import numpy as np

# 路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
NPZ_FILE = os.path.join(DATA_DIR, "wind_data_clean.npz")
COORD_CSV = os.path.join(DATA_DIR, "sdwpf_baidukddcup2022_turb_location.CSV")
REPORT_FILE = os.path.join(DATA_DIR, "data_analysis_report.txt")


def load_coords(csv_path):
    """从 CSV 加载站点坐标，返回 {turb_id: (x, y)}"""
    coord_map = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            coord_map[int(row["TurbID"])] = (float(row["x"]), float(row["y"]))
    return coord_map


def load_station_lookup(npz_path=NPZ_FILE, csv_path=COORD_CSV):
    """按 npz 中的站点顺序，返回每个站点的原始 TurbID 和坐标信息。"""
    npz = np.load(npz_path, allow_pickle=True)
    turb_ids = list(npz["turb_ids"])
    coord_map = load_coords(csv_path) if os.path.exists(csv_path) else {}

    lookup = []
    for station_index, turb_id in enumerate(turb_ids):
        lookup.append(
            {
                "station_index": station_index,
                "turb_id": int(turb_id),
                "coord": coord_map.get(int(turb_id)),
            }
        )
    return lookup


def get_station_info(station_index, npz_path=NPZ_FILE, csv_path=COORD_CSV):
    """输入站点索引 0..N-1，返回原始 TurbID 和坐标。"""
    lookup = load_station_lookup(npz_path=npz_path, csv_path=csv_path)
    if station_index < 0 or station_index >= len(lookup):
        raise IndexError(f"station_index 超出范围: {station_index}, 可用范围 0..{len(lookup) - 1}")
    return lookup[station_index]


def main():
    lines = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    log("=" * 60)
    log("数据集分析报告")
    log("=" * 60)

    # ==================== 1. 数据概览 ====================
    npz = np.load(NPZ_FILE, allow_pickle=True)
    data = npz["data"]  # (S, T, F)
    feature_names = list(npz["feature_names"])
    turb_ids = list(npz["turb_ids"])
    days = npz["days"]

    num_stations, total_steps, num_features = data.shape
    total_days = int(days.max())
    steps_per_day = total_steps // total_days

    log(f"\n## 1. 数据概览")
    log(f"  数据文件: {NPZ_FILE}")
    log(f"  形状: {data.shape} (站点={num_stations}, 时间步={total_steps}, 特征={num_features})")
    log(f"  天数: {total_days} 天, 每天 {steps_per_day} 步 (每 {24*60//steps_per_day} 分钟)")
    log(f"  特征列表: {feature_names}")
    log(f"  站点 ID: {turb_ids}")

    # ==================== 2. 站点坐标 ====================
    log(f"\n## 2. 站点坐标")
    if os.path.exists(COORD_CSV):
        coord_map = load_coords(COORD_CSV)
        total_turbs_in_csv = len(coord_map)
        kept_coords = [coord_map[tid] for tid in turb_ids if tid in coord_map]
        if kept_coords:
            xs = [c[0] for c in kept_coords]
            ys = [c[1] for c in kept_coords]
            log(f"  坐标文件站点总数: {total_turbs_in_csv}")
            log(f"  保留站点数: {len(kept_coords)}")
            log(f"  X 范围: [{min(xs):.1f}, {max(xs):.1f}], 跨度: {max(xs)-min(xs):.1f}")
            log(f"  Y 范围: [{min(ys):.1f}, {max(ys):.1f}], 跨度: {max(ys)-min(ys):.1f}")

            # 站点间距离统计
            coords_arr = np.array(kept_coords)
            diff = coords_arr[None, :, :] - coords_arr[:, None, :]
            dists = np.sqrt((diff ** 2).sum(axis=-1))
            upper = dists[np.triu_indices(len(kept_coords), k=1)]
            log(f"  站点间距离: min={upper.min():.1f}, max={upper.max():.1f}, "
                f"mean={upper.mean():.1f}, median={np.median(upper):.1f}")
    else:
        log(f"  坐标文件不存在: {COORD_CSV}")

    # ==================== 3. 各特征统计 ====================
    log(f"\n## 3. 各特征统计摘要")
    log(f"  {'特征':>6s}  {'min':>10s}  {'max':>10s}  {'mean':>10s}  {'std':>10s}  {'NaN':>6s}  {'Inf':>6s}")
    log(f"  {'-'*6}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*6}  {'-'*6}")
    for fi, fname in enumerate(feature_names):
        col = data[:, :, fi]
        nan_count = int(np.isnan(col).sum())
        inf_count = int(np.isinf(col).sum())
        log(f"  {fname:>6s}  {col.min():10.2f}  {col.max():10.2f}  "
            f"{col.mean():10.2f}  {col.std():10.2f}  {nan_count:6d}  {inf_count:6d}")

    # ==================== 4. 特征相关性 ====================
    log(f"\n## 4. 特征间相关性（站点0, 与 Wspd）")
    wspd_idx = feature_names.index("Wspd")
    station0 = data[0]  # (T, F)
    wspd_series = station0[:, wspd_idx]
    correlations = []
    for fi, fname in enumerate(feature_names):
        corr = np.corrcoef(wspd_series, station0[:, fi])[0, 1]
        correlations.append((fname, corr))
    correlations.sort(key=lambda x: abs(x[1]), reverse=True)
    for fname, corr in correlations:
        bar = "+" * int(abs(corr) * 20)
        sign = "+" if corr >= 0 else "-"
        log(f"  {fname:>6s}: {corr:+.4f}  {sign}{bar}")

    # ==================== 5. 时序自相关 ====================
    log(f"\n## 5. Wspd 自相关分析（站点0）")
    mean_val = wspd_series.mean()
    var_val = ((wspd_series - mean_val) ** 2).sum()
    lags = [1, 6, 12, 24, 48, 96, 144, 288]
    log(f"  {'lag':>5s}  {'时长':>8s}  {'自相关':>8s}")
    log(f"  {'-'*5}  {'-'*8}  {'-'*8}")
    for lag in lags:
        if lag >= len(wspd_series):
            continue
        autocorr = np.sum((wspd_series[:-lag] - mean_val) * (wspd_series[lag:] - mean_val)) / var_val
        hours = lag * 10 / 60
        log(f"  {lag:5d}  {hours:6.1f}h  {autocorr:8.4f}")

    # ==================== 6. 站点间相关性 ====================
    log(f"\n## 6. 站点间 Wspd 相关性")
    wspd_all = data[:, :, wspd_idx]  # (S, T)
    # 站点数较多时只采样前 30 个站点计算相关性
    sample_count = min(num_stations, 30)
    wspd_sample = wspd_all[:sample_count]
    corr_matrix = np.corrcoef(wspd_sample)
    upper_tri = corr_matrix[np.triu_indices(sample_count, k=1)]
    log(f"  站点数: {num_stations} (相关性采样前 {sample_count} 个)")
    log(f"  相关系数: min={upper_tri.min():.4f}, max={upper_tri.max():.4f}, mean={upper_tri.mean():.4f}")
    log(f"  >0.9 比例: {(upper_tri > 0.9).mean()*100:.1f}%")
    log(f"  >0.95 比例: {(upper_tri > 0.95).mean()*100:.1f}%")
    log(f"  >0.8 比例: {(upper_tri > 0.8).mean()*100:.1f}%")

    # ==================== 7. 逐月趋势 ====================
    log(f"\n## 7. Wspd 逐月趋势（检查季节性）")
    unique_days = sorted(set(days))
    daily_means = {}
    for d in unique_days:
        mask = days == d
        daily_means[d] = data[:, mask, wspd_idx].mean()

    log(f"  {'时段':>12s}  {'Wspd均值':>10s}  {'天数':>4s}")
    log(f"  {'-'*12}  {'-'*10}  {'-'*4}")
    for start in range(0, len(unique_days), 30):
        chunk_days = unique_days[start:start + 30]
        chunk_mean = np.mean([daily_means[d] for d in chunk_days])
        log(f"  Day {chunk_days[0]:3d}-{chunk_days[-1]:3d}  {chunk_mean:10.4f}  {len(chunk_days):4d}")

    # ==================== 8. weekly 模式分布对比 ====================
    log(f"\n## 8. 训练/测试分布对比（weekly 模式, cycle=15, test=3天）")
    cycle_length = 15
    test_days_per_cycle = 3

    train_days_list = []
    test_days_list = []
    for d in unique_days:
        pos = (d - 1) % cycle_length
        if pos < (cycle_length - test_days_per_cycle):
            train_days_list.append(d)
        else:
            test_days_list.append(d)

    train_mask = np.isin(days, train_days_list)
    test_mask = np.isin(days, test_days_list)

    log(f"  训练天数: {len(train_days_list)}, 测试天数: {len(test_days_list)}")
    log(f"  {'特征':>6s}  {'train_μ':>10s}  {'test_μ':>10s}  {'偏移(σ)':>8s}  {'方差比':>8s}  {'状态':>8s}")
    log(f"  {'-'*6}  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*8}  {'-'*8}")

    for fi, fname in enumerate(feature_names):
        train_vals = data[:, train_mask, fi].flatten()
        test_vals = data[:, test_mask, fi].flatten()
        train_mean, train_std = train_vals.mean(), train_vals.std()
        test_mean, test_std = test_vals.mean(), test_vals.std()
        shift = abs(train_mean - test_mean) / (train_std + 1e-8)
        ratio = test_std / (train_std + 1e-8)
        status = "✓"
        if shift > 0.3 or abs(ratio - 1.0) > 0.2:
            status = "⚠️"
        log(f"  {fname:>6s}  {train_mean:10.2f}  {test_mean:10.2f}  {shift:8.3f}  {ratio:8.3f}  {status:>8s}")

    # ==================== 9. 有效样本量评估 ====================
    log(f"\n## 9. 有效样本量评估 (seq=96, pred=24)")
    seq_len, pred_len = 96, 24
    window = seq_len + pred_len
    independent_samples = total_steps // window
    log(f"  总时间步: {total_steps}")
    log(f"  独立不重叠窗口数: {independent_samples}")
    log(f"  × 站点数 {num_stations} = {independent_samples * num_stations} (但站点高度相关)")
    log(f"  自相关 lag=1: {np.sum((wspd_series[:-1] - mean_val) * (wspd_series[1:] - mean_val)) / var_val:.4f}")
    log(f"  → 相邻样本高度冗余，有效独立信息量 ≈ {independent_samples} 个窗口")

    # ==================== 保存 ====================
    log(f"\n{'='*60}")
    log("分析完成")
    log(f"{'='*60}")

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n报告已保存: {REPORT_FILE}")


if __name__ == "__main__":
    main()
