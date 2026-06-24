#!/usr/bin/env python3
"""
将 wtbdata_245days.csv 清洗并转换为 wind_data_clean.npz

步骤：
1. 构建完整时间索引 (Day 1~245 × 144 个时间步 = 35,280)
2. 按涡轮机 reindex 对齐到标准长度
3. 异常值清洗 → NaN
4. 统计缺失率，动态调整阈值保留尽可能多的涡轮机
5. 线性插值 → 前向填充 → 后向填充
6. 保存 NPZ + 预处理报告
"""

import os
import sys
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CSV_FILE = os.path.join(DATA_DIR, "wtbdata_245days.csv")
OUTPUT_NPZ = os.path.join(DATA_DIR, "wind_data_clean.npz")
REPORT_FILE = os.path.join(DATA_DIR, "preprocessing_report.txt")

FEATURE_COLUMNS = ["Wspd", "Wdir", "Etmp", "Itmp", "Ndir", "Pab1", "Pab2", "Pab3", "Prtv", "Patv"]

# 异常值范围定义（超出范围的值替换为 NaN）
ANOMALY_RULES = {
    "Wspd": (-0.5, 50.0),
    "Wdir": (-360.0, 360.0),
    "Etmp": (-50.0, 60.0),
    "Itmp": (-50.0, 80.0),
    "Ndir": (-720.0, 720.0),
    "Pab1": (-15.0, 95.0),
    "Pab2": (-15.0, 95.0),
    "Pab3": (-15.0, 95.0),
    "Prtv": (-600.0, 600.0),
    "Patv": (-20.0, 1600.0),
}

# 构建标准时间戳序列（每天 144 个，00:00 ~ 23:50，每 10 分钟）
STANDARD_TIMESTAMPS = []
for hour in range(24):
    for minute in range(0, 60, 10):
        STANDARD_TIMESTAMPS.append(f"{hour:02d}:{minute:02d}")


def log_and_print(report_lines, msg):
    print(msg)
    report_lines.append(msg)


def main():
    report = []
    log_and_print(report, "=" * 60)
    log_and_print(report, "CSV → NPZ 数据预处理")
    log_and_print(report, "=" * 60)

    # ---- 1. 加载 CSV ----
    log_and_print(report, "\n[1/6] 加载 CSV...")
    df = pd.read_csv(CSV_FILE, low_memory=False)
    log_and_print(report, f"  原始数据: {len(df):,} 行, {len(df.columns)} 列")
    log_and_print(report, f"  涡轮机 ID 范围: {df['TurbID'].min()} ~ {df['TurbID'].max()}")

    all_turb_ids = sorted(df["TurbID"].unique())
    log_and_print(report, f"  涡轮机数量: {len(all_turb_ids)}")

    # ---- 2. 构建完整时间索引 ----
    log_and_print(report, "\n[2/6] 构建完整时间索引...")
    days = list(range(1, 246))  # Day 1 ~ 245
    full_index = pd.DataFrame(
        [(d, t) for d in days for t in STANDARD_TIMESTAMPS],
        columns=["Day", "Tmstamp"]  # pyright: ignore[reportArgumentType]
    )
    expected_length = len(full_index)
    log_and_print(report, f"  标准时间步数: {expected_length} (245天 × 144步/天)")

    # ---- 3. 按涡轮机 reindex + 异常值清洗 + 统计缺失率 ----
    log_and_print(report, "\n[3/6] 按涡轮机对齐 + 异常值清洗...")

    turb_stats = {}
    turb_dataframes = {}

    for turb_id in all_turb_ids:
        turb_df = df[df["TurbID"] == turb_id][["Day", "Tmstamp"] + FEATURE_COLUMNS].copy()
        original_rows = len(turb_df)

        turb_df = turb_df.drop_duplicates(subset=["Day", "Tmstamp"], keep="first")  # pyright: ignore[reportAttributeAccessIssue, reportCallIssue]

        turb_aligned = full_index.merge(turb_df, on=["Day", "Tmstamp"], how="left")
        missing_after_reindex = turb_aligned[FEATURE_COLUMNS].isnull().any(axis=1).sum()  # pyright: ignore[reportAttributeAccessIssue]

        anomaly_count = 0
        for col, (low, high) in ANOMALY_RULES.items():
            mask = (turb_aligned[col] < low) | (turb_aligned[col] > high)
            count = mask.sum()
            if count > 0:
                turb_aligned.loc[mask, col] = np.nan
                anomaly_count += count

        total_missing_cells = turb_aligned[FEATURE_COLUMNS].isnull().sum().sum()
        total_cells = expected_length * len(FEATURE_COLUMNS)
        missing_ratio = total_missing_cells / total_cells

        turb_stats[turb_id] = {
            "original_rows": original_rows,
            "missing_after_reindex": int(missing_after_reindex),
            "anomalies_cleaned": anomaly_count,
            "total_missing_ratio": missing_ratio,
        }
        turb_dataframes[turb_id] = turb_aligned

    # 汇总统计
    all_missing = [s["total_missing_ratio"] for s in turb_stats.values()]
    all_anomaly = [s["anomalies_cleaned"] for s in turb_stats.values()]
    log_and_print(report, f"  处理完成: {len(all_turb_ids)} 个涡轮机")
    log_and_print(report, f"  缺失率: min={min(all_missing):.2%}, max={max(all_missing):.2%}, "
                  f"mean={np.mean(all_missing):.2%}")
    log_and_print(report, f"  异常值: min={min(all_anomaly)}, max={max(all_anomaly)}, "
                  f"mean={np.mean(all_anomaly):.0f}")

    # ---- 4. 动态阈值筛选涡轮机 ----
    log_and_print(report, "\n[4/6] 筛选涡轮机...")

    # 按缺失率排序
    sorted_turbs = sorted(turb_stats.items(), key=lambda x: x[1]["total_missing_ratio"])
    missing_ratios = [s["total_missing_ratio"] for _, s in sorted_turbs]

    # 动态确定阈值：目标保留至少 80% 的涡轮机
    target_keep = max(int(len(all_turb_ids) * 0.8), 1)
    if len(missing_ratios) > target_keep:
        # 阈值设为第 target_keep 个涡轮机的缺失率 + 1% 余量
        threshold = sorted_turbs[target_keep - 1][1]["total_missing_ratio"] + 0.01
    else:
        threshold = 0.05

    # 确保阈值不低于 5%
    threshold = max(threshold, 0.05)

    # 如果用 5% 阈值能保留 80% 以上的涡轮机，就用 5%
    kept_at_5pct = sum(1 for r in missing_ratios if r <= 0.05)
    if kept_at_5pct >= target_keep:
        threshold = 0.05

    # 异常值比例阈值：异常值占原始行数超过 10% 的也剔除
    anomaly_threshold = 0.10

    kept_turb_ids = []
    excluded_turb_ids = []
    excluded_reasons = {}

    for tid, stats in sorted_turbs:
        reasons = []
        if stats["total_missing_ratio"] > threshold:
            reasons.append(f"缺失率 {stats['total_missing_ratio']:.2%}")
        anomaly_ratio = stats["anomalies_cleaned"] / stats["original_rows"] if stats["original_rows"] > 0 else 0
        if anomaly_ratio > anomaly_threshold:
            reasons.append(f"异常值比例 {anomaly_ratio:.2%} (>{anomaly_threshold:.0%})")
        if reasons:
            excluded_turb_ids.append(tid)
            excluded_reasons[tid] = ", ".join(reasons)
        else:
            kept_turb_ids.append(tid)

    log_and_print(report, f"  缺失率阈值: {threshold:.2%}")
    log_and_print(report, f"  异常值比例阈值: {anomaly_threshold:.0%}")
    log_and_print(report, f"  保留涡轮机: {len(kept_turb_ids)} / {len(all_turb_ids)}")
    log_and_print(report, f"  保留 ID: {kept_turb_ids}")
    if excluded_turb_ids:
        log_and_print(report, f"  排除 ID: {excluded_turb_ids}")
        for tid in excluded_turb_ids:
            log_and_print(report, f"    TurbID {tid}: {excluded_reasons[tid]}")

    # ---- 5. 插值填充 ----
    log_and_print(report, "\n[5/6] 插值填充...")

    data_list = []
    fill_warnings = []

    for turb_id in kept_turb_ids:
        turb_aligned = turb_dataframes[turb_id]
        feature_data = turb_aligned[FEATURE_COLUMNS].copy()

        feature_data = feature_data.interpolate(method="linear", limit_direction="both")
        feature_data = feature_data.ffill()
        feature_data = feature_data.bfill()

        remaining_nan = feature_data.isnull().sum().sum()
        if remaining_nan > 0:
            fill_warnings.append(f"TurbID {turb_id}: {remaining_nan} 个 NaN 用 0 填充")
            feature_data = feature_data.fillna(0)

        data_list.append(feature_data.values)

    if fill_warnings:
        for warning in fill_warnings:
            log_and_print(report, f"  [WARNING] {warning}")
        log_and_print(report, f"  插值完成: {len(kept_turb_ids)} 个站点, 统一形状 ({expected_length}, {len(FEATURE_COLUMNS)})")
    else:
        log_and_print(report, f"  插值全部成功, 无残留 NaN")
        log_and_print(report, f"  统一形状: {len(kept_turb_ids)} 个站点 × ({expected_length}, {len(FEATURE_COLUMNS)})")

    # ---- 6. 组装并保存 NPZ ----
    log_and_print(report, "\n[6/6] 保存 NPZ...")

    # data: (num_stations, num_timesteps, num_features)
    data_array = np.array(data_list, dtype=np.float32)

    # 时间信息（从第一个保留的涡轮机取，所有涡轮机的时间索引相同）
    first_turb = turb_dataframes[kept_turb_ids[0]]
    days_array = first_turb["Day"].values.astype(np.int32)
    timestamps_array = first_turb["Tmstamp"].values.astype(str)

    turb_ids_array = np.array(kept_turb_ids, dtype=np.int32)
    feature_names_array = np.array(FEATURE_COLUMNS, dtype=str)

    np.savez(
        OUTPUT_NPZ,
        data=data_array,
        turb_ids=turb_ids_array,
        feature_names=feature_names_array,
        days=days_array,
        timestamps=timestamps_array,
    )

    file_size_mb = os.path.getsize(OUTPUT_NPZ) / (1024 * 1024)
    log_and_print(report, f"\n  保存成功: {OUTPUT_NPZ}")
    log_and_print(report, f"  文件大小: {file_size_mb:.1f} MB")
    log_and_print(report, f"  data shape: {data_array.shape}")
    log_and_print(report, f"  turb_ids: {turb_ids_array.tolist()}")
    log_and_print(report, f"  feature_names: {feature_names_array.tolist()}")
    log_and_print(report, f"  days shape: {days_array.shape}, range: {days_array.min()} ~ {days_array.max()}")
    log_and_print(report, f"  timestamps shape: {timestamps_array.shape}, 样例: {timestamps_array[:3].tolist()}")

    # 验证
    log_and_print(report, "\n验证:")
    log_and_print(report, f"  NaN 检查: {np.isnan(data_array).sum()} 个 NaN")
    log_and_print(report, f"  Inf 检查: {np.isinf(data_array).sum()} 个 Inf")
    for fi, fname in enumerate(FEATURE_COLUMNS):
        col_data = data_array[:, :, fi]
        log_and_print(report, f"  {fname:>6s}: min={col_data.min():.4f}, max={col_data.max():.4f}, "
                      f"mean={col_data.mean():.4f}, std={col_data.std():.4f}")

    # 保存报告
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    log_and_print(report, f"\n报告已保存: {REPORT_FILE}")
    log_and_print(report, "\n预处理完成！")


if __name__ == "__main__":
    main()
