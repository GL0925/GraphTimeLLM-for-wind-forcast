#!/usr/bin/env python3
"""
实验结果记录工具

提供统一的实验结果 JSON 结构定义和文件读写功能。
支持手动编辑和推理脚本自动填入。

文件格式：格式化的 JSON 数组，按模型名称去重（同名覆盖）。

JSON 结构示例：
[
    {
        "model_name": "AutoFormer",
        "rmse": 1.8701,
        "mae": 1.4523,
        "num_params": 1234567,
        "per_station_rmse": [1.85, 1.90, ...],
        "per_station_mae": [1.43, 1.48, ...],
        "timestamp": "2026-04-14 15:30:00",
        "note": ""
    }
]
"""

import json
import os
import re
from datetime import datetime
from typing import Optional

from config import BASE_DIR

RESULTS_FILE = os.path.join(BASE_DIR, "实验结果.json")


def build_result(
    model_name: str,
    rmse: float,
    mae: float,
    num_params: int,
    per_station_rmse: list,
    per_station_mae: list,
    station_ids: Optional[list] = None,
    station_id_source: str = "",
    note: str = "",
) -> dict:
    """
    构建标准的实验结果字典。

    Args:
        model_name: 模型名称（如 "AutoFormer", "TimesFM"）
        rmse: 整体 RMSE
        mae: 整体 MAE
        num_params: 模型参数量
        per_station_rmse: 各站点 RMSE 列表（27 个）
        per_station_mae: 各站点 MAE 列表（27 个）
        note: 备注信息

    Returns:
        标准结构的 dict
    """
    result = {
        "model_name": model_name,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "num_params": num_params,
        "per_station_rmse": [round(v, 4) for v in per_station_rmse],
        "per_station_mae": [round(v, 4) for v in per_station_mae],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "note": note,
    }

    if station_ids is not None:
        result["station_ids"] = [int(v) for v in station_ids]

    if station_id_source:
        result["station_id_source"] = station_id_source

    return result


def save_result(result: dict, filepath: Optional[str] = None):
    """
    将实验结果保存到 JSON 文件。同名模型会覆盖旧记录。

    Args:
        result: build_result 返回的 dict
        filepath: JSON 文件路径（默认使用 RESULTS_FILE）
    """
    filepath = filepath or RESULTS_FILE
    model_name = result["model_name"]

    # 读取已有记录
    existing_results = load_all_results(filepath)

    # 按 model_name 去重覆盖
    updated = False
    for i, existing in enumerate(existing_results):
        if existing.get("model_name") == model_name:
            existing_results[i] = result
            updated = True
            break

    if not updated:
        existing_results.append(result)

    # 写回文件（格式化缩进，但数字列表保持单行紧凑）
    with open(filepath, "w", encoding="utf-8") as file_handle:
        text = json.dumps(existing_results, ensure_ascii=False, indent=4)
        # 将纯数字数组压缩为单行：匹配 indent=4 展开的数字数组
        text = re.sub(
            r'\[\n(\s+[\d.\-]+,?\n)+\s*\]',
            lambda m: _compact_number_array(m.group(0)),
            text,
        )
        file_handle.write(text)
        file_handle.write("\n")


def _compact_number_array(match_text: str) -> str:
    """将多行展开的纯数字 JSON 数组压缩为单行。"""
    # 提取所有数字（含负号和小数点）
    numbers = re.findall(r'[\d.\-]+', match_text)
    return '[' + ', '.join(numbers) + ']'


def _compact_number_array(match_text: str) -> str:
    """将多行展开的纯数字 JSON 数组压缩为单行。"""
    # 提取所有数字（含负号和小数点）
    numbers = re.findall(r'[\d.\-]+', match_text)
    return '[' + ', '.join(numbers) + ']'


def load_all_results(filepath: Optional[str] = None) -> list:
    """
    读取 JSON 文件中的所有实验结果。

    兼容两种格式：
      - JSON 数组文件（新格式）
      - JSONL 文件（旧格式，每行一个 JSON 对象）

    Args:
        filepath: JSON 文件路径（默认使用 RESULTS_FILE）

    Returns:
        list of dict
    """
    filepath = filepath or RESULTS_FILE

    if not os.path.exists(filepath):
        # 兼容旧的 .jsonl 文件
        jsonl_path = filepath.replace(".json", ".jsonl")
        if os.path.exists(jsonl_path):
            filepath = jsonl_path
        else:
            return []

    with open(filepath, "r", encoding="utf-8") as file_handle:
        content = file_handle.read().strip()

    if not content:
        return []

    # 尝试按 JSON 数组解析
    try:
        data = json.loads(content)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    # 回退到 JSONL 逐行解析（兼容旧格式）
    results = []
    for line in content.splitlines():
        line = line.strip()
        if line:
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return results


def print_results_table(filepath: Optional[str] = None):
    """打印所有实验结果的汇总表格。"""
    results = load_all_results(filepath)

    if not results:
        print("暂无实验结果。")
        return

    print(f"\n{'=' * 70}")
    print(f"{'Model':<15} {'RMSE':>8} {'MAE':>8} {'Params':>12} {'Time'}")
    print(f"{'-' * 70}")
    for record in results:
        name = record.get("model_name", "?")
        rmse = record.get("rmse", 0)
        mae = record.get("mae", 0)
        params = record.get("num_params", 0)
        timestamp = record.get("timestamp", "")
        print(f"{name:<15} {rmse:>8.4f} {mae:>8.4f} {params:>12,} {timestamp}")
    print(f"{'=' * 70}\n")
