#!/usr/bin/env python3
"""
通用 LLM 模型下载脚本

从 ModelScope 社区下载预训练语言模型权重，保存到 llm_model/ 目录下。

用法：
  1. 在下方 DOWNLOAD_CONFIG 中配置要下载的模型（设为 True/False）
  2. 直接运行: python download_llm.py
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLM_MODEL_DIR = os.path.join(BASE_DIR, "pretrained")

# ==================== 下载配置（修改这里控制下载行为） ====================
DOWNLOAD_CONFIG = {
    "gpt2":         True,    # GPT-2 base (117M) - 用于 GPT4TS / LLMTime
}
FORCE_REDOWNLOAD = False     # 设为 True 则强制重新下载已存在的模型
# ====================================================================

MODEL_CATALOG = {
    "gpt2": {
        "model_id": "AI-ModelScope/gpt2",
        "local_dir": "gpt2",
        "desc": "GPT-2 base (117M) - 用于 GPT4TS / LLMTime",
    },
}


def download_model(alias, force=False):
    if alias not in MODEL_CATALOG:
        available = ", ".join(MODEL_CATALOG.keys())
        print(f"[ERROR] 未知模型别名: '{alias}'，可选: {available}")
        return False

    info = MODEL_CATALOG[alias]
    model_id = info["model_id"]
    local_dir = os.path.join(LLM_MODEL_DIR, info["local_dir"])

    if os.path.exists(local_dir) and not force:
        file_count = sum(1 for f in os.scandir(local_dir) if f.is_file())
        if file_count > 0:
            print(f"[SKIP] '{alias}' 已存在于 {local_dir} ({file_count} 个文件)")
            print(f"       使用 --force 强制重新下载")
            return True

    print(f"\n{'='*60}")
    print(f"下载模型: {alias}")
    print(f"  ModelScope ID : {model_id}")
    print(f"  本地目录      : {local_dir}")
    print(f"  描述          : {info['desc']}")
    print(f"{'='*60}\n")

    os.makedirs(local_dir, exist_ok=True)

    try:
        from modelscope import snapshot_download
        snapshot_download(model_id=model_id, local_dir=local_dir)
        print(f"\n[SUCCESS] '{alias}' 下载完成 -> {local_dir}")
        return True
    except Exception as exc:
        print(f"\n[ERROR] 下载 '{alias}' 失败: {exc}")
        return False


def list_models():
    print(f"\n{'='*70}")
    print(f"  {'别名':<16} {'本地状态':<14} {'描述'}")
    print(f"{'='*70}")
    for alias, info in MODEL_CATALOG.items():
        local_dir = os.path.join(LLM_MODEL_DIR, info["local_dir"])
        if os.path.exists(local_dir):
            file_count = sum(1 for f in os.scandir(local_dir) if f.is_file())
            status = f"OK ({file_count} files)" if file_count > 0 else "empty"
        else:
            status = "not downloaded"
        print(f"  {alias:<16} {status:<14} {info['desc']}")
    print(f"{'='*70}\n")


def main():
    os.makedirs(LLM_MODEL_DIR, exist_ok=True)

    # 根据顶部 DOWNLOAD_CONFIG 决定下载哪些模型
    targets = [alias for alias, enabled in DOWNLOAD_CONFIG.items() if enabled]
    if not targets:
        print("[INFO] DOWNLOAD_CONFIG 中没有启用任何模型，请将需要下载的模型设为 True")
        list_models()
        return

    print(f"将下载 {len(targets)} 个模型: {', '.join(targets)}")
    list_models()

    results = {}
    for alias in targets:
        results[alias] = download_model(alias, force=FORCE_REDOWNLOAD)

    print(f"\n{'='*60}")
    print("下载汇总:")
    for alias, success in results.items():
        status = "OK" if success else "FAILED"
        print(f"  {alias:<16} {status}")
    print(f"{'='*60}")

    failed = [a for a, s in results.items() if not s]
    if failed:
        print(f"\n[WARN] 下载失败: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
