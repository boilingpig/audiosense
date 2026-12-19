# -*- coding: utf-8 -*-
"""一键下载并校验所有模型权重。

v1 的问题：权重（312MB / 327MB）因为超过 GitHub 单文件限制没进仓库，
README 里给的是手工 curl 命令，而且**没有任何完整性校验**。
实测中 `curl` / `uv` 经常在几十 MB 处被对端掐断，却**不报错**，
结果拿到一个半截的 .pth，直到推理时才抛 "unexpected EOF"。

这个脚本调用 `_tools/fetch.py` 的断点续传 + 魔数校验逻辑，
保证拿到的是完整文件，且可重复执行（已完整的直接跳过）。

用法：
    python _tools/fetch_models.py              # 下载默认骨干（CED）
    python _tools/fetch_models.py --all        # 连 PANNs 一起下（做对照实验要）
    python _tools/fetch_models.py --check      # 只校验已有文件
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "_tools"))

from config import CED_BACKBONE_DIR, MODELS_DIR, PANNS_CHECKPOINT  # noqa: E402
from fetch import fetch, verify, sniff  # noqa: E402

CED_FILES = [
    "config.json",
    "preprocessor_config.json",
    "modeling_ced.py",
    "configuration_ced.py",
    "feature_extraction_ced.py",
    "model.safetensors",
]
CED_BASE = "https://huggingface.co/mispeech/ced-base/resolve/main/"
PANNS_URL = ("https://huggingface.co/thelou1s/panns-inference/resolve/main/"
             "Cnn14_mAP%3D0.431.pth")


def check_all(include_panns: bool) -> bool:
    print("[校验] 已有文件")
    all_ok = True
    for name in CED_FILES:
        p = CED_BACKBONE_DIR / name
        if name.endswith(".safetensors"):
            ok, why = verify(p, "safetensors", None)
        else:
            ok, why = (p.exists(), f"{p.stat().st_size} 字节" if p.exists() else "缺失")
        print(f"    {'[OK]  ' if ok else '[缺失]'} ced-base/{name:<32} {why}")
        all_ok &= ok
    if include_panns:
        ok, why = verify(PANNS_CHECKPOINT, "size", 327428481)
        print(f"    {'[OK]  ' if ok else '[缺失]'} {PANNS_CHECKPOINT.name:<38} {why}")
        all_ok &= ok
    return all_ok


def main():
    ap = argparse.ArgumentParser(description="下载模型权重")
    ap.add_argument("--all", action="store_true",
                    help="同时下载 PANNs（对照实验用，多 327MB）")
    ap.add_argument("--panns", action="store_true", help="只下载 PANNs")
    ap.add_argument("--check", action="store_true", help="只校验，不下载")
    ap.add_argument("--ced", action="store_true", help="只下载 CED")
    args = ap.parse_args()

    want_ced = not args.panns
    want_panns = args.all or args.panns

    if args.check:
        ok = check_all(want_panns)
        print(f"\n[结果] {'全部完整' if ok else '有文件缺失/损坏'}")
        return 0 if ok else 1

    if want_ced:
        print(f"[CED-Base] -> {CED_BACKBONE_DIR}")
        CED_BACKBONE_DIR.mkdir(parents=True, exist_ok=True)
        for name in CED_FILES:
            print(f"  {name}")
            fetch(CED_BASE + name, CED_BACKBONE_DIR / name)

    if want_panns:
        print(f"[PANNs CNN14] -> {PANNS_CHECKPOINT}")
        fetch(PANNS_URL, PANNS_CHECKPOINT)

    print("\n" + "=" * 56)
    ok = check_all(want_panns)
    if not ok:
        print("\n[警告] 仍有文件不完整，请重跑本脚本（会自动续传）")
        return 1
    print("\n[完成] 模型就绪。下一步：")
    print("  python src\\infer.py --check-map")
    return 0


if __name__ == "__main__":
    sys.exit(main())
