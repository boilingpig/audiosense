# -*- coding: utf-8 -*-
"""定位 impact 类的漏报原因：是得分低，还是被后处理门限挡掉？

用法：
    python _tools/diag_impact.py
"""
import csv
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline import RULES, sliding_inference  # noqa: E402


def main():
    import re

    import librosa

    from backbones import load_backbone
    from infer import resolve_map

    bb, _ = load_backbone("ced")
    lm, _ = resolve_map(bb.labels(), verbose=False)
    names = set(pickle.load(open(ROOT / "models" / "probe_ced.pkl", "rb"))
                ["holdout_files"])

    # ⚠️ 必须过滤掉数据增强样本（aug0_xxx.wav）：
    # 增强样本是同一段录音的变体，如果一起统计，
    # 同一段音频会被重复计入十几次，让统计完全失真。
    # （第一版没做这个过滤，得出"61% 得分不足"的错误结论，
    #   只统计原始样本后实际是"89% 达标"。）
    def base_name(fname: str) -> str:
        return re.sub(r"^aug\d+_", "", fname)

    rows = [r for r in csv.DictReader(
        open(ROOT / "data" / "train_8cls" / "manifest.csv", encoding="utf-8"))
        if r["label"] == "impact"
        and base_name(Path(r["path"]).name) in names
        and not Path(r["path"]).name.startswith("aug")]

    rule = RULES["impact"]
    thr = rule["threshold"]
    gate = rule["peak_gate"]
    tr_gate = rule["min_transient"]

    print(f"impact 规则: threshold={thr} peak_gate={gate}dB "
          f"min_transient={tr_gate} max_peaks={rule.get('max_peaks')}")
    print(f"测试样本 {len(rows)} 条\n")

    reasons = {"得分不足": 0, "响度门限": 0, "瞬态门限": 0, "可检出": 0}
    samples = []
    for r in rows:
        p = ROOT / "data" / "train_8cls" / r["path"]
        try:
            y, _ = librosa.load(str(p), sr=16000, mono=True)
        except Exception:
            continue
        frames = sliding_inference(y, 16000, bb, lm, backbone_kind="ced")
        if not frames:
            reasons["得分不足"] += 1
            continue
        best = max(frames, key=lambda f: f["scores"]["impact"])
        sc = best["scores"]["impact"]
        feat = best["features"]
        if sc < thr:
            reasons["得分不足"] += 1
            tag = "得分不足"
        elif feat["rms_db"] < gate and feat.get("peak_db", -120) < gate:
            reasons["响度门限"] += 1
            tag = "响度门限"
        elif feat["transient"] < tr_gate and sc < thr * 1.8:
            reasons["瞬态门限"] += 1
            tag = "瞬态门限"
        else:
            reasons["可检出"] += 1
            tag = "可检出"
        samples.append((Path(p).name, len(frames), sc, feat["rms_db"],
                        feat["transient"], feat.get("peak_db", 0), tag))

    samples.sort(key=lambda s: -s[2])
    print(f"{'文件':34}{'窗':>4}{'得分':>7}{'rms':>7}{'瞬态':>7}{'峰dB':>7}  判定")
    print("-" * 82)
    for name, n, sc, rms, tr, pk, tag in samples[:25]:
        print(f"{name[:32]:34}{n:>4}{sc:>7.2f}{rms:>7.1f}{tr:>7.0f}"
              f"{pk:>7.0f}  {tag}")

    print("\n" + "=" * 60)
    print("漏报原因统计")
    print("=" * 60)
    total = sum(reasons.values())
    for k, v in reasons.items():
        print(f"  {k:10} {v:4}  ({v / max(total, 1) * 100:.0f}%)")

    print("\n结论：")
    if reasons["响度门限"] > reasons["得分不足"]:
        print("  主要是「响度门限」挡住了——说明 peak_gate 设太高，")
        print("  应该放宽（比如 -45 → -55 dBFS），或改用相对门限。")
    elif reasons["得分不足"] > total * 0.4:
        print("  主要是「得分不足」——说明模型对这批样本本身就判不出来，")
        print("  需要补数据或改特征，调后处理参数没用。")
    else:
        print("  各原因比较分散，建议逐项放宽后处理门限。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
