# -*- coding: utf-8 -*-
"""全链路检修：定位"误报"与"得分乱跳"的根因。

用户反馈两个现象：
    1. 环境杂音被识别成各种事件，界面一直乱跳
    2. 水声的得分一直在跳

本脚本按三个假设逐条验证，不猜：

  H1 音频本身有断续 → 看逐窗能量，若能量也在跳，是数据问题
  H2 模型在相邻窗上不稳定 → 若能量平稳但得分跳，是模型/窗长问题
  H3 后处理没有平滑掉抖动 → 若原始得分平稳但事件反复触发，是判定逻辑问题

用法：
    python _tools/overhaul_check.py
    python _tools/overhaul_check.py --class water
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline import RULES  # noqa: E402


def analyze_file(bb, lm, path, cls):
    """看一个文件的逐窗能量与得分，判断抖动来源。"""
    import librosa

    y, _ = librosa.load(str(path), sr=16000, mono=True)
    if y.size < 8000:
        return None
    n_win, n_hop = 16000, 8000

    rows = []
    for s in range(0, max(1, len(y) - n_win + 1), n_hop):
        seg = y[s:s + n_win]
        if seg.size < n_win // 4:
            break
        rms = float(np.sqrt(np.mean(seg ** 2)))
        db = 20 * np.log10(rms + 1e-10)
        rows.append({"t": s / 16000, "db": db, "seg": seg})
    if not rows:
        return None

    from infer import classify

    for r in rows:
        sc, _info = classify(r["seg"], 16000, bb, lm, backbone_kind="ced")
        r["score"] = float(sc.get(cls, 0.0))

    return rows


def judge(rows, cls, thr):
    """给出抖动归因。"""
    dbs = np.array([r["db"] for r in rows])
    scs = np.array([r["score"] for r in rows])

    # 相邻帧的变化幅度
    db_jump = float(np.mean(np.abs(np.diff(dbs)))) if dbs.size > 1 else 0.0
    sc_jump = float(np.mean(np.abs(np.diff(scs)))) if scs.size > 1 else 0.0

    # 能量是否稳定（标准差小于 4dB 视为稳定）
    db_std = float(np.std(dbs))

    verdict = []
    if db_std > 6:
        verdict.append("音频本身能量波动大")
    if sc_jump > 0.35 and db_std <= 6:
        verdict.append("能量平稳但得分跳 → 模型在相邻窗上不稳定")
    # 是否有"孤立的低分窗"（左右都是高分，中间掉下去）
    islands = 0
    for i in range(1, len(scs) - 1):
        if scs[i] < thr and scs[i - 1] >= thr and scs[i + 1] >= thr:
            islands += 1
    if islands:
        verdict.append(f"有 {islands} 个孤立低分窗（会被切成多个事件）")

    return {
        "n": len(rows),
        "db_std": round(db_std, 1),
        "db_jump": round(db_jump, 1),
        "score_jump": round(sc_jump, 2),
        "above_thr": int((scs >= thr).sum()),
        "islands": islands,
        "verdict": verdict or ["平稳"],
    }


def main():
    ap = argparse.ArgumentParser(description="全链路检修")
    ap.add_argument("--class", dest="cls", default="water",
                    help="要检查的类别")
    ap.add_argument("--max", type=int, default=8)
    args = ap.parse_args()

    from backbones import load_backbone
    from infer import resolve_map

    bb, err = load_backbone("ced")
    if bb is None:
        print(f"[错误] {err}")
        return 1
    lm, _ = resolve_map(bb.labels(), verbose=False)

    cls = args.cls
    thr = RULES[cls]["threshold"]
    d = ROOT / "data" / "train_8cls" / "wav" / cls
    files = sorted(d.glob("*.wav"))[:args.max]
    if not files:
        print(f"[错误] 找不到 {d}")
        return 1

    print(f"=== 检修类别：{cls}（阈值 {thr}），{len(files)} 个文件 ===")
    print()
    print(f"{'文件':24}{'窗数':>5}{'能量std':>8}{'能量跳':>8}"
          f"{'得分跳':>8}{'超阈':>6}{'孤岛':>6}  判定")
    print("-" * 96)

    counts = {"音频波动": 0, "模型不稳": 0, "孤岛": 0, "平稳": 0}
    for f in files:
        rows = analyze_file(bb, lm, f, cls)
        if not rows:
            continue
        j = judge(rows, cls, thr)
        for v in j["verdict"]:
            if "音频本身" in v:
                counts["音频波动"] += 1
            elif "模型" in v:
                counts["模型不稳"] += 1
            elif "孤立" in v:
                counts["孤岛"] += 1
            else:
                counts["平稳"] += 1
        print(f"{f.name[:22]:24}{j['n']:>5}{j['db_std']:>8.1f}"
              f"{j['db_jump']:>8.1f}{j['score_jump']:>8.2f}"
              f"{j['above_thr']:>6}{j['islands']:>6}  {'、'.join(j['verdict'])}")

    print("\n" + "=" * 60)
    print("归因统计")
    print("=" * 60)
    for k, v in counts.items():
        print(f"  {k:10} {v}")
    print()
    print("怎么修：")
    print("  音频本身波动  → 前面加静音门限，太安静的窗直接跳过")
    print("  模型不稳定    → 加大平滑窗数（现在是 3），或改用中值滤波")
    print("  孤立低分窗    → 后处理加'间隙填充'，把短空洞填平")
    return 0


if __name__ == "__main__":
    sys.exit(main())
