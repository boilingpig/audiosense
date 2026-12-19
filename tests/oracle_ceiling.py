# -*- coding: utf-8 -*-
"""上限诊断：把"模型能力"和"检测架构"的贡献拆开

为什么要做这个实验
------------------
事件级 F1 只有 0.34，而段级 F1 有 0.87。这个差距会被答辩追问：
    "到底是模型不行，还是你的检测/后处理不行？"

光看一个数字回答不了。这个脚本用三个逐级放宽的 oracle 来定位瓶颈：

  (A) **真值事件直接当预测**：F1 必然 = 1.0，用来验证评测管线本身没写错。
  (B) **oracle 边界**：用真值的 onset/offset，但只有模型在该区间内
      平均得分超过阈值的才保留 —— 衡量"模型的分类能力 + 阈值"能到多少，
      完全排除边界定位误差。
  (C) **oracle 分数**：用模型输出的真实分数与边界，但在
      "真值事件区间内取峰值" —— 衡量边界估计误差的影响。

如果 (B) 很高而实际很低 → 瓶颈在**边界定位**（窗长/步长太粗）；
如果 (B) 本身就低 → 瓶颈在**模型判别**（探针/骨干不够好）。

用法：
    python tests/oracle_ceiling.py --backbone ced
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from eval_events import (DESED_TO_EVENT, evaluate_events,  # noqa: E402
                         load_ground_truth)


def score_windows(inf, name, lab, t0, t1):
    """取 [t0,t1) 内的逐窗得分（按窗中心落在区间内算）。"""
    d = inf.get(name)
    if not d:
        return np.zeros(0)
    vals = []
    for fr, p in zip(d["frames"], d["probs"].get(lab, [])):
        c = (fr["start"] + fr["end"]) / 2
        if t0 <= c < t1:
            vals.append(float(p))
    return np.asarray(vals)


def main():
    ap = argparse.ArgumentParser(description="事件级指标上限诊断")
    ap.add_argument("--backbone", default="ced", choices=["ced", "panns"])
    ap.add_argument("--dir", default=str(ROOT / "data" / "eval_desed"))
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    base = Path(args.dir)
    gt_rows, durations, classes, files = load_ground_truth(base, DESED_TO_EVENT)
    print(f"[数据] {len(files)} clip，{len(gt_rows)} 条真值事件，类 {classes}")

    cache = ROOT / "data" / "_cache" / f"infer_{args.backbone}_probe.npz"
    if not cache.exists():
        print(f"[错误] 缺少推理缓存 {cache}，先跑 tests/eval_events.py")
        return 1
    inf = np.load(cache, allow_pickle=True)["inf"].item()
    print(f"[缓存] {cache.name}（{len(inf)} 个 clip）")

    # ---------- (A) 真值当预测 ----------
    m_a = evaluate_events(list(gt_rows), gt_rows, durations, classes)
    print(f"\n(A) 真值当预测              事件F1 = "
          f"{m_a['event_based']['overall']['f1']:.4f}  （应为 1.0，验证评测管线）")

    # ---------- (B) oracle 边界 ----------
    # 用真值区间 + 模型得分判"是否真的发生了"
    pred_b, kept, dropped = [], 0, 0
    for name, on, off, lab in gt_rows:
        vals = score_windows(inf, name, lab, on, off)
        score = float(vals.max()) if vals.size else 0.0
        if score >= args.threshold:
            pred_b.append((name, on, off, lab))
            kept += 1
        else:
            dropped += 1
    m_b = evaluate_events(pred_b, gt_rows, durations, classes)
    print(f"(B) oracle 边界 + 模型判真伪 事件F1 = "
          f"{m_b['event_based']['overall']['f1']:.4f}  "
          f"（保留 {kept}，丢弃 {dropped}）")
    print(f"    精确率 {m_b['event_based']['overall']['precision']:.4f}  "
          f"召回率 {m_b['event_based']['overall']['recall']:.4f}")

    # ---------- (B2) 只按真值区间，不做任何筛选（纯定位上限） ----------
    pred_b2 = [(n, o, f_, l) for n, o, f_, l in gt_rows]
    m_b2 = m_a  # 同上，F1=1

    # ---------- (C) 实际系统 ----------
    import json
    best_path = ROOT / "reports" / f"eval_events_{args.backbone}.json"
    if best_path.exists():
        best = json.loads(best_path.read_text(encoding="utf-8"))["best"]
        print(f"\n(C) 实际系统（{best_path.name} 记录的最优配置）")
        print(f"    事件F1 = {best['event_f1']:.4f}  "
              f"精确率 {best['event_p']:.4f}  召回率 {best['event_r']:.4f}")
        print(f"    后处理：中值 {best['median']} 帧 / 阈值 {best['threshold']}")
    else:
        print(f"\n(C) 缺少 {best_path}，先跑 tests/eval_events.py --sweep")

    # ---------- 结论 ----------
    print("\n" + "=" * 62)
    if best_path.exists():
        gap_boundary = m_b["event_based"]["overall"]["f1"] - best["event_f1"]
        print(f"瓶颈拆解：")
        print(f"  (B) oracle 边界能达到        {m_b['event_based']['overall']['f1']:.4f}")
        print(f"  (C) 实际系统                 {best['event_f1']:.4f}")
        print(f"  → 边界定位误差造成的损失      {gap_boundary:.4f}")
        print()
        if m_b["event_based"]["overall"]["f1"] < 0.6:
            print("  结论：即使给了**完美的边界**，模型判真伪的能力也不够")
            print("        （oracle 边界 F1 < 0.6），瓶颈主要在判别能力/阈值，")
            print("        不是滑窗粒度。需要更好的探针或更多训练数据。")
        elif gap_boundary > 0.3:
            print("  结论：oracle 边界能到很高，说明模型**分得清**事件，")
            print("        但实际系统的边界定位误差吃掉了大部分分数。")
            print("        → 瓶颈在滑窗粒度（1s 窗 / 0.5s 步长）与峰值精修，")
            print("          应该改成更细的帧级打分（短窗或帧级输出）。")
        else:
            print("  结论：边界误差与判别能力都要负责，需要两边同时改。")
    print("=" * 62)

    # 写报告
    import json as _json
    out = ROOT / "reports" / f"oracle_ceiling_{args.backbone}.json"
    out.write_text(_json.dumps({
        "backbone": args.backbone,
        "n_clips": len(files), "n_gt_events": len(gt_rows),
        "oracle_gt_as_prediction": m_a["event_based"]["overall"]["f1"],
        "oracle_boundary_with_model_judgement": {
            "f1": m_b["event_based"]["overall"]["f1"],
            "precision": m_b["event_based"]["overall"]["precision"],
            "recall": m_b["event_based"]["overall"]["recall"],
            "kept": kept, "dropped": dropped, "threshold": args.threshold},
        "actual_system": best if best_path.exists() else None,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[报告] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
