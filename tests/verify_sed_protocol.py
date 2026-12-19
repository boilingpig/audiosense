# -*- coding: utf-8 -*-
"""验证 docs/SED评测口径调研.md 中所有代码片段可运行。

用法（在项目 venv 中）：
    .venv\\Scripts\\python.exe tests\\verify_sed_protocol.py

本脚本逐条跑通报告里的 API 用法，输出实测数字，供报告引用。
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

EVAL_CONFIG = {
    "t_collar": 0.200,
    "percentage_of_length": 0.200,
    "evaluate_onset": True,
    "evaluate_offset": True,
    "event_matching_type": "optimal",
    "time_resolution": 1.0,
    "empty_system_output_handling": "zero_score",
    "dtc": 0.5, "gtc": 0.5, "cttc": 0.3, "e_max": 100.0,
    "alpha_ct_st": [(0, 0), (1, 0), (0, 1)],
    "n_operating_points": 50,
}


def build_event_lists(records):
    return [{"file": r["filename"], "event_label": r["event_label"],
             "event_onset": float(r["onset"]), "event_offset": float(r["offset"])}
            for r in records]


def evaluate(y_ref_df, y_est_df, durations, labels):
    import sed_eval
    cfg = EVAL_CONFIG
    ev_m = sed_eval.sound_event.EventBasedMetrics(
        event_label_list=labels, t_collar=cfg["t_collar"],
        percentage_of_length=cfg["percentage_of_length"],
        evaluate_onset=cfg["evaluate_onset"], evaluate_offset=cfg["evaluate_offset"],
        event_matching_type=cfg["event_matching_type"],
        empty_system_output_handling=cfg["empty_system_output_handling"])
    seg_m = sed_eval.sound_event.SegmentBasedMetrics(
        event_label_list=labels, time_resolution=cfg["time_resolution"])

    for f in y_ref_df.filename.unique():
        ref = build_event_lists(y_ref_df[y_ref_df.filename == f].to_dict("records"))
        est = build_event_lists(y_est_df[y_est_df.filename == f].to_dict("records"))
        ev_m.evaluate(reference_event_list=ref, estimated_event_list=est)
        seg_m.evaluate(reference_event_list=ref, estimated_event_list=est)

    total_s = float(sum(durations.values()))
    nsys = sum(ev_m.class_wise_count(c)["Nsys"] for c in labels)
    prec = ev_m.results_overall_metrics()["f_measure"]["precision"]
    fp = nsys - prec * nsys if nsys else 0.0

    return {
        "event": ev_m.results_class_wise_average_metrics()["f_measure"],
        "event_overall": ev_m.results_overall_metrics(),
        "segment": seg_m.results_class_wise_average_metrics()["f_measure"],
        "fa_per_hour": fp / (total_s / 3600.0),
        "hours": total_s / 3600.0,
        "report": str(ev_m),
    }


def mcnemar_exact(n01, n10):
    from scipy.stats import binomtest
    r = binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided")
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if (n01 + n10) else 0.0
    return {"stat": round(stat, 4), "p_exact": round(float(r.pvalue), 5), "n": n01 + n10}


def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    boot = v[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(lo), float(hi)


def main():
    ok = []

    # ---------- 1. sed_eval 事件级 / 段级 ----------
    ref = pd.DataFrame([
        ["a.wav", 0.0, 2.0, "cry"],
        ["a.wav", 5.0, 7.0, "cry"],
        ["b.wav", 1.0, 4.0, "impact"],
    ], columns=["filename", "onset", "offset", "event_label"])
    est = pd.DataFrame([
        ["a.wav", 0.1, 1.9, "cry"],
        ["a.wav", 5.0, 6.8, "cry"],
        ["b.wav", 1.2, 3.9, "impact"],
        ["b.wav", 8.0, 8.5, "cry"],          # 误报
    ], columns=["filename", "onset", "offset", "event_label"])
    labels = ["cry", "impact"]
    durations = {"a.wav": 10.0, "b.wav": 10.0}

    res = evaluate(ref, est, durations, labels)
    print("=" * 70)
    print("[1] sed_eval 事件级 / 段级")
    print("  事件级 macro-F1:", round(res["event"]["f_measure"], 4))
    print("  段级   macro-F1:", round(res["segment"]["f_measure"], 4))
    print("  FA/hour:", round(res["fa_per_hour"], 2), "| 总时长 h:", round(res["hours"], 4))
    ok.append(("sed_eval event+segment", True))

    # ---------- 2. psds_eval ----------
    import psds_eval
    ev = psds_eval.PSDSEval(
        dtc_threshold=EVAL_CONFIG["dtc"], gtc_threshold=EVAL_CONFIG["gtc"],
        cttc_threshold=EVAL_CONFIG["cttc"],
        ground_truth=ref, metadata=pd.DataFrame(
            [["a.wav", 10.0], ["b.wav", 10.0]], columns=["filename", "duration"]),
        duration_unit="hour")

    base = [("a.wav", 0.1, 1.9, "cry", 0.95), ("a.wav", 5.0, 6.8, "cry", 0.80),
            ("b.wav", 1.2, 3.9, "impact", 0.90), ("b.wav", 8.0, 8.5, "cry", 0.35),
            ("a.wav", 2.2, 2.5, "impact", 0.20)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for th in np.linspace(0.01, 0.99, EVAL_CONFIG["n_operating_points"]):
            det = pd.DataFrame([r[:4] for r in base if r[4] >= th],
                               columns=["filename", "onset", "offset", "event_label"])
            ev.add_operating_point(det, info={"threshold": round(float(th), 2)})
        print(f"\n[2] psds_eval  (期望 50 OP，实际接受 {ev.num_operating_points()} 个)")
        for ac, ast in EVAL_CONFIG["alpha_ct_st"]:
            s = ev.psds(alpha_ct=ac, alpha_st=ast, max_efpr=EVAL_CONFIG["e_max"])
            print(f"  PSDS(alpha_ct={ac}, alpha_st={ast}) = {s.value:.5f}")
            print(f"     PSD-ROC 点数: xp={len(s.plt.xp)} yp={len(s.plt.yp)}")
    ok.append(("psds_eval", True))

    # ---------- 3. 分类指标 ----------
    from sklearn.metrics import (f1_score, balanced_accuracy_score,
                                 average_precision_score)
    rng = np.random.default_rng(0)
    n = 200
    y_true = rng.integers(0, 4, n)
    y_pred = np.where(rng.random(n) < 0.7, y_true, rng.integers(0, 4, n))
    Y_true = np.eye(4)[y_true]
    S = rng.random((n, 4)) * 0.5 + Y_true * 0.5
    print("\n[3] 分类指标")
    print("  macro-F1   :", round(f1_score(y_true, y_pred, average="macro"), 4))
    print("  weighted-F1:", round(f1_score(y_true, y_pred, average="weighted"), 4))
    print("  BAcc       :", round(balanced_accuracy_score(y_true, y_pred), 4))
    print("  mAP        :", round(average_precision_score(Y_true, S, average="macro"), 4))
    print("  accuracy   :", round(float((y_true == y_pred).mean()), 4),
          "  <- 多类不平衡时最易虚高")
    ok.append(("sklearn classification", True))

    # ---------- 4. 显著性 ----------
    print("\n[4] 显著性")
    print("  McNemar(30,12):", mcnemar_exact(30, 12))
    print("  McNemar(20,18):", mcnemar_exact(20, 18))
    a = np.clip(np.random.default_rng(1).normal(0.62, 0.18, 120), 0, 1)
    b = np.clip(np.random.default_rng(2).normal(0.66, 0.18, 120), 0, 1)
    print("  A CI:", [round(x, 4) for x in bootstrap_ci(a)])
    print("  B CI:", [round(x, 4) for x in bootstrap_ci(b)])
    m, lo, hi = bootstrap_ci(b - a)
    print(f"  配对差 B-A = {m:.4f} [{lo:.4f}, {hi:.4f}] -> "
          f"{'显著' if lo > 0 or hi < 0 else '不显著'}")
    ok.append(("significance", True))

    # ---------- 5. 项目真实数据规模 ----------
    man = Path(__file__).resolve().parents[1] / "data" / "eval" / "MANIFEST.csv"
    if man.exists():
        m = pd.read_csv(man)
        print("\n[5] 本项目评测集")
        print(m.groupby("our_class").agg(
            n=("file", "count"), 总时长s=("duration", "sum")).round(1))
        print(f"  合计 {len(m)} 文件 / {m.duration.sum() / 3600:.3f} 小时")
        print("  标注字段:", list(m.columns))
        print("  → 无 onset/offset，事件级 F1 与 PSDS 需先补强标注")
        ok.append(("dataset audit", True))

    print("\n" + "=" * 70)
    print("全部片段运行通过:", all(v for _, v in ok))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
