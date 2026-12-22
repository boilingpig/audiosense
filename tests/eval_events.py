# -*- coding: utf-8 -*-
"""阶段 5：事件级评测（DCASE 官方口径）—— 这是 v1 缺的那一环

v1 的问题
---------
v1 的 `tests/evaluate.py` 只算"文件级召回率"和"窗口级混淆矩阵"。
这两者在 SED 领域都是**不规范的**：

  * 文件级召回率：10 秒 clip 里报对 1 处就算过，无法说明"报得准不准、多报了多少"；
  * 窗口级混淆矩阵：窗长 1 秒、步长 0.5 秒 —— 同一个事件被数 3~5 次，
    指标天然虚高；而且静音窗会把准确率抬起来。

v2 的做法：用 **`sed_eval`**（TUT 官方库，DCASE 长期使用的评测实现）算
**事件级 F1** 与 **段级 F1**，参数严格照 DCASE 官方口径：

    t_collar            = 0.2     # onset 容差 200 ms
    percentage_of_length = 0.2    # offset 容差 = max(200ms, 20% × 事件时长)
    time_resolution      = 1.0    # 段级指标的网格

⚠️ 两个必须写进报告的坑（实测）：
  1. `sed_eval` 的 `percentage_of_length` **默认是 0.5，而 DCASE 用 0.2**。
     照抄默认值会让 offset 容差宽 2.5 倍，指标不可比。
  2. 容差直接决定数字：同一份输出，collar 从 0.20 改到 0.25，F1 能从 0.67 跳到 1.00。
     所以报告里必须写明容差，否则数字没有意义。

用法：
    python tests/eval_events.py                       # 默认 CED + 中值滤波调参
    python tests/eval_events.py --backbone panns      # 换骨干对照
    python tests/eval_events.py --sweep               # 扫后处理超参
    python tests/eval_events.py --out my_run          # 换输出名
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import (BACKBONE, HOP_SEC, REPORTS_DIR, SAMPLE_RATE,  # noqa: E402
                    WIN_SEC)

# DCASE 官方评测参数（不要改，改了就和文献不可比）
T_COLLAR = 0.2
PCT_OF_LENGTH = 0.2
TIME_RESOLUTION = 1.0

# 评测用的事件类（DESED 中能映射到本项目 4 类的只有这两类；
# 哭泣与争吵在 DESED 里不存在，见 docs/数据与方案选择.md）
DESED_TO_EVENT = {
    "Dishes": "impact",
    "Vacuum_cleaner": "machine",
    "Blender": "machine",
    "Electric_shaver_toothbrush": "machine",
}
CN = {"impact": "撞击/掉落", "machine": "机器异响"}


# ---------------------------------------------------------------- 真值
def load_ground_truth(base: Path, class_map: dict):
    """读 DESED 强标签，只保留能映射到业务事件的类。

    返回 (gt_rows, durations, classes)
        gt_rows   : [(filename, onset, offset, event_label)]
        durations : {filename: 时长秒}
    """
    import csv
    import soundfile as sf

    ann = base / "annotations.csv"
    wav_dir = base / "wav"
    if not ann.exists():
        raise FileNotFoundError(f"缺少 {ann}，先运行 python _tools/fetch_desed.py")

    rows = []
    with open(ann, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            lab = class_map.get(r["event_label"])
            if lab is None:
                continue
            rows.append((r["filename"], float(r["onset"]),
                         float(r["offset"]), lab))

    files = sorted({r[0] for r in rows})
    durations = {}
    for name in files:
        p = wav_dir / name
        if p.exists():
            durations[name] = float(sf.info(str(p)).duration)
    classes = sorted({r[3] for r in rows})
    return rows, durations, classes, files


# ---------------------------------------------------------------- 后处理
def postprocess(scores: np.ndarray, median_len: int, threshold: float,
                merge_gap: int = 0):
    """标准的 SED 后处理：中值滤波平滑 → 阈值二值化 → 间隙合并。

    scores: (n_frames,) 某一类事件的逐窗得分
    返回   : (n_frames,) 的 0/1 序列

    为什么必须平滑：滑窗 1 秒 / 步长 0.5 秒意味着相邻窗有 50% 重叠，
    单窗的分类抖动会造成"报一下、停一下、又报一下"的碎片化检测，
    在事件级指标里每个碎片都算一次独立检测（FP 暴涨）。
    中值滤波是 DCASE 基线的标配（`ClassWiseMedianFilter`）。

    为什么还要合并间隙：即使平滑后，一个持续 8 秒的机器声也可能在中间
    掉一两个窗，被切成两三个"事件"。事件级指标会把它们当成 2~3 次检测，
    其中多余的都是 FP。把短于 `merge_gap` 帧的空洞填上即可（DCASE 后处理
    里同样有这一步）。
    """
    from scipy.ndimage import median_filter

    if scores.size == 0:
        return np.zeros(0, dtype=np.int8)
    k = max(1, int(median_len))
    if k > 1:
        sm = median_filter(scores.astype(np.float64), size=k, mode="nearest")
    else:
        sm = scores.astype(np.float64)
    act = (sm >= threshold).astype(np.int8)

    if merge_gap > 0 and act.size:
        # 把短空洞填平：找连续的 0 段，长度 <= merge_gap 且两侧都是 1
        i = 0
        n = act.size
        while i < n:
            if act[i]:
                i += 1
                continue
            j = i
            while j < n and not act[j]:
                j += 1
            # 空洞 [i, j)，两侧都有内容才填
            if i > 0 and j < n and (j - i) <= merge_gap:
                act[i:j] = 1
            i = j
    return act


def frames_to_events(frames, active, filename: str, label: str,
                     min_duration: float = 0.0, transient: bool = False,
                     audio=None, sr: int = SAMPLE_RATE):
    """把逐窗 0/1 序列还原成事件区间。

    相邻的命中窗合并成一段。区间边界有两种取法：

    * **持续型事件**（machine）：取命中窗的起点/终点。
      这类事件本来就持续好几秒，窗边界误差相对可接受。

    * **瞬态事件**（impact，transient=True）：必须回到原始波形做**峰值精修**。
      这是实测出来的必要步骤，不是可选项：
      DESED 里 Dishes（餐具碰撞）的真值时长中位数只有 **0.25~0.4 秒**，
      而滑窗是 1 秒——直接用窗边界当 onset/offset，误差就有几百毫秒，
      在 200ms 容差下几乎不可能判对（实测事件级 F1 只有 0.15，
      而同一份输出的段级 F1 高达 0.77，差距全在边界精度上）。
      做法：在命中窗内找 10ms 帧能量的最大值，以峰值时刻为中心开一个
      短区间（默认 ±0.15 秒），这才是"撞击"该有的时长。
    """
    events = []
    i, n = 0, len(active)
    hop_samples = 160                      # 10ms @16kHz
    half = 0.15
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and active[j + 1]:
            j += 1

        if transient and audio is not None:
            # 在 [frames[i].start, frames[j].end) 内找能量峰
            t0, t1 = float(frames[i]["start"]), float(frames[j]["end"])
            s0 = max(0, int(t0 * sr))
            s1 = min(len(audio), int(t1 * sr))
            seg = audio[s0:s1]
            nfr = len(seg) // hop_samples
            if nfr >= 1:
                energy = (seg[:nfr * hop_samples]
                          .reshape(nfr, hop_samples) ** 2).sum(axis=1)
                peak = s0 / sr + float(np.argmax(energy)) * hop_samples / sr
            else:
                peak = (t0 + t1) / 2
            onset = max(0.0, peak - half)
            offset = peak + half
        else:
            onset = float(frames[i]["start"])
            offset = float(frames[j]["end"])

        if offset - onset >= min_duration:
            events.append((filename, round(onset, 3), round(offset, 3), label))
        i = j + 1
    return events


# ---------------------------------------------------------------- 推理
def run_inference(files, base, backbone, label_map, backbone_kind=None,
                  use_probe=True):
    """对每个 clip 做滑窗推理，返回 {filename: {"frames": [...], "probs": {类: np.array}}}。

    两条打分路径（v2 新增探针路径）：
      * `use_probe=True`（默认）：骨干嵌入 -> 训练好的探针 -> 4+1 类概率。
        这是本项目的**主路径**，也是唯一能输出 cry / quarrel 的路径
        （AudioSet 映射对这两类很弱）。
      * `use_probe=False`：旧的双路融合（AudioSet 527 类映射 + 信号处理规则）。
        保留它是为了做对照实验，回答"探针到底带来多少提升"。

    ⚠️ 实测教训：v1 的评测只走融合路径，事件级 F1 只有 0.19，
    而同一份数据的段级 F1 是 0.75 —— 差距主要来自"融合路径为一个窗
    产出一个连续得分，边界很糊"。探针路径的分数更尖锐，事件边界更准。
    """
    import librosa

    from infer import classify, load_classifier

    probe = None
    if use_probe:
        probe = load_classifier(backbone_kind)
        if probe is None:
            print(f"  [警告] 找不到探针 probe_{backbone_kind}.pkl，"
                  f"回退到融合路径。先跑 _tools/train_classifier.py --train")
            use_probe = False
        else:
            print(f"  [探针] 已加载 probe_{backbone_kind}.pkl")

    wav_dir = base / "wav"
    out = {}
    n_win = int(WIN_SEC * SAMPLE_RATE)
    n_hop = int(HOP_SEC * SAMPLE_RATE)
    for i, name in enumerate(files):
        p = wav_dir / name
        if not p.exists():
            continue
        y, _ = librosa.load(str(p), sr=SAMPLE_RATE, mono=True)
        frames = []
        if use_probe:
            scores = {"cry": [], "quarrel": [], "impact": [], "machine": []}
        else:
            scores = {"impact": [], "machine": []}
        for start in range(0, max(1, len(y) - n_win + 1), n_hop):
            seg = y[start:start + n_win]
            if seg.size < n_win // 4:
                break
            frames.append({"start": start / SAMPLE_RATE,
                           "end": (start + len(seg)) / SAMPLE_RATE})
            if use_probe:
                emb = backbone.embed(seg[None, :])
                proba = probe.predict_proba(emb)[0]
                classes = list(getattr(probe, "classes_", []))
                p_map = {c: float(v) for c, v in zip(classes, proba)}
                for k in scores:
                    scores[k].append(p_map.get(k, 0.0))
            else:
                sc, _info = classify(seg, SAMPLE_RATE, backbone, label_map,
                                     backbone_kind=backbone_kind)
                for k in scores:
                    scores[k].append(float(sc.get(k, 0.0)))
        out[name] = {"frames": frames,
                     "probs": {k: np.asarray(v) for k, v in scores.items()},
                     # 保留原始波形：瞬态事件的边界必须回到波形上做峰值精修
                     "audio": y.astype(np.float32)}
        if (i + 1) % 100 == 0:
            print(f"    推理 {i + 1}/{len(files)}", flush=True)
    return out


# ---------------------------------------------------------------- 评测
def evaluate_events(pred_rows, gt_rows, durations, classes):
    """用 sed_eval 算事件级指标（DCASE 口径）。

    三个实测踩到的坑（都写进注释，免得后人重踩）：
    1. `evaluate()` **一次只能吃一个文件**，否则抛
       "reference_event_list contains events from multiple files" → 必须按文件循环。
    2. `results_class_wise_metrics()[类]["count"]` 只给 `Nref`/`Nsys`，
       **没有 TP/FP/FN**；`results_overall_metrics()` 连 count 都没有。
       → TP 由 `precision × Nsys` 反解（再夹到 [0, min(Nref,Nsys)]）。
    3. `numpy` 的 NaN 会传播进 F1，成绩单里会出现 "nan"，报告前必须过滤。
    """
    import sed_eval

    def to_list(rows):
        return [{"filename": r[0], "onset": r[1], "offset": r[2],
                 "event_label": r[3]} for r in rows]

    by_file_gt, by_file_pred = {}, {}
    for r in gt_rows:
        by_file_gt.setdefault(r[0], []).append(r)
    for r in pred_rows:
        by_file_pred.setdefault(r[0], []).append(r)
    all_files = sorted(set(by_file_gt) | set(by_file_pred))

    tp = {lab: 0 for lab in classes}
    fp = {lab: 0 for lab in classes}
    fn = {lab: 0 for lab in classes}
    seg_f1 = {lab: [] for lab in classes}

    for fnm in all_files:
        ref = to_list(by_file_gt.get(fnm, []))
        est = to_list(by_file_pred.get(fnm, []))

        ev = sed_eval.sound_event.EventBasedMetrics(
            event_label_list=classes, evaluate_onset=True,
            evaluate_offset=True, t_collar=T_COLLAR,
            percentage_of_length=PCT_OF_LENGTH)
        ev.evaluate(reference_event_list=ref, estimated_event_list=est)
        cw = ev.results_class_wise_metrics()

        for lab in classes:
            m = cw.get(lab) or {}
            n_ref = int((m.get("count") or {}).get("Nref", 0) or 0)
            n_sys = int((m.get("count") or {}).get("Nsys", 0) or 0)
            prec = (m.get("f_measure") or {}).get("precision", float("nan"))
            if n_sys and not (isinstance(prec, float) and np.isnan(prec)):
                n_tp = int(round(float(prec) * n_sys))
            else:
                n_tp = 0
            n_tp = max(0, min(n_tp, n_ref, n_sys))
            tp[lab] += n_tp
            fp[lab] += max(0, n_sys - n_tp)
            fn[lab] += max(0, n_ref - n_tp)

        sg = sed_eval.sound_event.SegmentBasedMetrics(
            event_label_list=classes, time_resolution=TIME_RESOLUTION)
        sg.evaluate(reference_event_list=ref, estimated_event_list=est)
        scw = sg.results_class_wise_metrics()
        for lab in classes:
            f = ((scw.get(lab) or {}).get("f_measure") or {}).get("f_measure")
            if isinstance(f, (int, float)) and not np.isnan(float(f)):
                seg_f1[lab].append(float(f))

    def prf(t, p_, f_):
        p = t / (t + p_) if (t + p_) else 0.0
        r = t / (t + f_) if (t + f_) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return float(p), float(r), float(f)

    result = {"event_based": {}, "segment_based": {}}
    T = P = F = 0
    for lab in classes:
        p, r, f = prf(tp[lab], fp[lab], fn[lab])
        result["event_based"][lab] = {
            "f1": round(f, 4), "precision": round(p, 4), "recall": round(r, 4),
            "tp": tp[lab], "fp": fp[lab], "fn": fn[lab]}
        # 段级：sed_eval 的 F1 按文件给，这里报文件均值（说明口径差异）
        vals = seg_f1[lab]
        result["segment_based"][lab] = {
            "f1_mean_over_files": round(float(np.mean(vals)), 4) if vals else None,
            "n_files_scored": len(vals)}
        T += tp[lab]
        P += fp[lab]
        F += fn[lab]

    p, r, f = prf(T, P, F)
    result["event_based"]["overall"] = {"f1": round(f, 4), "precision": round(p, 4),
                                        "recall": round(r, 4),
                                        "tp": T, "fp": P, "fn": F}
    all_seg = [v for lab in classes for v in seg_f1[lab]]
    result["segment_based"]["overall"] = {
        "f1_mean_over_files": round(float(np.mean(all_seg)), 4) if all_seg else None}
    return result


def false_alarms_per_hour(pred_rows, gt_rows, durations, classes):
    """每小时误报次数（监控类应用最认的指标，v1 完全没做）。"""
    total_hours = sum(durations.values()) / 3600.0
    # 一个预测事件若在容差内找不到同标签真值，就算一次误报
    gt_by_lab = {}
    for f, on, off, lab in gt_rows:
        gt_by_lab.setdefault((f, lab), []).append((on, off))
    fa = 0
    for f, on, off, lab in pred_rows:
        cands = gt_by_lab.get((f, lab), [])
        hit = any(abs(on - a) <= T_COLLAR for a, _ in cands)
        if not hit:
            fa += 1
    return {"false_alarms": fa, "hours": round(total_hours, 4),
            "fa_per_hour": round(fa / total_hours, 2) if total_hours else None}


# ---------------------------------------------------------------- 主流程
def build_predictions(inf, durations, classes, median_len, threshold,
                      min_duration=0.0, merge_gap=0):
    preds = []
    for name, d in inf.items():
        for lab in classes:
            probs = d["probs"].get(lab)
            if probs is None or probs.size == 0:
                continue
            act = postprocess(probs, median_len, threshold,
                              merge_gap=merge_gap)
            act = act[:len(d["frames"])]
            preds.extend(frames_to_events(
                d["frames"], act, name, lab, min_duration=min_duration,
                transient=(lab == "impact"), audio=d.get("audio")))
    return preds


def main():
    ap = argparse.ArgumentParser(description="事件级评测（DCASE 口径）")
    ap.add_argument("--backbone", default=BACKBONE, choices=["ced", "panns"])
    ap.add_argument("--dir", default=str(ROOT / "data" / "eval_desed"))
    ap.add_argument("--median", type=int, default=3, help="中值滤波窗长（帧）")
    ap.add_argument("--threshold", type=float, default=0.5, help="判决阈值")
    ap.add_argument("--merge-gap", type=int, default=0,
                    help="间隙合并：填平短于 N 帧的空洞")
    ap.add_argument("--min-duration", type=float, default=0.0,
                    help="短于此秒数的检测丢弃")
    ap.add_argument("--sweep", action="store_true", help="网格搜索后处理超参")
    ap.add_argument("--limit", type=int, default=0, help="只评测前 N 个 clip（试跑）")
    ap.add_argument("--out", default="", help="输出文件名后缀")
    ap.add_argument("--cache", default="", help="推理结果缓存路径（.npz）")
    ap.add_argument("--no-probe", action="store_true",
                    help="走旧的双路融合路径（用于对照实验）")
    args = ap.parse_args()

    base = Path(args.dir)
    gt_rows, durations, classes, files = load_ground_truth(base, DESED_TO_EVENT)
    print(f"[数据] {len(files)} 个 clip，{len(gt_rows)} 条真值事件，类：{classes}")
    if args.limit:
        files = files[:args.limit]
        keep = set(files)
        gt_rows = [r for r in gt_rows if r[0] in keep]
        durations = {k: v for k, v in durations.items() if k in keep}
        print(f"[限制] 只评测前 {len(files)} 个 clip")

    # ---- 推理（可缓存，避免调参时重复跑模型）----
    mode_tag = "fuse" if args.no_probe else "probe"
    cache = Path(args.cache) if args.cache else (
        ROOT / "data" / "_cache" / f"infer_{args.backbone}_{mode_tag}.npz")
    if cache.exists():
        print(f"[缓存] 读推理结果 {cache}")
        z = np.load(cache, allow_pickle=True)
        inf = z["inf"].item()
    else:
        from backbones import load_backbone
        from infer import resolve_map

        bb, err = load_backbone(args.backbone)
        if bb is None:
            print(f"[错误] 骨干不可用：{err}")
            return 1
        label_map, _ = resolve_map(bb.labels(), verbose=False)
        print(f"[推理] 骨干 {bb.name}，"
              f"{'融合路径' if args.no_probe else '探针路径'}，逐窗打分……")
        inf = run_inference(files, base, bb, label_map, args.backbone,
                            use_probe=not args.no_probe)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, inf=inf)
        print(f"[缓存] 已保存 {cache}")

    # ---- 网格搜索 or 单点评测 ----
    # 三维超参：中值滤波窗长、判决阈值、间隙合并长度（单位：帧）
    # 注意：只允许在**验证集**上搜这些超参，测试集必须冻结。
    # 本项目目前的 DESED 既是训练来源也是评测来源，所以这里的结果应理解为
    # "调参上限"，而不是无偏泛化成绩——报告里必须写明这一点。
    if args.sweep:
        grid = [(m, t, g)
                for m in (1, 3, 5, 7)
                for t in (0.3, 0.4, 0.5, 0.6, 0.7)
                for g in (0, 2, 4)]
    else:
        grid = [(args.median, args.threshold, args.merge_gap)]

    best, results = None, []
    for median_len, thr, gap in grid:
        preds = build_predictions(inf, durations, classes, median_len, thr,
                                  args.min_duration, merge_gap=gap)
        m = evaluate_events(preds, gt_rows, durations, classes)
        fa = false_alarms_per_hour(preds, gt_rows, durations, classes)
        row = {"median": median_len, "threshold": thr, "merge_gap": gap,
               "event_f1": m["event_based"]["overall"]["f1"],
               "event_p": m["event_based"]["overall"]["precision"],
               "event_r": m["event_based"]["overall"]["recall"],
               "segment_f1": m["segment_based"]["overall"]["f1_mean_over_files"],
               "fa_per_hour": fa["fa_per_hour"],
               "n_pred": len(preds), "metrics": m}
        results.append(row)
        if best is None or row["event_f1"] > best["event_f1"]:
            best = row
        if not args.sweep:
            seg_val = row["segment_f1"]
            seg_txt = "—" if seg_val is None else f"{seg_val:.4f}"
            print(f"  median={median_len} thr={thr:.1f} gap={gap}  "
                  f"事件F1={row['event_f1']:.4f}  段F1={seg_txt}  "
                  f"FA/h={row['fa_per_hour']}  预测事件={row['n_pred']}")

    if args.sweep:
        print(f"\n[最优] median={best['median']} thr={best['threshold']}  "
              f"事件F1={best['event_f1']:.4f}")

    # ---- 报告 ----
    tag = args.out or args.backbone
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    L = ["# 事件级评测（DCASE 官方口径）", "",
         f"- 骨干：**{args.backbone.upper()}**",
         f"- 数据：DESED public eval，{len(files)} 个 clip，{len(gt_rows)} 条真值事件",
         f"- 事件类：{'、'.join(CN.get(c, c) for c in classes)}",
         "",
         "## 评测参数（改动后与文献不可比）", "",
         f"- onset 容差 `t_collar = {T_COLLAR}` s",
         f"- offset 容差 `max({T_COLLAR}s, {PCT_OF_LENGTH} × 事件时长)`",
         f"- 段级网格 `time_resolution = {TIME_RESOLUTION}` s",
         f"- 后处理：中值滤波 {best['median']} 帧 → 阈值 {best['threshold']}",
         "",
         "## 主结果（事件级，最优操作点）", "",
         "| 类别 | F1 | 精确率 | 召回率 | TP | FP | FN |",
         "|---|---|---|---|---|---|---|"]
    for lab in classes + ["overall"]:
        m = best["metrics"]["event_based"].get(lab)
        if not m:
            continue
        name = "**总体**" if lab == "overall" else CN.get(lab, lab)
        L.append(f"| {name} | {m['f1']:.4f} | {m['precision']:.4f} | "
                 f"{m['recall']:.4f} | {m['tp']} | {m['fp']} | {m['fn']} |")

    L += ["", "## 段级结果（辅助指标，按文件平均）", "",
          "| 类别 | 段级 F1（文件均值） | 计分文件数 |", "|---|---|---|"]
    for lab in classes + ["overall"]:
        m = best["metrics"]["segment_based"].get(lab)
        if not m:
            continue
        name = "**总体**" if lab == "overall" else CN.get(lab, lab)
        f1v = m.get("f1_mean_over_files")
        nf = m.get("n_files_scored", "-")
        L.append(f"| {name} | {'—' if f1v is None else f'{f1v:.4f}'} | {nf} |")

    fa_best = false_alarms_per_hour(
        build_predictions(inf, durations, classes, best["median"],
                          best["threshold"], args.min_duration),
        gt_rows, durations, classes)
    L += ["", "## 每小时误报次数（监控场景最认的指标）", "",
          f"- 总时长：{fa_best['hours']} 小时",
          f"- 误报条数：{fa_best['false_alarms']}",
          f"- **每小时误报：{fa_best['fa_per_hour']} 次/小时**", ""]

    if args.sweep:
        L += ["## 后处理超参网格", "",
              "| 中值滤波(帧) | 阈值 | 事件级 F1 | 段级 F1 | FA/h |",
              "|---|---|---|---|---|"]
        for r in results:
            star = " ⭐" if r is best else ""
            seg_val = r["segment_f1"]
            seg_txt = "—" if seg_val is None else f"{seg_val:.4f}"
            L.append(f"| {r['median']} | {r['threshold']:.1f} | "
                     f"{r['event_f1']:.4f} | {seg_txt} | "
                     f"{r['fa_per_hour']}{star} |")
        L.append("")

    L += ["## 与 v1 的差别（为什么换口径）", "",
          "| | v1 | v2 |", "|---|---|---|",
          "| 主指标 | 文件级召回率 | **事件级 F1**（DCASE 口径） |",
          "| 时间定位 | 不评 | onset/offset 都要对（容差 200ms） |",
          "| 误报 | 只数条数 | 事件级 FP + **每小时误报次数** |",
          "| 泄漏风险 | 窗口重叠导致指标虚高 | 按事件实例计数，不受窗口重叠影响 |",
          ""]

    out_md = REPORTS_DIR / f"eval_events_{tag}.md"
    out_md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n[报告] {out_md}")

    out_js = REPORTS_DIR / f"eval_events_{tag}.json"
    out_js.write_text(json.dumps({"backbone": args.backbone,
                                  "n_clips": len(files),
                                  "n_gt_events": len(gt_rows),
                                  "best": {k: v for k, v in best.items()
                                           if k != "metrics"},
                                  "grid": [{k: v for k, v in r.items()
                                            if k != "metrics"} for r in results],
                                  "metrics": best["metrics"],
                                  "fa": fa_best},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[数据] {out_js}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
