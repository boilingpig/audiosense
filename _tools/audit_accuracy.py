# -*- coding: utf-8 -*-
"""端到端准确率审计：把"不准确"拆成可定位的环节。

用户反馈"识别总不准确"。这句话本身没法直接优化，必须先定位：
  错误是在「分类头判错」「阈值不合适」「事件合并丢了」「窗长太粗」
  还是「根本不该报的时候报了（误报）」？

本脚本按四个层次逐级测量，每层的结论都指向不同的修法：

  L1 窗口级：给定一个 1 秒窗，探针判对了吗？
     → 错得多说明是分类器/特征问题
  L2 阈值级：用不同阈值，精确率/召回率怎么变？
     → 说明判决阈值是否该调
  L3 事件级：把整段音频跑完整 pipeline，报出的事件对不对？
     → 错得多说明是时序判定/合并逻辑问题
  L4 误报级：在"无事件"音频上，报了多少假警报？
     → 这是用户最直观感受到的"不准确"

用法：
    python _tools/audit_accuracy.py
    python _tools/audit_accuracy.py --backbone ced --detail
"""
import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import HOP_SEC, SAMPLE_RATE, WIN_SEC  # noqa: E402

CN = {"cry": "哭泣", "quarrel": "争吵", "impact": "撞击/掉落",
      "machine": "机器异响", "glass": "玻璃破碎", "alarm": "警报声",
      "knock": "敲门", "water": "水声/漏水", "none": "无事件"}
KEYS = ["cry", "quarrel", "impact", "machine", "glass", "alarm", "knock", "water"]

DATA = ROOT / "data" / "train_8cls"


# ---------------------------------------------------------------- 数据
def load_split(holdout_ratio=0.2, seed=2026):
    """按文件分组切出训练/测试，保证同一个文件不会跨两边。

    注意：探针训练用的是它自己的划分（随机种子 2026）。
    这里独立再切一次，**会比真实成绩更差**——因为探针可能见过这些文件。
    真正干净的评估要看探针保存的 holdout_files。
    所以本脚本额外提供 --use-probe-holdout 选项。
    """
    by_class = defaultdict(list)
    with open(DATA / "manifest.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by_class[r["label"]].append(DATA / r["path"])

    rng = random.Random(seed)
    test = []
    for lab, ps in by_class.items():
        ps = sorted(ps)
        rng.shuffle(ps)
        n = max(1, int(round(len(ps) * holdout_ratio)))
        test.extend((p, lab) for p in ps[:n])
    return test


def load_probe_holdout():
    """读探针训练时记录的 holdout 文件列表（真正的隔离测试集）。"""
    import pickle

    p = ROOT / "models" / "probe_ced.pkl"
    if not p.exists():
        return None
    d = pickle.load(open(p, "rb"))
    names = set(d.get("holdout_files", []))
    if not names:
        return None
    by_class = defaultdict(list)
    with open(DATA / "manifest.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if Path(r["path"]).name in names:
                by_class[r["label"]].append(DATA / r["path"])
    out = []
    for lab, ps in by_class.items():
        out.extend((p, lab) for p in ps)
    return out


# ---------------------------------------------------------------- L1
def level1_window(bb, probe, items, max_per_class=60):
    """窗口级：每类取 N 个文件，各自取能量最大窗，看判对没有。"""
    import librosa

    n_win = int(WIN_SEC * SAMPLE_RATE)
    rng = random.Random(0)
    by_class = defaultdict(list)
    for p, lab in items:
        by_class[lab].append(p)

    print("\n" + "=" * 76)
    print("L1 窗口级准确率（每类取能量最大的 1 秒窗）")
    print("=" * 76)
    print(f"{'类别':10}{'样本':>6}{'判对':>6}{'准确率':>9}   最常被判成")
    print("-" * 76)
    total, correct = 0, 0
    conf = Counter()
    for lab in KEYS + ["none"]:
        ps = by_class.get(lab, [])
        if not ps:
            continue
        rng.shuffle(ps)
        ps = ps[:max_per_class]
        ok = 0
        wrong = Counter()
        for p in ps:
            try:
                y, _ = librosa.load(str(p), sr=SAMPLE_RATE, mono=True)
            except Exception:
                continue
            if y.size < n_win:
                y = np.pad(y, (0, n_win - y.size))
            else:
                stride = n_win // 2
                best, be = 0, -1.0
                for s in range(0, y.size - n_win + 1, stride):
                    e = float(np.sum(y[s:s + n_win] ** 2))
                    if e > be:
                        best, be = s, e
                y = y[best:best + n_win]
            emb = bb.embed(y[None, :])
            proba = probe.predict_proba(emb)[0]
            pred = probe.classes_[int(np.argmax(proba))]
            total += 1
            if pred == lab:
                ok += 1
                correct += 1
            else:
                wrong[pred] += 1
                conf[(lab, pred)] += 1
        rate = ok / len(ps) * 100 if ps else 0
        top = wrong.most_common(2)
        tops = "、".join(f"{CN.get(k, k)}×{v}" for k, v in top) or "—"
        print(f"{CN[lab]:10}{len(ps):>6}{ok:>6}{rate:>8.1f}%   {tops}")
    print("-" * 76)
    print(f"{'总体':10}{total:>6}{correct:>6}{correct / total * 100:>8.1f}%")
    return conf


# ---------------------------------------------------------------- L2
def level2_threshold(bb, probe, items, max_per_class=40):
    """阈值级：不同判决阈值下的精确率/召回率。"""
    import librosa

    n_win = int(WIN_SEC * SAMPLE_RATE)
    rng = random.Random(1)
    by_class = defaultdict(list)
    for p, lab in items:
        by_class[lab].append(p)

    # 收集 (每类概率向量, 真标签)
    samples = []
    for lab, ps in by_class.items():
        rng.shuffle(ps)
        for p in ps[:max_per_class]:
            try:
                y, _ = librosa.load(str(p), sr=SAMPLE_RATE, mono=True)
            except Exception:
                continue
            if y.size < n_win:
                y = np.pad(y, (0, n_win - y.size))
            else:
                stride = n_win // 2
                best, be = 0, -1.0
                for s in range(0, y.size - n_win + 1, stride):
                    e = float(np.sum(y[s:s + n_win] ** 2))
                    if e > be:
                        best, be = s, e
                y = y[best:best + n_win]
            proba = probe.predict_proba(bb.embed(y[None, :]))[0]
            samples.append((dict(zip(probe.classes_, proba)), lab))

    print("\n" + "=" * 76)
    print("L2 判决阈值扫描（把某类概率 >= 阈值就报该类）")
    print("=" * 76)
    print(f"{'阈值':>6}{'精确率':>10}{'召回率':>10}{'F1':>8}{'误报数':>9}{'漏报数':>9}")
    print("-" * 76)
    for thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        tp = fp = fn = 0
        for proba, lab in samples:
            # 只看非 none 类：取最大且超阈值的
            cands = [(k, v) for k, v in proba.items() if k != "none" and v >= thr]
            if cands:
                pred = max(cands, key=lambda kv: kv[1])[0]
            else:
                pred = "none"
            if lab == "none":
                if pred != "none":
                    fp += 1
            elif pred == lab:
                tp += 1
            elif pred == "none":
                fn += 1
            else:
                fp += 1
                fn += 1
        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        f = 2 * p * r / (p + r) if p + r else 0
        print(f"{thr:>6.1f}{p * 100:>9.1f}%{r * 100:>9.1f}%{f * 100:>7.1f}%"
              f"{fp:>9}{fn:>9}")


# ---------------------------------------------------------------- L3
def level3_event(bb, label_map, items, max_per_class=25):
    """事件级：跑完整 pipeline，看报出的第一个事件的类型对不对。"""
    from infer import classify, load_tagger
    from pipeline import decide, sliding_inference

    print("\n" + "=" * 76)
    print("L3 事件级（完整 pipeline：滑窗 → 时序判定 → 互斥抑制）")
    print("=" * 76)
    print(f"{'类别':10}{'样本':>6}{'出事件':>8}{'类型对':>8}{'事件F1':>9}   典型错误")
    print("-" * 76)

    rng = random.Random(2)
    by_class = defaultdict(list)
    for p, lab in items:
        by_class[lab].append(p)

    tot_tp = tot_fp = tot_fn = 0
    for lab in KEYS:
        ps = by_class.get(lab, [])
        if not ps:
            continue
        rng.shuffle(ps)
        ps = ps[:max_per_class]
        got = right = 0
        errs = Counter()
        tp = fp = fn = 0
        for p in ps:
            try:
                import librosa
                y, _ = librosa.load(str(p), sr=SAMPLE_RATE, mono=True)
            except Exception:
                continue
            frames = sliding_inference(y, SAMPLE_RATE, bb, label_map,
                                       backbone_kind="ced")
            events = decide(frames, y=y, sr=SAMPLE_RATE)
            types = [e["type"] for e in events]
            if types:
                got += 1
                if lab in types:
                    right += 1
                    tp += 1
                    # 同类多报的算误报
                    fp += max(0, types.count(lab) - 1)
                else:
                    fp += 1
                    errs[types[0]] += 1
            else:
                fn += 1
                errs["未检出"] += 1
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        top = errs.most_common(2)
        tops = "、".join(f"{CN.get(k, k)}×{v}" for k, v in top) or "—"
        print(f"{CN[lab]:10}{len(ps):>6}{got:>8}{right:>8}{f1 * 100:>8.1f}%   {tops}")
    print("-" * 76)
    P = tot_tp / (tot_tp + tot_fp) if tot_tp + tot_fp else 0
    R = tot_tp / (tot_tp + tot_fn) if tot_tp + tot_fn else 0
    F = 2 * P * R / (P + R) if P + R else 0
    print(f"{'合计':10}{'':>6}{'':>8}{'':>8}{F * 100:>8.1f}%"
          f"   TP={tot_tp} FP={tot_fp} FN={tot_fn}")


# ---------------------------------------------------------------- L4
def level4_false_alarm(bb, label_map, items, max_n=80):
    """误报级：在 none（正常环境声）上跑完整 pipeline，数假警报。"""
    from pipeline import decide, sliding_inference

    print("\n" + "=" * 76)
    print("L4 误报率（在「无事件」音频上跑完整 pipeline）")
    print("=" * 76)

    ps = [p for p, lab in items if lab == "none"]
    if not ps:
        print("  没有 none 样本")
        return
    rng = random.Random(3)
    rng.shuffle(ps)
    ps = ps[:max_n]

    import librosa

    n_files = 0
    n_false = 0
    fa_types = Counter()
    total_sec = 0.0
    for p in ps:
        try:
            y, _ = librosa.load(str(p), sr=SAMPLE_RATE, mono=True)
        except Exception:
            continue
        n_files += 1
        total_sec += len(y) / SAMPLE_RATE
        frames = sliding_inference(y, SAMPLE_RATE, bb, label_map,
                                   backbone_kind="ced")
        events = decide(frames, y=y, sr=SAMPLE_RATE)
        if events:
            n_false += 1
            for e in events:
                fa_types[e["type"]] += 1

    rate = n_false / n_files * 100 if n_files else 0
    per_hour = (sum(fa_types.values()) / total_sec * 3600) if total_sec else 0
    print(f"  测试文件 {n_files} 个，总时长 {total_sec / 60:.1f} 分钟")
    print(f"  至少报出 1 个假事件的：{n_false} 个（{rate:.1f}%）")
    print(f"  假事件总数 {sum(fa_types.values())} → "
          f"**每小时 {per_hour:.0f} 次**")
    if fa_types:
        print("  误报类型分布：")
        for k, v in fa_types.most_common():
            print(f"      {CN.get(k, k):10} {v}")


def main():
    ap = argparse.ArgumentParser(description="端到端准确率审计")
    ap.add_argument("--backbone", default="ced", choices=["ced", "panns"])
    ap.add_argument("--use-probe-holdout", action="store_true",
                    help="用探针训练时隔离的测试集（最真实）")
    ap.add_argument("--detail", action="store_true", help="输出混淆细节")
    args = ap.parse_args()

    from backbones import get_backbone
    from infer import load_classifier, load_tagger, resolve_map

    print("=" * 76)
    print(f"准确率审计 · 骨干 {args.backbone}")
    print("=" * 76)

    bb, err = load_tagger(args.backbone)
    if bb is None:
        print(f"[错误] 骨干不可用：{err}")
        return 1
    probe = load_classifier(args.backbone)
    if probe is None:
        print("[错误] 探针未加载")
        return 1
    label_map, _ = resolve_map(bb.labels(), verbose=False)

    print(f"骨干：{bb.name}")
    print(f"探针：{len(probe.classes_)} 类 {list(probe.classes_)}")

    items = None
    if args.use_probe_holdout:
        items = load_probe_holdout()
        if items:
            print(f"测试集：探针训练时隔离的 {len(items)} 个文件（最真实）")
    if not items:
        items = load_split()
        print(f"测试集：独立随机切分的 {len(items)} 个文件")
        print("  ⚠️ 这些文件探针可能训练时见过，成绩会偏乐观")

    cnt = Counter(lab for _, lab in items)
    print(f"  分布：{ {CN[k]: v for k, v in cnt.items()} }")

    level1_window(bb, probe, items)
    level2_threshold(bb, probe, items)
    level3_event(bb, label_map, items)
    level4_false_alarm(bb, label_map, items)

    print("\n" + "=" * 76)
    print("结论怎么看")
    print("=" * 76)
    print("""
  L1 高、L3 低   → 分类器没问题，是时序判定/合并丢了事件
  L1 低         → 分类器本身不行，需要补数据或换特征
  L2 在某阈值最好 → 按那个值调 config 里的 RULES
  L4 高         → 误报太多，用户会觉得"总在乱报"
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
