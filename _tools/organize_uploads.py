# -*- coding: utf-8 -*-
r"""把 data/uploads 里带标签的上传录音按类别重命名，并同步更新 index.csv。

规则：
    <原文件名>  ->  <类别>_<两位序号>.wav
    例如 up_20261222_215335_录音_....wav (label=敲门) -> 敲门_01.wav
    标签别名会归一：谈话/交谈 -> 交谈；撞击掉落 -> 撞击；机器异响 -> 机器；
    安静/说话/背景/底噪 -> 安静 等。
    没有 label 的记录、未登记在 index.csv 里的文件（如自定义类样本 cls_*.wav）不动。

用法：
    python _tools\organize_uploads.py              # 预览（不改文件）
    python _tools\organize_uploads.py --apply      # 实际重命名并更新 index.csv
    python _tools\organize_uploads.py --dir data\uploads --apply
"""
import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPLOADS_DIR = ROOT / "data" / "uploads"

# 标签别名 -> 规范中文类别名
CANON = {
    "cry": "哭泣", "哭泣": "哭泣", "哭声": "哭泣", "哭": "哭泣",
    "quarrel": "交谈", "交谈": "交谈", "谈话": "交谈", "激烈人声": "交谈", "争吵": "交谈",
    "impact": "撞击", "撞击": "撞击", "撞击/掉落": "撞击", "撞击掉落": "撞击",
    "拍桌": "撞击", "拍手": "撞击", "掉落": "撞击",
    "machine": "机器", "机器": "机器", "机器异响": "机器", "风扇": "机器",
    "glass": "玻璃", "玻璃": "玻璃", "玻璃破碎": "玻璃",
    "alarm": "警报", "警报": "警报", "警报声": "警报",
    "knock": "敲门", "敲门": "敲门", "敲桌子": "敲门",
    "water": "水声", "水声": "水声", "水声/漏水": "水声", "流水": "水声",
    "none": "安静", "noise": "安静", "negative": "安静", "安静": "安静",
    "静音": "安静", "背景": "安静", "底噪": "安静", "负样本": "安静",
    "正常说话": "安静", "说话": "安静", "环境音": "安静",
}


def _safe(s: str) -> str:
    s = re.sub(r'[\\/:*?"<>|]+', "_", (s or "").strip())
    return s[:40] or "未分类"


def canon_label(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    if s in CANON:
        return CANON[s]
    low = s.lower()
    if low in CANON:
        return CANON[low]
    # 自定义类别名：原样保留（只做文件名安全处理）
    return _safe(s)


def main():
    ap = argparse.ArgumentParser(description="按类别重命名上传录音")
    ap.add_argument("--dir", default=str(UPLOADS_DIR), help="上传目录（默认 data/uploads）")
    ap.add_argument("--apply", action="store_true", help="实际重命名（默认只预览）")
    args = ap.parse_args()

    updir = Path(args.dir)
    idx = updir / "index.csv"
    if not idx.exists():
        print(f"[错误] 找不到 {idx}")
        return 1

    with open(idx, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if "file" not in fields or "label" not in fields:
        print("[错误] index.csv 缺少 file / label 列")
        return 1

    existing = {p.name for p in updir.glob("*") if p.is_file() and p.name != idx.name}
    used = set(existing)
    seq = {}
    plan = []          # (row, old_name, new_name, category)
    skipped = []

    for row in rows:
        old = (row.get("file") or "").strip()
        if not old:
            continue
        cat = canon_label(row.get("label", ""))
        if not cat:
            skipped.append((old, "没有备注/标签"))
            continue
        src = updir / old
        if not src.exists():
            skipped.append((old, "文件不存在"))
            continue
        n = seq.get(cat, 0) + 1
        while True:
            cand = f"{_safe(cat)}_{n:02d}.wav"
            if cand not in used or cand == old:
                break
            n += 1
        seq[cat] = n
        used.discard(old)
        used.add(cand)
        plan.append((row, old, cand, cat))

    print(f"[目录] {updir}   共 {len(rows)} 条记录，待重命名 {len(plan)} 个")
    for row, old, new, cat in plan:
        mark = "=" if old == new else "->"
        print(f"  {old}  {mark}  {new}   [{cat}]")
    if skipped:
        print(f"\n[跳过] {len(skipped)} 个：")
        for name, why in skipped:
            print(f"  {name}  （{why}）")
    unindexed = sorted(existing - {r.get("file", "").strip() for r in rows})
    if unindexed:
        print(f"\n[未登记在 index.csv 的文件，保持不动] {len(unindexed)} 个：")
        for name in unindexed:
            print(f"  {name}")

    if not args.apply:
        print("\n[预览模式] 未修改任何文件；确认无误后加 --apply 执行。")
        return 0

    for row, old, new, cat in plan:
        if old == new:
            continue
        src, dst = updir / old, updir / new
        if dst.exists() and dst != src:
            print(f"[跳过] 目标已存在：{dst.name}")
            continue
        src.rename(dst)
        row["file"] = new

    with open(idx, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\n[完成] 已重命名 {sum(1 for _, o, n, _ in plan if o != n)} 个文件，"
          f"并更新 {idx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
