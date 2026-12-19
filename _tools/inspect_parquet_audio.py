# -*- coding: utf-8 -*-
"""探查 parquet 格式音频数据集的结构（通用工具）。

用法：
    python _tools/inspect_parquet_audio.py data/_esc50/train-00000-of-00002-2f1ab7b824ec751f.parquet
    python _tools/inspect_parquet_audio.py <file> --labels
"""
import argparse
import sys
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--labels", action="store_true", help="打印类别分布")
    ap.add_argument("--rows", type=int, default=1, help="打印前 N 行")
    args = ap.parse_args()

    import pyarrow.parquet as pq

    t = pq.read_table(args.path)
    print(f"[文件] {Path(args.path).name}")
    print(f"[行数] {t.num_rows}")
    print(f"[列]   {t.column_names}")
    print(f"[schema]\n{t.schema}")

    rows = t.to_pylist()
    for i, r in enumerate(rows[: args.rows]):
        print(f"\n--- 第 {i} 行 ---")
        for k, v in r.items():
            if isinstance(v, dict):
                desc = "dict keys=" + str(list(v)[:5])
                if "bytes" in v and v["bytes"]:
                    desc += f" bytes={len(v['bytes'])}"
                print(f"  {k}: {desc}")
            elif isinstance(v, (list, tuple)):
                print(f"  {k}: list len={len(v)} first={str(v[:2])[:80]}")
            elif isinstance(v, bytes):
                print(f"  {k}: bytes len={len(v)}")
            else:
                print(f"  {k}: {str(v)[:100]}")

    if args.labels:
        # 自动找看起来像"类别"的列
        cand = [c for c in t.column_names
                if c.lower() in ("category", "label", "target", "class",
                                 "category_name", "class_name", "scene")]
        for c in cand:
            cnt = Counter(t.column(c).to_pylist())
            print(f"\n[类别分布] {c} 共 {len(cnt)} 类")
            for name, n in cnt.most_common():
                print(f"  {name:28} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
