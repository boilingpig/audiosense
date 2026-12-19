# -*- coding: utf-8 -*-
"""通用断点续传下载器（本项目所有大文件的唯一入口）。

背景：本机到 HuggingFace / Google Storage 的连接会在几十 MB 处被对端掐断
（`peer closed connection without sending TLS close_notify`）。
`curl` / `uv` 的单次下载因此经常只拿到半截文件，而它们**不会报错**——
结果是模型权重只有 0.5 MB，直到推理时才炸。

这个脚本做三件事：
  1. HTTP Range 续传，循环到「字节数 == 服务端 Content-Length」为止；
  2. 可选的完整性校验（safetensors 头部长度自检 / parquet 首尾魔数）；
  3. 已完整的文件直接跳过，可重复执行。

用法：
    python _tools/fetch.py <url> <dest>                     # 单文件
    python _tools/fetch.py --list urls.txt <dest_dir>       # 批量
    python _tools/fetch.py --check <dest>                   # 只校验

在代码里复用：
    from fetch import fetch, is_complete
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


# ---------------------------------------------------------------- 完整性校验
def remote_size(url: str, timeout: int = 30) -> int | None:
    """HEAD 拿 Content-Length（跟随跳转）。拿不到返回 None。"""
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            n = resp.headers.get("Content-Length")
            return int(n) if n else None
    except Exception:
        return None


def sniff(path: Path) -> str:
    """按扩展名/魔数判断该怎么校验。"""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return "parquet"
    if suffix == ".safetensors":
        return "safetensors"
    return "size"


def verify(path: Path, kind: str, expected: int | None) -> tuple[bool, str]:
    """返回 (是否完整, 说明)。"""
    if not path.exists():
        return False, "文件不存在"
    size = path.stat().st_size
    if expected is not None and size != expected:
        return False, f"字节数不符（{size:,} != {expected:,}）"
    if kind == "parquet":
        if size < 12:
            return False, "文件过小"
        with open(path, "rb") as fh:
            head = fh.read(4)
            fh.seek(-4, os.SEEK_END)
            tail = fh.read(4)
        if head != b"PAR1" or tail != b"PAR1":
            return False, "parquet 首尾魔数缺失（文件被截断）"
    elif kind == "safetensors":
        # 格式：前 8 字节 = 小端 uint64 的 JSON 头长度，之后是 JSON，再接张量数据
        if size < 16:
            return False, "文件过小"
        with open(path, "rb") as fh:
            raw = fh.read(8)
        header_len = int.from_bytes(raw, "little")
        if header_len <= 0 or header_len > 100 * 1024 * 1024:
            return False, f"safetensors 头长度异常（{header_len}）"
        if 8 + header_len > size:
            return False, "safetensors 头部未完整"
        with open(path, "rb") as fh:
            fh.seek(8)
            try:
                json.loads(fh.read(header_len).decode("utf-8"))
            except Exception as exc:
                return False, f"safetensors 头部 JSON 解析失败：{exc}"
    return True, f"{size:,} 字节"


def is_complete(path: Path, url: str | None = None, expected: int | None = None) -> bool:
    """供其他脚本调用：判断文件是否已完整。"""
    if url is not None and expected is None:
        expected = remote_size(url)
    ok, _ = verify(path, sniff(path), expected)
    return ok


# ---------------------------------------------------------------- 下载
def fetch(url: str, dest: Path, expected: int | None = None,
          retries: int = 60, quiet: bool = False) -> bool:
    """断点续传到文件完整为止。返回 True 表示完整。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if expected is None:
        expected = remote_size(url)
    kind = sniff(dest)

    if expected is not None:
        ok, why = verify(dest, kind, expected)
        if ok:
            if not quiet:
                print(f"  [跳过] {dest.name} 已完整（{why}）")
            return True

    for attempt in range(1, retries + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if expected is not None and have >= expected:
            ok, why = verify(dest, kind, expected)
            if ok:
                return True
            # 大小够了但校验不过：只能重来
            dest.unlink(missing_ok=True)
            have = 0
        req = urllib.request.Request(url)
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                mode = "ab" if (have and resp.status == 206) else "wb"
                if mode == "wb":
                    have = 0
                with open(dest, mode) as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            if not quiet:
                got = dest.stat().st_size if dest.exists() else 0
                TOTAL = f"/{expected:,}" if expected else ""
                print(f"  [续传 {attempt}/{retries}] {got:,}{TOTAL} 字节  "
                      f"{type(exc).__name__}")
            time.sleep(min(1.5 * attempt, 10))
            continue

        ok, why = verify(dest, kind, expected)
        if ok:
            if not quiet:
                print(f"  [完成] {dest.name}  {why}")
            return True
        if not quiet:
            print(f"  [续传 {attempt}/{retries}] {why}")
        time.sleep(min(1.5 * attempt, 10))

    ok, why = verify(dest, sniff(dest), expected)
    if not quiet:
        print(f"  [失败] {dest.name}：{why}")
    return ok


def fetch_many(items, quiet=False) -> bool:
    """items: [(url, dest_path), ...]"""
    all_ok = True
    for url, dest in items:
        if not fetch(url, Path(dest), quiet=quiet):
            all_ok = False
    return all_ok


def main():
    ap = argparse.ArgumentParser(description="断点续传下载器")
    ap.add_argument("url", nargs="?", help="下载地址")
    ap.add_argument("dest", nargs="?", help="保存路径")
    ap.add_argument("--list", help="批量清单文件：每行 `<url> <dest>`")
    ap.add_argument("--check", help="只校验某个已下载文件的完整性")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.check:
        p = Path(args.check)
        ok, why = verify(p, sniff(p), None)
        print(f"{'[完整]' if ok else '[损坏]'} {p}  {why}")
        return 0 if ok else 1

    if args.list:
        items = []
        for line in Path(args.list).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            url, dest = line.split(None, 1)
            items.append((url, dest))
        return 0 if fetch_many(items, quiet=args.quiet) else 1

    if not args.url or not args.dest:
        ap.error("需要 <url> <dest>，或用 --list / --check")
    return 0 if fetch(args.url, Path(args.dest), quiet=args.quiet) else 1


if __name__ == "__main__":
    sys.exit(main())
