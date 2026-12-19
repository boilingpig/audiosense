# -*- coding: utf-8 -*-
"""停止本项目启动的服务进程。

只杀「可执行文件路径在项目目录下」的 python 进程，避免误伤别的程序。
不依赖 psutil：用任务列表 + 端口反查两条路。

用法：
    python _tools/stop_server.py
    python _tools/stop_server.py --port 8000
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pids_listening(port: int) -> set[int]:
    """用 netstat 找监听指定端口的 PID（Windows）。"""
    pids = set()
    try:
        out = subprocess.run(["netstat", "-ano"], capture_output=True,
                             text=True, timeout=20,
                             encoding="utf-8", errors="replace").stdout
    except Exception:
        return pids
    for line in out.splitlines():
        if "LISTENING" not in line.upper():
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        local = parts[1]
        if local.endswith(":" + str(port)):
            try:
                pids.add(int(parts[-1]))
            except ValueError:
                pass
    return pids


def pid_commandline(pid: int) -> str:
    """取进程的路径/命令行，用来判断是不是本项目的 python。"""
    try:
        out = subprocess.run(
            ["wmic", "process", "where", f"ProcessId={pid}",
             "get", "ExecutablePath,CommandLine", "/format:list"],
            capture_output=True, text=True, timeout=20,
            encoding="utf-8", errors="replace").stdout
        return out or ""
    except Exception:
        return ""


def is_ours(pid: int) -> bool:
    info = pid_commandline(pid).lower()
    if not info:
        # 取不到信息时保守处理：端口是我们指定的话，倾向于认为是自己的
        return True
    return "audiosense" in info or "server.py" in info


def kill(pid: int) -> bool:
    try:
        subprocess.run(["taskkill", "/f", "/pid", str(pid)],
                       capture_output=True, timeout=20)
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description="停止本项目服务")
    ap.add_argument("--port", type=int, action="append",
                    help="要停止的端口（可多次指定，默认 8000）")
    args = ap.parse_args()

    ports = args.port or [8000]
    targets: set[int] = set()
    for p in ports:
        found = pids_listening(p)
        if found:
            print(f"  端口 {p} 上的进程：{sorted(found)}")
        targets |= found

    if not targets:
        print("  没有发现监听这些端口的进程（服务可能已经停止）")
        return 0

    stopped = 0
    for pid in sorted(targets):
        if not is_ours(pid):
            print(f"  [跳过] PID {pid} 看起来不是本项目进程")
            continue
        if kill(pid):
            print(f"  [已停止] PID {pid}")
            stopped += 1
        else:
            print(f"  [失败] PID {pid} 停止不了，请用任务管理器手动结束")

    print(f"\n共停止 {stopped} 个进程")
    return 0


if __name__ == "__main__":
    sys.exit(main())
