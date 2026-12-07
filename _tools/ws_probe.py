# -*- coding: utf-8 -*-
"""WebSocket 探针：像浏览器一样连上去，统计收到多少帧/事件（用于无浏览器时验证服务）。

用法： <python> _tools/ws_probe.py [端口] [持续消息数]
"""
import asyncio
import json
import sys

import websockets


async def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    url = f"ws://127.0.0.1:{port}/ws"
    async with websockets.connect(url) as ws:
        hello = json.loads(await ws.recv())
        print(f"[hello] 模式={hello.get('mode')}  历史事件={len(hello.get('events', []))}")
        n_frame = n_event = 0
        for _ in range(limit):
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=6))
            except asyncio.TimeoutError:
                print("[超时] 6 秒没有新消息")
                break
            if msg["type"] == "frame":
                n_frame += 1
                if n_frame <= 3 or n_frame % 20 == 0:
                    sc = " ".join(f"{k[:2]}={v:.2f}" for k, v in msg.get("scores", {}).items())
                    print(f"  frame t={msg.get('t')}s  {msg.get('rms_db')}dBFS  {sc}")
            elif msg["type"] == "event":
                n_event += 1
                ev = msg["event"]
                print(f"  [事件] {ev['start']}s {ev['label']} 得分{ev['score']} "
                      f"等级{ev['level']} 片段{ev.get('clip')}")
        print(f"[统计] 收到 {n_frame} 帧、{n_event} 个事件")


asyncio.run(main())
