# -*- coding: utf-8 -*-
"""服务端冒烟测试：切换音源 -> 采集事件 -> 校验 REST 接口。

用法：
    python _tools/smoke_server.py --port 8078
    python _tools/smoke_server.py --port 8078 --file 1Ro0FgMWTUE_120_130.wav
"""
import argparse
import json
import time
import urllib.error
import urllib.request


def get(url, timeout=30):
    return json.loads(urllib.request.urlopen(url, timeout=timeout)
                      .read().decode("utf-8"))


def get_text(url, timeout=30):
    return urllib.request.urlopen(url, timeout=timeout).read().decode("utf-8")


def post(url, obj, timeout=120):
    req = urllib.request.Request(
        url, data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        return json.loads(urllib.request.urlopen(req, timeout=timeout)
                          .read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {"ok": False, "http": exc.code,
                "error": exc.read().decode("utf-8", "replace")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8078)
    ap.add_argument("--file", default="1Ro0FgMWTUE_120_130.wav")
    ap.add_argument("--seconds", type=int, default=36)
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    fails = []

    print("[1] GET /api/status")
    st = get(base + "/api/status")
    print(f"    mode={st['mode']} kind={st['kind']}")
    if "CED" not in st["mode"] and "PANNs" not in st["mode"]:
        fails.append("识别模式不是模型模式")

    print("[2] GET /")
    page = get_text(base + "/")
    print(f"    页面 {len(page)} 字节")
    if len(page) < 2000:
        fails.append("首页过小")

    print("[3] GET /api/sources")
    src = get(base + "/api/sources")
    print(f"    {len(src['sources'])} 个素材，目录 {src.get('dirs')}")
    if not src["sources"]:
        fails.append("没有可回放素材")
    target = next((s for s in src["sources"] if s["name"] == args.file), None)
    if target is None:
        target = src["sources"][0]
    print(f"    选中 {target['name']} ({target.get('duration')}s)")

    print(f"[4] POST /api/switch -> replay")
    r = post(base + "/api/switch",
             {"mode": "replay", "file": target.get("path") or target["name"],
              "loop": True})
    print(f"    {r}")
    if not r.get("ok"):
        fails.append(f"切换音源失败：{r.get('error')}")

    print(f"[5] 采集 {args.seconds} 秒")
    t0 = time.time()
    seen = {}
    got_frame = False
    while time.time() - t0 < args.seconds:
        time.sleep(4)
        st = get(base + "/api/status")
        ev = get(base + "/api/events")
        print(f"    {time.time()-t0:5.0f}s kind={st['kind']} events={st['events']}")
        if st["kind"] != "idle":
            got_frame = True
        for e in ev["events"]:
            seen[e["id"]] = e

    for eid, e in sorted(seen.items()):
        print(f"      事件#{eid} {e['label']} @{e['start']}s "
              f"得分 {e['score']} 等级 {e['level']} clip={e['clip']}")
    if not got_frame:
        fails.append("音源始终是 idle（没有真正开始检测）")

    print("[6] GET /audio/{id}（若有事件）")
    if seen:
        eid = min(seen)
        try:
            blob = urllib.request.urlopen(f"{base}/audio/{eid}", timeout=30).read()
            print(f"    事件#{eid} 音频 {len(blob)} 字节")
            if len(blob) < 1000:
                fails.append("事件音频片段过小")
        except Exception as exc:
            fails.append(f"取事件音频失败：{exc}")

    print("[7] POST /api/switch -> stop")
    print(f"    {post(base + '/api/switch', {'mode': 'stop'})}")

    print("\n" + "=" * 56)
    if fails:
        print("[失败]")
        for f in fails:
            print("  -", f)
    else:
        print("[全部通过]")
    print(f"[事件数] {len(seen)}")
    print("=" * 56)
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
