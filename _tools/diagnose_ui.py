# -*- coding: utf-8 -*-
"""UI 状态诊断：确认前端显示与后端数据一致。

用法：
    python _tools/diagnose_ui.py            # 默认 http://127.0.0.1:8000
    python _tools/diagnose_ui.py --port 8010
"""
import argparse
import json
import os
import sys
import tempfile
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--shot", default="")
    args = ap.parse_args()

    # playwright 需要可写的临时目录
    tmp = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), ".ptemp")
    os.makedirs(tmp, exist_ok=True)
    os.environ["TEMP"] = tmp
    os.environ["TMP"] = tmp
    tempfile.tempdir = tmp

    from playwright.sync_api import sync_playwright

    url = f"http://127.0.0.1:{args.port}/"
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1320, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url, wait_until="load")
        page.wait_for_timeout(2500)
        page.click("#btnReplay")

        for i in range(args.seconds // 3):
            page.wait_for_timeout(3000)
            r = page.evaluate("""() => {
                const h = state.history;
                if (!h.length) return null;
                const s = h[h.length - 1].scores;
                const vals = {};
                for (const k of Object.keys(s)) vals[k] = +Number(s[k]).toFixed(3);
                return {
                    note: document.getElementById('meterNote').textContent,
                    vals: vals,
                    max: +Math.max(0, ...Object.values(vals)).toFixed(3),
                    items: document.querySelectorAll('.item').length,
                    backend: document.getElementById('backend').textContent.trim(),
                };
            }""")
            print(f"  {i}: {json.dumps(r, ensure_ascii=False)}")

        if args.shot:
            page.screenshot(path=args.shot, full_page=True)
            print(f"[截图] {args.shot}")

        print(f"[JS 错误] {errors or '无'}")
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
