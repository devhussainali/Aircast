"""Capture dashboard screenshots with headless Chrome (DevTools protocol, no extra packages).

Plain `chrome --screenshot` fires before Streamlit's websocket delivers content, so this
script waits for real content, clicks each tab and captures it.

Usage (dashboard must be running, e.g. `make dashboard`):
    PYTHONPATH=src uv run python scripts/capture_screenshots.py --url http://127.0.0.1:8501
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import httpx
import websockets

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
TABS = ["Overview", "Forecast", "Models & experiments", "Monitoring", "Retraining"]


class CDP:
    def __init__(self, ws: websockets.ClientConnection) -> None:
        self.ws, self.n = ws, 0

    async def call(self, method: str, **params: object) -> dict:
        self.n += 1
        msg_id = self.n
        await self.ws.send(json.dumps({"id": msg_id, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == msg_id:
                return msg.get("result", {})

    async def js(self, expression: str) -> object:
        res = await self.call("Runtime.evaluate", expression=expression, returnByValue=True)
        return res.get("result", {}).get("value")


async def wait_for(cdp: CDP, expression: str, timeout: float = 60) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if await cdp.js(expression):
            return
        await asyncio.sleep(0.5)
    raise TimeoutError(expression)


async def capture(url: str, out_dir: Path, forecast: bool) -> list[Path]:
    profile = tempfile.mkdtemp(prefix="aircast-chrome-")
    proc = subprocess.Popen(
        [CHROME, "--headless=new", "--remote-debugging-port=9333", f"--user-data-dir={profile}",
         "--window-size=1440,1600", "--hide-scrollbars", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    saved: list[Path] = []
    try:
        for _ in range(60):
            try:
                targets = httpx.get("http://127.0.0.1:9333/json").json()
                break
            except httpx.HTTPError:
                await asyncio.sleep(0.5)
        page = next(t for t in targets if t["type"] == "page")
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=2**27) as ws:
            cdp = CDP(ws)
            await cdp.call("Page.enable")
            await cdp.call("Emulation.setDeviceMetricsOverride", width=1440, height=1600,
                           deviceScaleFactor=1, mobile=False)  # fmt: skip
            await cdp.call("Page.navigate", url=url)
            await wait_for(
                cdp, "document.querySelectorAll('[data-testid=\"stMetric\"]').length > 3"
            )
            for i, tab in enumerate(TABS):
                clicked = await cdp.js(
                    "(() => { const b = [...document.querySelectorAll('[role=tab]')]"
                    f".find(x => x.innerText.trim() === {json.dumps(tab)}); "
                    "if (b) { b.click(); return true } return false })()"
                )
                if not clicked:
                    found = await cdp.js(
                        "[...document.querySelectorAll('[role=tab]')].map(x => x.innerText)"
                    )
                    print(f"tab {tab!r} not found; tabs on page: {found}")
                    continue
                await asyncio.sleep(4)
                if tab == "Forecast" and forecast:
                    await cdp.js(
                        "[...document.querySelectorAll('button')].find(b => "
                        "b.innerText.includes('Forecast PM2.5'))?.click()"
                    )
                    await wait_for(cdp, "document.body.innerText.includes('prediction id')", 60)
                    await asyncio.sleep(3)
                if tab == "Monitoring":
                    await wait_for(
                        cdp, "document.querySelectorAll('canvas, svg.marks').length >= 3"
                    )
                    await asyncio.sleep(3)
                shot = await cdp.call("Page.captureScreenshot", format="png",
                                      captureBeyondViewport=False)  # fmt: skip
                path = out_dir / f"dashboard_{i + 1}_{tab.split()[0].lower()}.png"
                path.write_bytes(base64.b64decode(shot["data"]))
                saved.append(path)
    finally:
        proc.terminate()
        shutil.rmtree(profile, ignore_errors=True)
    return saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8501")
    ap.add_argument("--out", type=Path, default=Path("docs/screenshots"))
    ap.add_argument("--no-forecast", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for p in asyncio.run(capture(args.url, args.out, not args.no_forecast)):
        print("saved", p)


if __name__ == "__main__":
    main()
