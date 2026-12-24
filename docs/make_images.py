"""Regenerate the README images from the running frontend, in light and dark.

Needs `pip install playwright` and Microsoft Edge. Usage: python docs/make_images.py
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT, PORT = Path(__file__).resolve().parents[1], "8596"
SHOTS = {"planner": "#planner .desk", "budget": "#c-budget", "network": "#network .pair", "unseen": "#c-unseen", "drift": "#c-count"}
CSS = "details, .note, .top, .zoom { display: none !important } .pair { margin-top: 0 !important } " + ", ".join(SHOTS.values()) + " { padding: 16px }"


def shoot(theme):
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge")
        pg = b.new_page(viewport=dict(width=1240, height=900), color_scheme=theme, device_scale_factor=1.5)
        pg.goto(f"http://localhost:{PORT}")
        pg.wait_for_selector("html[data-ready]", state="attached")
        pg.add_style_tag(content=CSS)
        pg.wait_for_timeout(400)
        for name, sel in SHOTS.items():
            pg.locator(sel).screenshot(path=ROOT / "docs" / "img" / f"{name}-{theme}.png")
        b.close()


if __name__ == "__main__":
    srv = subprocess.Popen([sys.executable, str(ROOT / "serve.py"), PORT, "--no-open"], stdout=subprocess.DEVNULL)
    try:
        time.sleep(1)
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(shoot, ["light", "dark"]))
    finally:
        srv.terminate()
        srv.wait()
