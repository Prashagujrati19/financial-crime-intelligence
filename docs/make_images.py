"""Regenerate the README images from the running frontend, in light and dark.

Needs `pip install playwright pillow` and Microsoft Edge. Usage: python docs/make_images.py
"""
import io
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT, PORT = Path(__file__).resolve().parents[1], "8596"
SHOTS = {"planner": "#planner .desk", "budget": "#c-budget", "network": "#network .pair", "roll": "#c-roll", "unseen": "#c-unseen", "drift": "#c-count"}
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
        demo(b, theme)
        b.close()


def demo(browser, theme, width=900):
    """Animated planner: the budget grows from 20 to 400 hours, then the three plans take turns at 200 hours."""
    pg = browser.new_page(viewport=dict(width=1240, height=900), color_scheme=theme)
    pg.goto(f"http://localhost:{PORT}")
    pg.wait_for_selector("html[data-ready]", state="attached")
    pg.add_style_tag(content=CSS + " :focus-visible { outline: none !important }")   # the script, not a person, moves the focus
    desk, frames, times = pg.locator(SHOTS["planner"]), [], []

    def frame(ms):
        pg.wait_for_timeout(150)   # the map redraws on the next animation frame
        im = Image.open(io.BytesIO(desk.screenshot())).convert("RGB")
        frames.append(im.resize((width, round(im.height * width / im.width)), Image.LANCZOS))
        times.append(ms)

    for h in range(20, 401, 20):
        pg.locator("#hours").fill(str(h))
        frame(1200 if h == 400 else 160)
    pg.locator("#hours").fill("200")
    for plan in ("overlap", "value", "risk", "overlap"):
        pg.check(f"[name=plan][value={plan}]")
        frame(1800)
    pg.close()
    palette = frames[len(frames) // 2].quantize(96, dither=Image.Dither.NONE)   # one palette, so frames differ only where the page did
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(ROOT / "docs" / "img" / f"demo-{theme}.gif", save_all=True, append_images=frames[1:], duration=times, loop=0, optimize=False)


if __name__ == "__main__":
    srv = subprocess.Popen([sys.executable, str(ROOT / "serve.py"), PORT, "--no-open"], stdout=subprocess.DEVNULL)
    try:
        time.sleep(1)
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(shoot, ["light", "dark"]))
    finally:
        srv.terminate()
        srv.wait()
