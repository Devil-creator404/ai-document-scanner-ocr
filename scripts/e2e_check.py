"""Optional end-to-end browser check (needs:  pip install playwright && playwright install chromium).

Starts the Flask server, drives the real UI in headless Chromium (including dragging a corner handle with the
mouse), fails on JavaScript errors / horizontal overflow, and writes screenshots to screenshots/.
Run from the project root:  python scripts/e2e_check.py
"""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import synthetic as syn  # noqa: E402

SHOTS = ROOT / "screenshots"
SHOTS.mkdir(exist_ok=True)
PORT = os.environ.get("E2E_PORT", "5059")
URL = f"http://127.0.0.1:{PORT}"


def wait_for_server():
    for _ in range(80):
        try:
            urllib.request.urlopen(URL + "/api/health", timeout=1)
            return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("server did not start")


def main():
    server = subprocess.Popen([sys.executable, "app.py"], cwd=ROOT, env={**os.environ, "PORT": PORT},
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    errors = []
    try:
        wait_for_server()
        with sync_playwright() as p:
            browser = p.chromium.launch()
            ctx = browser.new_context(viewport={"width": 1500, "height": 1000}, accept_downloads=True)
            page = ctx.new_page()
            page.on("console", lambda m: errors.append(f"console: {m.text}") if m.type == "error" and "400" not in m.text and "503" not in m.text else None)
            page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            page.goto(URL)
            page.wait_for_function("document.querySelector('#ocrBadgeText').textContent !== 'checking OCR…'")
            print("OCR badge:", page.locator("#ocrBadgeText").inner_text())
            page.screenshot(path=str(SHOTS / "01_empty_state.png"))

            page.get_by_role("button", name="invoice tilted with shadow").click()
            page.wait_for_selector("#editor")
            page.wait_for_selector("#v-scan img")
            time.sleep(0.8)
            print("detection badge:", page.locator("#detBadge").inner_text())
            print("info:", page.locator("#info").inner_text().replace("\n", " | "))
            page.screenshot(path=str(SHOTS / "02_detected_and_scanned.png"))

            # ---- drag corner 1 with the real mouse ----
            box = page.locator("#editor").bounding_box()
            tx, ty = (float(v) for v in syn.DEFAULT_CORNERS[0])
            sx, sy = box["x"] + tx * box["width"] / 1200, box["y"] + ty * box["height"] / 900
            page.mouse.move(sx, sy); page.mouse.down(); page.mouse.move(sx + 40, sy + 30, steps=6); page.mouse.up()
            page.wait_for_function("document.querySelector('#detBadge').textContent.includes('adjusted')")
            time.sleep(0.8)
            print("after dragging a corner:", page.locator("#detBadge").inner_text())
            page.screenshot(path=str(SHOTS / "03_manual_corner_drag.png"))
            page.get_by_role("button", name="Auto-detect").click()
            page.wait_for_function("document.querySelector('#detBadge').textContent.includes('detected')")

            # ---- OCR ----
            page.get_by_role("button", name="Extract text").click()
            page.wait_for_function("document.querySelector('#text').value.length > 10", timeout=60000)
            text = page.locator("#text").input_value()
            print("OCR meta:", page.locator("#ocrMeta").inner_text())
            print("OCR text:", repr(text[:80]))
            assert "INVOICE" in text.upper(), "OCR did not find the title"
            page.screenshot(path=str(SHOTS / "04_ocr_text.png"), full_page=True)

            # ---- B&W mode + compare ----
            page.get_by_role("button", name="B&W", exact=True).click(); time.sleep(0.9)
            page.get_by_role("button", name="Before / after").click()
            page.wait_for_selector("#v-compare .handle"); time.sleep(0.4)
            page.screenshot(path=str(SHOTS / "05_bw_compare.png"))
            page.get_by_role("button", name="Enhanced", exact=True).click(); time.sleep(0.8)

            # ---- downloads ----
            for btn, ext in (("⬇ PNG", ".png"), ("⬇ PDF", ".pdf"), ("⬇ Searchable PDF", "_searchable.pdf")):
                with page.expect_download(timeout=60000) as dl:
                    page.get_by_role("button", name=btn, exact=True).click()
                path = dl.value.path()
                head = open(path, "rb").read(8)
                print(f"download {dl.value.suggested_filename}: {os.path.getsize(path)} bytes, starts {head[:5]!r}")
                assert dl.value.suggested_filename.endswith(ext)

            # ---- sideways photo + auto-orient ----
            page.get_by_role("button", name="invoice sideways").click(); page.wait_for_selector("#v-scan img"); time.sleep(1.0)
            page.get_by_role("button", name="Auto-orient").click()
            page.wait_for_function("document.querySelector('#rotLabel').textContent !== '0°'", timeout=60000); time.sleep(0.9)
            print("auto-orient set rotation to", page.locator("#rotLabel").inner_text())
            page.get_by_role("button", name="Extract text").click()
            page.wait_for_function("document.querySelector('#text').value.length > 10", timeout=60000)
            assert "INVOICE" in page.locator("#text").input_value().upper()
            print("sideways photo, OCR after auto-orient: OK")
            page.screenshot(path=str(SHOTS / "06_sideways_auto_orient.png"))

            # ---- low contrast sample ----
            page.get_by_role("button", name="white on white manual corners").click(); page.wait_for_selector("#v-scan img"); time.sleep(1.0)
            print("white-on-white photo ->", page.locator("#detBadge").inner_text(), "| alert:", page.locator("#alerts .alert").first.inner_text())
            page.screenshot(path=str(SHOTS / "07_detection_failed_manual.png"))
            # place the corners by hand with the mouse (true corners from the synthetic camera model)
            box = page.locator("#editor").bounding_box()
            for i, (tx, ty) in enumerate(syn.DEFAULT_CORNERS):
                cx, cy = (0, 0), (0, 0)
            targets = [(float(x), float(y)) for x, y in syn.DEFAULT_CORNERS]
            starts = [(0, 0), (1199, 0), (1199, 899), (0, 899)]
            for (sx_, sy_), (tx_, ty_) in zip(starts, targets):
                fx = lambda x, y: (box["x"] + x * box["width"] / 1200, box["y"] + y * box["height"] / 900)
                a = fx(min(max(sx_, 12), 1187), min(max(sy_, 12), 887)); b = fx(tx_, ty_)
                page.mouse.move(*a); page.mouse.down(); page.mouse.move(*b, steps=8); page.mouse.up(); time.sleep(0.15)
            time.sleep(1.0)
            page.get_by_role("button", name="Extract text").click()
            page.wait_for_function("document.querySelector('#text').value.length > 10", timeout=60000)
            print("after placing the corners by hand, OCR:", repr(page.locator("#text").input_value()[:30]))
            assert "INVOICE" in page.locator("#text").input_value().upper()
            page.screenshot(path=str(SHOTS / "08_manual_rescue.png"), full_page=True)

            overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            assert overflow <= 1, f"horizontal overflow {overflow}px"
            page.locator("#themeBtn").click(); time.sleep(0.4)
            page.screenshot(path=str(SHOTS / "09_light_theme.png"), full_page=True)

            page.locator("#drop input[type=file]").set_input_files({"name": "fake.png", "mimeType": "image/png", "buffer": b"not an image"})
            page.wait_for_selector(".toast.error")
            print("invalid file toast:", page.locator(".toast.error").first.inner_text())
            browser.close()
    finally:
        server.terminate()
    if errors:
        print("JS ERRORS:", *errors, sep="\n  ")
        sys.exit(1)
    print("E2E OK - no JavaScript errors")


if __name__ == "__main__":
    main()
