"""Launch the Gradio app, run a prediction in a headless browser and save screenshots for the documents."""
import glob
import os
import subprocess
import sys
import time
import urllib.request

from docs.common import R


def wait(url, timeout=180):
    t = time.time()
    while time.time() - t < timeout:
        try:
            urllib.request.urlopen(url, timeout=3)
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError("app did not start")


def main():
    port = 7861
    proc = subprocess.Popen([sys.executable, R("app/app.py"), "--port", str(port)], cwd=R(),
                            stdout=open(R("logs/app.log"), "w"), stderr=subprocess.STDOUT)
    try:
        wait(f"http://127.0.0.1:{port}")
        from playwright.sync_api import sync_playwright
        sample = sorted(glob.glob(R("app/examples/4_*.png")))[0]
        with sync_playwright() as p:
            b = p.chromium.launch()
            pg = b.new_page(viewport={"width": 1280, "height": 1000}, device_scale_factor=1.5)
            pg.goto(f"http://127.0.0.1:{port}")
            pg.wait_for_timeout(2500)
            pg.locator("input[type=file]").first.set_input_files(sample)
            pg.wait_for_timeout(1500)
            pg.get_by_role("button", name="Grade image").click()
            pg.wait_for_selector("text=Referable DR probability", timeout=120000)
            pg.wait_for_timeout(2500)
            pg.screenshot(path=R("results/figures/app_screenshot.png"), full_page=True)
            pg.get_by_role("tab", name="Compare all models").click()
            pg.wait_for_timeout(1000)
            pg.locator("input[type=file]").nth(0).set_input_files(sample) if pg.locator("input[type=file]").count() == 1 else \
                pg.locator("input[type=file]").nth(1).set_input_files(sample)
            pg.wait_for_timeout(1500)
            pg.get_by_role("button", name="Run all models").click()
            pg.wait_for_selector("text=ViT-B/16:", timeout=180000)
            pg.wait_for_timeout(2500)
            pg.screenshot(path=R("results/figures/app_screenshot_compare.png"), full_page=True)
            b.close()
        print("screenshots saved")
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
