"""Record a silent screen video of the Gradio demo with Playwright (headless Chromium).
Usage: python app.py &  (wait until it serves on :7860)  then  python scripts/record_demo.py"""
import sys
import time

from playwright.sync_api import sync_playwright

CLAIMS = sys.argv[1:] or ["أعتقد أن هذا الفيلم من أجمل ما شاهدت هذا العام"]

with sync_playwright() as p:
    browser = p.chromium.launch()
    ctx = browser.new_context(viewport={"width": 1366, "height": 900}, record_video_dir="demo_video/raw",
                              record_video_size={"width": 1366, "height": 900})
    page = ctx.new_page()
    page.goto("http://127.0.0.1:7860")
    page.wait_for_selector("textarea")
    time.sleep(2)
    for claim in CLAIMS:
        box = page.locator("textarea").first
        box.fill("")
        box.type(claim, delay=25)
        time.sleep(0.8)
        prev = page.evaluate("() => document.body.innerText")
        page.get_by_role("button", name="Check claim").click()
        time.sleep(1.0)
        page.wait_for_function("prev => { const t = document.body.innerText; return t !== prev && t.includes('search rounds') && !/processing/i.test(t); }",
                               arg=prev, timeout=120000)
        time.sleep(3.5)
        page.mouse.wheel(0, 650); time.sleep(4)
        page.mouse.wheel(0, 900); time.sleep(5)
        page.mouse.wheel(0, -1550); time.sleep(1.5)
    ctx.close()
    browser.close()
