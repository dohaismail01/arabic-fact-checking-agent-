"""Record a silent screen video of the Gradio demo with Playwright (headless Chromium).
Each example gets an on-screen caption, so the video can be followed without a voice-over.
Usage: python app.py &  (wait until it serves on :7860)  then  python scripts/record_demo.py"""
import time

from playwright.sync_api import sync_playwright

# (caption shown on screen, claim typed into the app)
STEPS = [
    ("1 / 6 · An opinion is not a factual claim: the check-worthiness gate stops it and says why.",
     "أعتقد أن هذا الفيلم من أجمل ما شاهدت هذا العام"),
    ("2 / 6 · A question is not a claim either, so the agent does not search.",
     "هل صحيح أن الحكومة ستلغي الدعم؟"),
    ("3 / 6 · A real claim: the agent retrieves news evidence, verifies it and cites its sources.",
     "{supported}"),
    ("4 / 6 · A claim that the evidence contradicts.",
     "{refuted}"),
    ("5 / 6 · A noisy social-media post: the extractor strips the noise (see the trace), so it is checked like a clean claim.",
     "{noisy}"),
    ("6 / 6 · An invented claim: 3 search rounds find no passage that mentions its key terms, so the agent answers NOT ENOUGH INFO instead of guessing.",
     "ناسا تعلن اكتشاف مدينة كاملة تحت سطح القمر"),
]

CAPTION_JS = """text => {
  let el = document.getElementById('demo-caption');
  if (!el) {
    el = document.createElement('div'); el.id = 'demo-caption';
    el.style.cssText = 'position:fixed;left:0;right:0;bottom:0;z-index:99999;padding:14px 24px;' +
      'background:rgba(17,24,39,.92);color:#fff;font:600 20px/1.4 system-ui,sans-serif;text-align:center;';
    document.body.appendChild(el);
  }
  el.textContent = text;
}"""


def record(claims, out_dir="demo_video/raw"):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1366, "height": 900}, record_video_dir=out_dir,
                                  record_video_size={"width": 1366, "height": 900})
        page = ctx.new_page()
        page.goto("http://127.0.0.1:7860")
        page.wait_for_selector("textarea")
        page.evaluate(CAPTION_JS, "Arabic Fact-Checking Agent · claim → evidence → verdict → explanation")
        time.sleep(4)
        for caption, claim in STEPS:
            claim = claim.format(**claims)
            page.evaluate(CAPTION_JS, caption)
            page.mouse.wheel(0, -3000); time.sleep(1.5)
            box = page.locator("textarea").first
            box.fill("")
            box.type(claim, delay=25)
            time.sleep(0.8)
            expl = page.locator("textarea").nth(1)
            prev = expl.input_value()
            page.get_by_role("button", name="Check claim").click()
            t0 = time.time()
            while expl.input_value() == prev and time.time() - t0 < 120:  # wait until the new explanation is shown
                time.sleep(0.2)
            time.sleep(4.5)
            page.mouse.wheel(0, 650); time.sleep(5)
            page.mouse.wheel(0, 900); time.sleep(6)
        page.mouse.wheel(0, -3000)
        page.evaluate(CAPTION_JS, "Every verdict is backed by retrieved, cited evidence, and the full agent trace is shown.")
        time.sleep(4)
        ctx.close()
        browser.close()


if __name__ == "__main__":
    import json
    import sys
    record(json.loads(sys.argv[1]) if len(sys.argv) > 1 else
           dict(supported="نادي الوحدة يعلن التعاقد مع عدد من اللاعبين",
                refuted="حذف اسم د.عصام حجي في كتاب اولى ثانوي",
                noisy="يا جماعة بيقولوا ان جماهير ليفربول تقوم بغنى طلع البدر علينا بعد هدفي صلاح 😱😱 انشر"))
