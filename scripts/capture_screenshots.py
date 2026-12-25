"""Start the real Flask app, use it in headless Chrome and save screenshots.
    pip install playwright     (uses the installed Chrome)
    python scripts/capture_screenshots.py [extra_folder_for_mobile_checks]
"""
import datetime as dt
import html
import os
import sys
import threading

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "app")]
from app import app  # noqa: E402

OUT = os.path.join(ROOT, "reports", "screenshots")
os.makedirs(OUT, exist_ok=True)
srv = make_server("127.0.0.1", 0, app, threaded=True)
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_port}"
shot = lambda p, n, full=True: (p.screenshot(path=os.path.join(OUT, n + ".png"), full_page=full), print("saved", n))  # noqa: E731

with sync_playwright() as pw:
    b = pw.chromium.launch(channel="chrome")
    p = b.new_page(viewport={"width": 1200, "height": 820}, device_scale_factor=1.5)
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.goto(URL); shot(p, "01_home")
    for kind, n in (("high", "02_high_risk"), ("low", "03_low_risk")):
        p.goto(URL); p.click(f"[data-fill={kind}]"); p.click("text=Predict risk"); p.wait_for_selector(".verdict." + kind.capitalize()); shot(p, n)
        if kind == "high":
            p.click("text=View report"); p.wait_for_selector("text=About this result"); shot(p, "04_html_report")
    p.goto(URL); p.click("[data-fill=high]"); p.fill("#age", "500")
    p.eval_on_selector("#f", "f => f.submit()"); p.wait_for_selector(".error"); shot(p, "05_validation", False)
    p.goto(URL); p.click("[data-fill=high]"); p.click("text=Predict risk"); p.click("text=Consult a doctor (demo hospital)")
    p.check("input[value=lung]"); p.fill("#day", (dt.date.today() + dt.timedelta(days=3)).isoformat()); p.select_option("#time", "11:00")
    shot(p, "11_demo_hospital"); p.click("text=Book demo appointment"); p.wait_for_selector("text=Demo appointment confirmed"); shot(p, "12_demo_booking")
    p.goto(URL + "/batch"); shot(p, "06_batch_upload")
    p.set_input_files("#file", os.path.join(ROOT, "data", "sample_batch.csv")); p.click("text=Predict all"); p.wait_for_selector("tbody"); shot(p, "07_batch_results")
    p.click("text=Download HTML report", no_wait_after=True)
    p.goto(URL + "/results"); p.wait_for_load_state("networkidle"); shot(p, "08_model_results", False)
    p.goto(URL + "/data"); p.wait_for_load_state("networkidle"); shot(p, "09_data_charts", False)
    log = open(os.path.join(ROOT, "reports", "training_log.txt"), encoding="utf-8").read().split("  saved figure")[0]
    p.set_viewport_size({"width": 1200, "height": 400})
    p.set_content("<body style='margin:0;background:#111'><pre style='color:#eee;font:14px/1.5 Consolas,monospace;padding:18px;margin:0;white-space:pre-wrap'>"
                  + html.escape("> python -m src.train\n" + log) + "</pre>"); shot(p, "10_training_output")
    m = b.new_page(viewport={"width": 375, "height": 800})
    for path in ("/", "/batch", "/results", "/data", "/hospital"):
        m.goto(URL + path)
        w = m.evaluate("document.documentElement.scrollWidth")
        print("mobile", path, "width", w, "ok" if w <= 375 else "OVERFLOWS")
        if len(sys.argv) > 1 and path in ("/", "/results"):
            m.screenshot(path=os.path.join(sys.argv[1], f"mobile{path.replace('/', '_')}.png"))
    print("javascript errors:", errors)
    b.close()
srv.shutdown()
