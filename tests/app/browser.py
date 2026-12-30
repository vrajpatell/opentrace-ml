"""Drive the real UI against local Docker or the direct Space host."""

import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

url = os.getenv("DASHBOARD_URL", "http://127.0.0.1:7860")
out = Path(os.getenv("SCREENSHOT_DIR", "build/screenshots"))
out.mkdir(exist_ok=True, parents=True)
expect.set_options(timeout=20000)
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.getenv("CHROME_BIN"))
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    errors = []
    page.on("pageerror", lambda e: errors.append(e.stack))
    page.goto(url, timeout=90000)

    def check(text):
        expect(page.locator("main")).to_contain_text(text)

    def click(name):
        page.get_by_role("button", name=name, exact=True).click()

    def capture(name):
        page.evaluate("document.fonts.ready")
        page.screenshot(path=out / (name + ".png"), full_page=True)
        print(name, flush=True)

    check("686 m")
    expect(page.locator(".map svg path").first).to_be_attached()
    expect(page.locator(".js-plotly-plot").first).to_be_visible()
    click("Labels")
    expect(page.locator(".roadLabel")).to_have_count(0)
    click("Labels")
    click("Fit route")
    capture("overview")
    click("Pin intelligence")
    check("Consistent")
    page.locator(".map").click(position={"x": 80, "y": 60})
    check("Please confirm")
    click("Reset demo")
    check("Consistent")
    click("Conflict")
    check("Ambiguous")
    click("Reset demo")
    check("Consistent")
    click("Route planner")
    check("366 m")
    page.get_by_text("Show alternate", exact=False).click()
    check("Hide alternate")
    capture("routes")
    page.locator(".modes button").nth(2).click()
    expect(page.locator(".line").filter(has_text="Shortest permitted ride")).to_contain_text(
        "1718 m"
    )
    click("Navigation")
    page.get_by_label("Delivery scenario").select_option("tower_c")
    check("Stop at the gate")
    page.get_by_label("Delivery scenario").select_option("lift_outage")
    check("Via stairs")
    click("GPS laboratory")
    check("Uploads are disabled")
    click("Kalman")
    click("Play")
    expect(page.get_by_label("Trip position")).not_to_have_value("0")
    click("Pause")
    click("HMM")
    check("Estimated road position")
    page.get_by_label("Signal simulation").select_option("gps_gap")
    check("Missing from")
    capture("tracking")
    click("Payout auditor")
    check("Indeterminate")
    page.get_by_label("Signal simulation").select_option("clean")
    check("₹40.89")
    page.get_by_label("Incentive ₹").fill("5")
    click("Recalculate payout")
    check("₹45.89")
    click("ML benchmarks")
    check("554 held-out")
    expect(page.locator(".js-plotly-plot")).to_have_count(2)
    capture("benchmarks")
    page.set_viewport_size({"width": 390, "height": 844})
    click("Menu")
    click("Overview")
    check("686 m")
    expect(page.locator(".js-plotly-plot").first).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    capture("mobile")
    page.route("**/api/case", lambda r: r.abort())
    page.get_by_label("Delivery scenario").select_option("u_turn_blocked")
    check("Retry")
    page.unroute("**/api/case")
    click("Retry")
    check("No route contact support")
    assert not errors, errors
    browser.close()
