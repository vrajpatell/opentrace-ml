"""Drive the real UI with LASTMILE_BACKEND=fieldkit. Open map data, invented deliveries."""

import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

url = os.getenv("DASHBOARD_URL", "http://127.0.0.1:7862")
out = Path(os.getenv("SCREENSHOT_DIR", "build/screenshots"))
out.mkdir(exist_ok=True, parents=True)
expect.set_options(timeout=20000)
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.getenv("CHROME_BIN"))
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    errors, outside = [], []
    page.on("pageerror", lambda e: errors.append(e.stack))
    page.on(
        "request",
        lambda r: None if r.url.startswith((url, "data:", "blob:")) else outside.append(r.url),
    )
    page.goto(url, timeout=90000)
    main = page.locator("main")

    def check(text):
        expect(main).to_contain_text(text)

    def click(name):
        page.get_by_role("button", name=name, exact=True).click()

    def scenario(name):
        page.get_by_label("Delivery scenario").select_option(name)

    def capture(name):
        expect(main).to_have_attribute("aria-busy", "false")
        page.evaluate("document.fonts.ready")
        page.screenshot(path=out / f"real_map_{name}.png", full_page=True)
        print(name, flush=True)

    check("1042 m")
    check("South gate")
    check("Check turn signs")
    expect(page.locator(".map canvas").first).to_be_attached()
    expect(page.locator(".legend")).to_contain_text("© OpenStreetMap contributors")
    for invented in ("Neelkamal", "Fictional", "Tawa"):
        expect(page.locator("body")).not_to_contain_text(invented)
    capture("overview")
    scenario("gate_closed")
    check("North gate")
    check("1284 m")
    expect(page.locator(".map")).to_contain_text("South gate · Closed")
    scenario("all_gates_closed")
    check("No permitted route to destination is known")
    check("No confirmed ride")
    click("GPS laboratory")
    check("No confirmed delivery to simulate")
    click("Reset demo")
    click("Pin intelligence")
    check("Consistent")
    scenario("wrong_pin")
    check("Likely mismatch")
    check("Please confirm")
    capture("pin")
    click("Reset demo")
    check("Consistent")
    click("Conflict")
    check("Address names other place")
    click("ગુજરાતી")
    check("Address read as Gotri, 390021")
    click("Reset demo")
    page.locator(".map").click(position={"x": 60, "y": 60})
    check("Please confirm")
    click("Reset demo")
    click("Route planner")
    check("Road evidence")
    check("Krunal Char Rasta Road")
    page.get_by_text("Show alternate", exact=False).click()
    check("Hide alternate")
    capture("routes")
    page.get_by_label("Destination").select_option("north-gate")
    check("1278 m")
    click("Reset demo")
    click("Navigation")
    check("After the gate")
    check("No floor, lift or flat is mapped")
    click("GPS laboratory")
    expect(page.get_by_role("button", name="Cleaned", exact=True)).to_be_disabled()
    click("Kalman")
    check("Estimated radius")
    click("HMM")
    check("Estimated road position")
    page.get_by_label("Signal simulation").select_option("gps_gap")
    check("Missing from")
    capture("tracking")
    click("Payout auditor")
    check("Indeterminate")
    page.get_by_label("Signal simulation").select_option("clean")
    check("₹44.43")
    page.get_by_label("Incentive ₹").fill("5")
    click("Recalculate payout")
    check("₹49.43")
    click("ML benchmarks")
    check("Right gate first")
    expect(page.locator(".js-plotly-plot")).to_have_count(2)
    capture("benchmarks")
    page.set_viewport_size({"width": 390, "height": 844})
    click("Menu")
    click("Overview")
    check("1042 m")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    capture("mobile")
    assert not errors, errors
    assert not outside, outside
    browser.close()
