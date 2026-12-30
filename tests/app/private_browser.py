"""Local authenticated smoke test. Only generated fixtures, no persisted trip files."""

import json
import os
import secrets
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import expect, sync_playwright

URL = "http://127.0.0.1:7861"
times = ["2026-03-01T01:00:00Z", "2026-03-01T01:00:02Z"]
samples = {
    "csv": f"longitude,latitude,timestamp\n73.2,22.3,{times[0]}\n73.2001,22.3,{times[1]}",
    "gpx": f'<gpx><trk><trkseg><trkpt lat="22.3" lon="73.2"><time>{times[0]}</time></trkpt>'
    f'<trkpt lat="22.3" lon="73.2001"><time>{times[1]}</time></trkpt></trkseg></trk></gpx>',
    "geojson": json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[73.2, 22.3], [73.2001, 22.3]],
                    },
                    "properties": {"times": times},
                }
            ],
        }
    ),
}


def verify():
    secret = secrets.token_urlsafe(40)
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "apps.lastmile.server:app",
            "--host",
            "127.0.0.1",
            "--port",
            "7861",
            "--no-access-log",
        ],
        env={**os.environ, "LASTMILE_PRIVATE": "1", "LASTMILE_ACCESS_TOKEN": secret},
    )
    try:
        for _ in range(100):
            assert server.poll() is None
            try:
                with urllib.request.urlopen(URL + "/healthz", timeout=1) as response:
                    assert response.status == 200
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("Test server unavailable")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=os.getenv("CHROME_BIN"))
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("response", lambda r: errors.append(r.status) if r.status >= 400 else None)
            page.goto(URL)
            main = page.locator("main")
            nav = page.locator("nav")
            expect(main).to_contain_text("686 m", timeout=20000)
            nav.get_by_text("GPS laboratory").click()
            for ext, raw in samples.items():
                expect(main).to_contain_text("Process in memory", timeout=20000)
                expect(main).to_have_attribute("aria-busy", "false", timeout=20000)
                page.locator("input[type=password]").fill(secret)
                page.locator("input[type=file]").set_input_files(
                    {
                        "name": "fixture." + ext,
                        "mimeType": "application/octet-stream",
                        "buffer": raw.encode(),
                    }
                )
                page.locator("input[type=checkbox]").check()
                page.get_by_text("Process in memory").click()
                expect(main).to_contain_text("Private · no basemap", timeout=15000)
                with page.expect_response("**/api/case", timeout=15000) as returning:
                    nav.get_by_text("Payout auditor").click()
                    expect(main).to_contain_text("Private trips use cleaned GPS")
                    expect(page.get_by_text("Private session")).to_be_visible()
                    page.get_by_text("Clear private trip").first.click()
                    expect(main).not_to_contain_text("Private trips use cleaned GPS")
                assert returning.value.ok
                nav.get_by_text("GPS laboratory").click()
                print(ext, "processed and cleared", flush=True)
            assert not errors, errors
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    verify()
