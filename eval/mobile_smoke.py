"""Browser smoke using actual uploaded WAV and downloaded JSON/CSV."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

DEMO = Path(__file__).resolve().parents[1] / "assets/synthetic-separated-demo.wav"


def sidebar_ready(page):
    open_button = page.get_by_test_id("stExpandSidebarButton")
    if open_button.is_visible():
        open_button.click()
    expect(page.get_by_text("Audio source", exact=True)).to_be_visible()


def close_sidebar_on_mobile(page, width):
    if width < 640:
        collapse = page.get_by_test_id("stSidebarCollapseButton")
        if collapse.is_visible():
            collapse.click()


def settled(page):
    expect(page.get_by_test_id("stStatusWidgetRunningIcon")).to_have_count(
        0, timeout=30000
    )
    page.wait_for_timeout(500)


def test_viewport(page, url, width):
    page.goto(url, wait_until="domcontentloaded")
    submit = page.get_by_role("button", name="Analyze audio")
    expect(submit).to_be_enabled(timeout=30000)
    submit.click()
    page.get_by_role("heading", name="Activity overview").wait_for(timeout=30000)
    expect(page.get_by_text("Overlap", exact=True).first).to_be_visible()
    settled(page)
    sidebar_ready(page)
    page.get_by_text("Analyze a WAV file", exact=True).click()
    close_sidebar_on_mobile(page, width)
    expect(
        page.get_by_role(
            "checkbox", name="I am authorized to use this non-sensitive recording."
        )
    ).to_be_visible(timeout=30000)
    page.get_by_text(
        "I am authorized to use this non-sensitive recording.", exact=True
    ).click()
    expect(page.locator("input[type=file]")).to_have_count(1, timeout=30000)
    settled(page)
    page.locator("input[type=file]").set_input_files(
        {"name": "sample.wav", "mimeType": "audio/wav", "buffer": DEMO.read_bytes()}
    )
    page.get_by_text("sample.wav", exact=True).wait_for(timeout=30000)
    expect(page.get_by_test_id("stFileChipIconSpinner")).to_have_count(0, timeout=30000)
    settled(page)
    # Default mixed stereo becomes mono; no false diarization claim.
    expect(submit).to_be_enabled(timeout=30000)
    submit.click()
    page.get_by_role("heading", name="Activity overview").wait_for(timeout=30000)
    expect(page.get_by_text("Speech", exact=True).first).to_be_visible()
    page.get_by_text(
        "One independently captured speech source per stereo channel", exact=True
    ).click()
    settled(page)
    expect(page.get_by_role("heading", name="Activity overview")).to_have_count(
        0, timeout=30000
    )
    submit.click()
    page.get_by_role("heading", name="Activity overview").wait_for(timeout=30000)
    page.get_by_role("tab", name="Export segments").click()
    with page.expect_download(timeout=30000) as event:
        page.get_by_role("button", name="Download analysis JSON").click()
    report = json.loads(Path(event.value.path()).read_text())
    assert report["channels"] == 2 and "waveform" not in report
    labels = {x["label"] for x in report["segments"]}
    assert {"Silence", "Channel A", "Channel B", "Overlap"} <= labels
    with page.expect_download(timeout=30000) as event:
        page.get_by_role("button", name="Download segments CSV").click()
    assert Path(event.value.path()).read_text().startswith("start_s,end_s,label")
    widths = page.evaluate("""() => {
        let m=document.querySelector('[data-testid="stMain"]');
        return {viewport:window.innerWidth, document:document.documentElement.scrollWidth,
                main:m.clientWidth, scroll:m.scrollWidth};
    }""")
    assert (
        widths["document"] <= widths["viewport"] + 1
        and widths["scroll"] <= widths["main"] + 1
    ), widths
    sidebar_ready(page)
    page.get_by_role("button", name="Clear workspace").click()
    page.get_by_text("Try an example", exact=True).wait_for(timeout=30000)
    expect(page.get_by_role("heading", name="Activity overview")).to_have_count(
        0, timeout=30000
    )
    page.get_by_text("Analyze a WAV file", exact=True).click()
    close_sidebar_on_mobile(page, width)
    expect(
        page.get_by_role(
            "checkbox", name="I am authorized to use this non-sensitive recording."
        )
    ).not_to_be_checked(timeout=30000)
    expect(page.locator("input[type=file]")).to_have_count(0, timeout=30000)
    return widths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--chromium")
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=args.chromium, args=["--no-sandbox"]
        )
        for w, h in [(390, 844), (1280, 900)]:
            page = browser.new_page(
                viewport={"width": w, "height": h}, accept_downloads=True
            )
            try:
                print(w, h, test_viewport(page, args.url, w), flush=True)
            except Exception:
                print(
                    "Synthetic workflow DOM:",
                    page.get_by_test_id("stMain").inner_text(),
                    flush=True,
                )
                raise
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
