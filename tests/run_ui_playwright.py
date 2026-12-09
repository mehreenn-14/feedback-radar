"""Headless Playwright E2E test for the local Gradio Feedback Radar app.

Exercises:
  1. Landing page layout, instructions, and English-only notice
  2. "Try the sample file" button (data/demo_150.csv) + live progress bar & ETA
  3. Demo results: SIMULATED notice, live CPU timing line, plain-English summary, Fix-First table
  4. Sentiment-by-theme Plotly chart, Monthly trend Plotly chart (date column present), & CSV download
  5. Real CSV upload (alternate 'text' column, no 'date' column -> trend chart hidden cleanly)
  6. Bad-file upload (missing review column -> clear plain-English error toast)

Saves screenshots to results/screenshots/ and prints a structured verification report.
Requires Playwright (run via scratch/pw_venv or any Python environment with playwright installed)
and a running Feedback Radar server (default: http://127.0.0.1:7860).
"""

from __future__ import annotations

import argparse
import csv
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

SCREENSHOT_DIR = Path("results/screenshots")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run headless Playwright UI checks against Feedback Radar.")
    parser.add_argument("--url", default="http://127.0.0.1:7860", help="Running Gradio URL")
    args = parser.parse_args()

    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        good_upload = tmp / "real_upload_no_date.csv"
        good_upload.write_text(
            "text,branch\n"
            '"The tacos were fresh and delicious, and our server was super friendly!",Downtown\n'
            '"Waited 45 minutes for our table and the waitress forgot our drinks.",Midtown\n'
            '"Ordered delivery and the driver arrived late with lukewarm pizza.",Westside\n'
            '"Way too expensive for tiny portions, not worth the bill.",Downtown\n'
            '"Restrooms were dirty and tables had not been wiped clean.",Midtown\n'
            '"Fast lunch service, tasty burger, reasonable price!",Westside\n',
            encoding="utf-8",
        )

        bad_upload = tmp / "bad_missing_review_col.csv"
        bad_upload.write_text("customer_id,city,visits\n101,Phoenix,3\n102,Austin,1\n", encoding="utf-8")

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 960}, accept_downloads=True)
            page = context.new_page()

            # 1. Landing page
            page.goto(args.url, wait_until="networkidle", timeout=60_000)
            page.get_by_role("heading", name="Feedback Radar").wait_for(timeout=30_000)
            page.wait_for_timeout(800)
            p1 = SCREENSHOT_DIR / "01_landing.png"
            page.screenshot(path=str(p1), full_page=True)
            body_text = page.inner_text("body")
            has_lang_notice = "Language Notice" in body_text and "Roman Urdu" in body_text
            report.append(f"[1. Landing] OK — saved {p1}; language_notice={has_lang_notice}")
            print(report[-1], flush=True)

            # 2. Click "Try the sample file" & capture live progress bar + ETA
            sample_btn = page.locator("button", has_text="Try the sample file")
            sample_btn.click()

            progress_text = ""
            t_poll0 = time.perf_counter()
            while time.perf_counter() - t_poll0 < 40.0:
                txt = page.inner_text("body")
                if "Analyzing sentiment" in txt and ("left" in txt or "estimating" in txt):
                    # Wait briefly until actual ETA ("left") appears rather than only "estimating"
                    if "left" in txt and "estimating" not in txt:
                        progress_text = next(
                            (line.strip() for line in txt.splitlines() if "Analyzing sentiment" in line), ""
                        )
                        break
                    if not progress_text:
                        progress_text = next(
                            (line.strip() for line in txt.splitlines() if "Analyzing sentiment" in line), ""
                        )
                page.wait_for_timeout(1500)

            p2 = SCREENSHOT_DIR / "02_progress_eta.png"
            page.screenshot(path=str(p2), full_page=False)
            report.append(f"[2. Progress + ETA] OK — saved {p2}; captured_text='{progress_text}'")
            print(report[-1], flush=True)

            # 3. Wait for demo analysis completion
            page.locator("text=Runtime on this CPU:").wait_for(timeout=240_000)
            page.wait_for_timeout(1500)

            full_txt = page.inner_text("body")
            timing_line = next((l.strip() for l in full_txt.splitlines() if "Runtime on this CPU:" in l), "")
            has_sim_notice = "SIMULATED" in full_txt
            has_fix_table = "Food Quality" in full_txt and "% Negative" in full_txt
            has_too_few = "Too few to judge" in full_txt

            # Capture top of results (notices, timing, summary, Fix-First table)
            page.locator("text=Runtime on this CPU:").scroll_into_view_if_needed()
            page.wait_for_timeout(500)
            p3 = SCREENSHOT_DIR / "03_demo_results_top.png"
            page.screenshot(path=str(p3), full_page=False)
            report.append(
                f"[3. Demo Results + Table] OK — saved {p3}; simulated_notice={has_sim_notice}, "
                f"fix_table={has_fix_table}, too_few_flag={has_too_few}, timing='{timing_line}'"
            )
            print(report[-1], flush=True)

            # 4. Charts (sentiment by theme + monthly trend) & CSV Download
            plotly_svgs = page.locator("svg.main-svg").count()
            # Scroll to charts
            chart_loc = page.locator(".js-plotly-plot").first
            if chart_loc.count() > 0:
                chart_loc.scroll_into_view_if_needed()
                page.wait_for_timeout(700)
            p4 = SCREENSHOT_DIR / "04_demo_charts.png"
            page.screenshot(path=str(p4), full_page=False)

            # Verify CSV download
            dl_link = page.locator("a[download]").first
            dl_link.wait_for(timeout=15_000)
            dl_link.scroll_into_view_if_needed()
            page.wait_for_timeout(500)
            p4b = SCREENSHOT_DIR / "04b_demo_quotes_and_download.png"
            page.screenshot(path=str(p4b), full_page=False)

            with page.expect_download(timeout=30_000) as dl_info:
                dl_link.click()
            dl_path = tmp / "downloaded_results.csv"
            dl_info.value.save_as(str(dl_path))
            with dl_path.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            dl_header = rows[0] if rows else []
            dl_row_count = max(0, len(rows) - 1)
            report.append(
                f"[4. Charts + Download] OK — saved {p4} & {p4b}; plotly_main_svgs={plotly_svgs}, "
                f"downloaded_rows={dl_row_count}, cols={dl_header}"
            )
            print(report[-1], flush=True)

            # 5. Real CSV upload (alternate 'text' column, NO 'date' column)
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(400)
            file_input = page.locator('input[type="file"]').first
            file_input.set_input_files(str(good_upload))
            page.wait_for_timeout(800)
            page.locator("button", has_text="Analyze").click()

            # Wait for 6-review runtime line
            page.locator("text=Processed 6 reviews").wait_for(timeout=120_000)
            page.wait_for_timeout(1200)
            up_txt = page.inner_text("body")
            no_date_note = "No valid date column" in up_txt or "No valid `date` column" in up_txt or "monthly trend chart is hidden" in up_txt
            p5 = SCREENSHOT_DIR / "05_real_upload.png"
            page.screenshot(path=str(p5), full_page=True)
            report.append(
                f"[5. Real Upload] OK — saved {p5}; processed_6_reviews=True, trend_hidden_note={no_date_note}"
            )
            print(report[-1], flush=True)

            # 6. Bad-file upload (missing review column -> clear error toast)
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(400)
            # Clear existing uploaded file if clear button exists, then upload bad file
            clear_btn = page.locator("button[aria-label='Clear'], button[title='Clear'], .clear-btn").first
            if clear_btn.count() > 0 and clear_btn.is_visible():
                clear_btn.click()
                page.wait_for_timeout(400)
            file_input = page.locator('input[type="file"]').first
            file_input.set_input_files(str(bad_upload))
            page.wait_for_timeout(800)
            page.locator("button", has_text="Analyze").click()

            # Wait for Gradio error toast
            err_loc = page.locator("text=Could not find a review text column").first
            err_loc.wait_for(timeout=30_000)
            page.wait_for_timeout(600)
            err_text = err_loc.inner_text()
            p6 = SCREENSHOT_DIR / "06_bad_file_error.png"
            page.screenshot(path=str(p6), full_page=False)
            report.append(f"[6. Bad-File Upload] OK — saved {p6}; error_shown='{err_text}'")
            print(report[-1], flush=True)

            browser.close()

    print("\n=== PLAYWRIGHT E2E SUMMARY ===", flush=True)
    for line in report:
        print(line, flush=True)


if __name__ == "__main__":
    main()
