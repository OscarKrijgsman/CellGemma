"""Drive the running web UI in a real browser and fail on any console error.

A syntax-clean app.js can still be broken: a field the server stopped sending
shows up as "undefined" in the page and nowhere else. Needs the server running
(see AGENTS.md) and playwright in the venv.

    .venv/bin/python tools/uicheck.py [url]
"""
import sys

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8001/"


def main() -> int:
    problems = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 1000})
        # Chrome logs every non-2xx fetch as a console error, including the 4xx the
        # UI asks for on purpose and displays properly (a bad folder path, an
        # unreadable file). Those say nothing about the page being broken, and a
        # fetch that genuinely goes unhandled still surfaces as a pageerror or as
        # the explicit console.error in init()'s catch.
        page.on("console", lambda m: problems.append(f"console.{m.type}: {m.text}")
                if m.type == "error" and "Failed to load resource" not in m.text else None)
        page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
        page.goto(URL, wait_until="networkidle")
        page.wait_for_timeout(800)

        # Bail before interacting. A script that died during init leaves every
        # control empty, and the next click would time out for 30 s and report
        # that timeout instead of the error that caused it.
        if problems:
            print("page failed during startup:")
            for p in problems:
                print("  !", p)
            browser.close()
            return 1

        text = lambda sel: page.eval_on_selector(sel, "e => (e.textContent || '').trim()")
        n_decoders = page.eval_on_selector_all("#decoder option", "o => o.length")
        print(f"decoders listed: {n_decoders}")
        if n_decoders != 13:
            problems.append(f"expected 13 decoders, got {n_decoders}")

        # Assert the note has content, not merely that nothing threw. An init that
        # dies partway leaves controls empty and silent.
        note = text("#ctx-note")
        print(f"decoder note: {note[:90]}")
        if not note:
            problems.append("decoder note is empty, so init did not finish")
        elif "undefined" in note:
            problems.append(f"decoder note contains 'undefined': {note}")

        # Own-data panel: the file list is allowed to be empty (CELLGEMMA_DATA_DIR
        # may be unset), but the panel itself must appear.
        page.check("input[name=source][value=h5ad]")
        if page.eval_on_selector("#src-h5ad", "e => e.hidden"):
            problems.append("own-data panel stayed hidden after selecting it")
        files = max(0, page.eval_on_selector_all("#h5ad-file option", "o => o.length") - 1)
        print(f"h5ad files offered: {files}")

        if files:
            page.select_option("#h5ad-file", index=1)
            page.wait_for_selector("#insp:not([hidden])", timeout=120_000)
            summary = text("#insp")
            print(f"summary: {summary[:120]}")
            if "undefined" in summary or "NaN" in summary:
                problems.append(f"file summary has a hole: {summary}")
            if page.eval_on_selector("#h5ad-opts", "e => e.hidden"):
                problems.append("filters stayed hidden after a successful inspect")
        else:
            print("no files to inspect (set CELLGEMMA_DATA_DIR for the full check)")

        browser.close()

    print(f"\nproblems: {len(problems)}")
    for p in problems:
        print("  !", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
