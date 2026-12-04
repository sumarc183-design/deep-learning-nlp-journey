"""End-to-end check of the public demo in a real browser.

Skipped unless PUBLIC_DEMO_URL is set (see .github/workflows/public-demo.yml).
Streamlit Community Cloud puts idle apps to sleep: the test wakes the app if
needed, then checks the summary, one accepted and one refused question.
"""

import os
import time

import pytest


URL = os.environ.get("PUBLIC_DEMO_URL")
pytestmark = pytest.mark.skipif(not URL, reason="PUBLIC_DEMO_URL is not set")
TITLE = "h1:has-text('Deep Learning NLP Journey')"


def _app_frame(page, timeout_s: int = 240):
    """The Streamlit app runs inside an iframe of the Cloud page."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for frame in page.frames:
            try:
                if frame.locator(TITLE).count():
                    return frame
            except Exception:  # noqa: BLE001 - frames detach while the app loads
                pass
        wake = page.locator("button:has-text('Yes, get this app back up')")
        if wake.count():
            wake.first.click()
        time.sleep(1)
    raise AssertionError(f"The app did not render within {timeout_s} s")


def _ask(frame, question: str, expected: str) -> None:
    """Submits a question and waits for an alert containing the expected text
    (the previous alert stays on screen until the app reruns)."""
    field = frame.locator("input[type=text]").first
    field.fill(question)
    field.press("Enter")
    frame.get_by_role("button", name="Query the corpus").click()
    frame.locator("[data-testid=stAlert]", has_text=expected).first.wait_for(timeout=30_000)


def test_public_demo_answers_and_refuses():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1300, "height": 900})
        page.goto(URL, timeout=120_000)
        frame = _app_frame(page)

        labels = frame.locator("[data-testid=stMetricLabel]")
        labels.first.wait_for(timeout=30_000)
        assert "Out-of-corpus refusal" in labels.all_inner_texts()

        frame.locator("label:has-text('Local RAG')").click()
        frame.get_by_role("button", name="Query the corpus").wait_for(timeout=30_000)
        _ask(
            frame,
            "Que combine le Retrieval-Augmented Generation pour produire une réponse ?",
            "Answer supported by the local corpus",
        )
        _ask(frame, "Quel est le prix du Bitcoin aujourd'hui ?", "pas assez d'information")
        browser.close()
