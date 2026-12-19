"""Manual smoke test that classifies r01 and r30 using the real GeminiClient."""

from __future__ import annotations

import time
from pathlib import Path

from replyclerk.classifier import classify
from replyclerk.config import load_settings
from replyclerk.dataset import load_dataset
from replyclerk.llm import GeminiClient
from replyclerk.schemas import EvalCase, ReplyInput


def _to_reply_input(case: EvalCase) -> ReplyInput:
    return ReplyInput(
        id=case.id,
        sent_date=case.sent_date,
        context=case.context,
        sender=case.sender,
        subject=case.subject,
        headers=case.headers,
        body=case.body,
    )


def main() -> None:
    """Run real Gemini classification on r01 and r30 and print key fields."""
    repo_root = Path(__file__).resolve().parent.parent
    settings = load_settings(repo_root / ".env")
    client = GeminiClient(settings)
    cases = {case.id: case for case in load_dataset(repo_root / "test_replies.jsonl")}

    for row_id in ("r01", "r30"):
        reply = _to_reply_input(cases[row_id])
        start = time.monotonic()
        result = classify(reply, client, settings)
        duration_s = time.monotonic() - start
        print(
            f"{row_id}: label={result.primary_label.value} "
            f"confidence={result.confidence:.2f} "
            f"injection={result.injection} "
            f"duration={duration_s:.3f}s"
        )


if __name__ == "__main__":
    main()
