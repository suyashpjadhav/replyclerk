"""Offline tests for structured logging and sensitive-field stripping."""

from __future__ import annotations

import json
import logging

import pytest

from replyclerk.classifier import classify
from replyclerk.config import Settings
from replyclerk.fakes import FakeLLM
from replyclerk.logging_utils import StructuredLogger, sanitize_log_fields
from replyclerk.schemas import ExtractedDetails, Label, LLMOutput, ReplyInput


def test_sanitize_log_fields_strips_forbidden_keys() -> None:
    cleaned = sanitize_log_fields(
        {
            "reply_id": "r01",
            "body": "SECRET BODY",
            "Subject": "SECRET SUBJECT",
            "TEXT": "SECRET TEXT",
            "details": {"scheduling_link": "https://cal.example/123"},
            "nested": {"body": "HIDDEN", "ok": 1},
        }
    )
    assert cleaned == {"reply_id": "r01", "nested": {"ok": 1}}


def test_classification_run_logs_no_body_subject_or_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    test_logger = logging.getLogger("replyclerk.test_logging")
    structured = StructuredLogger(test_logger)

    secret_body = "UNIQUE_SECRET_BODY_STRING_12345"
    secret_subject = "UNIQUE_SECRET_SUBJECT_67890"
    reply = ReplyInput(
        id="r99",
        sender="founder@acme.example",
        subject=secret_subject,
        body=secret_body,
    )
    fake = FakeLLM(
        LLMOutput(
            intents=[Label.INTERESTED],
            language="en",
            details=ExtractedDetails(proposed_times=["UNIQUE_SECRET_TIME"]),
            injection=False,
            reason="Interested.",
            self_confidence=0.92,
        )
    )
    settings = Settings(gemini_api_key="fake-key", samples=1)

    with caplog.at_level(logging.INFO, logger="replyclerk.test_logging"):
        classify(reply, fake, settings, logger=structured)

    assert len(caplog.records) == 1
    raw_message = caplog.records[0].getMessage()
    assert secret_body not in raw_message
    assert secret_subject not in raw_message
    assert "UNIQUE_SECRET_TIME" not in raw_message

    parsed = json.loads(raw_message)
    assert parsed["reply_id"] == "r99"
    assert parsed["primary_label"] == "interested"
    assert parsed["confidence_source"] == "self_reported"
    assert "prompt_version" in parsed
    assert "duration" in parsed
