"""Offline tests for the FastAPI application and demo page."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from replyclerk.api import create_app
from replyclerk.config import Settings
from replyclerk.fakes import FakeLLM
from replyclerk.llm import CLASSIFICATION_SYSTEM_INSTRUCTION, LLMUnavailableError
from replyclerk.schemas import Action, ExtractedDetails, Label, LLMOutput, SortResponse


def _sample_llm_output() -> LLMOutput:
    return LLMOutput(
        intents=[Label.INTERESTED],
        language="en",
        details=ExtractedDetails(proposed_times=["Thursday afternoon"]),
        injection=False,
        asks_for_payment_or_credentials=False,
        reason="Proposes a call",
        self_confidence=0.95,
    )


class _UnavailableLLM:
    """Fake LLM client that always raises LLMUnavailableError."""

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str = CLASSIFICATION_SYSTEM_INSTRUCTION,
        temperature: float = 0.0,
        sample_index: int = 0,
    ) -> LLMOutput:
        del prompt, system_instruction, temperature, sample_index
        raise LLMUnavailableError("Both primary and fallback models failed.")


def test_health_returns_ok_and_v3() -> None:
    app = create_app(Settings(), FakeLLM(_sample_llm_output()))
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "prompt_version": "v3"}


def test_classify_returns_sort_response_and_accepts_from_alias() -> None:
    fake_llm = FakeLLM(_sample_llm_output())
    app = create_app(Settings(target_roles="backend,sde"), fake_llm)
    client = TestClient(app)

    response = client.post(
        "/classify",
        json={
            "context": "Pitched backend intern role.",
            "from": "founder@startup.example",
            "subject": "Re: Backend intern",
            "headers": {"X-Custom": "1"},
            "body": "Are you free Thursday afternoon for a quick call?",
            "sent_date": "2026-12-22",
        },
    )

    assert response.status_code == 200
    parsed = SortResponse.model_validate(response.json())
    assert parsed.classification.primary_label == Label.INTERESTED
    assert parsed.decision.action == Action.NOTIFY_USER_NOW
    assert "founder@startup.example" in fake_llm.prompts[0]


def test_classify_validation_errors_return_422() -> None:
    app = create_app(Settings(), FakeLLM(_sample_llm_output()))
    client = TestClient(app)

    empty_resp = client.post("/classify", json={"body": ""})
    assert empty_resp.status_code == 422

    too_long_resp = client.post("/classify", json={"body": "x" * 5001})
    assert too_long_resp.status_code == 422

    too_many_headers = {f"X-H-{i}": "val" for i in range(21)}
    headers_resp = client.post(
        "/classify",
        json={"body": "Thanks!", "headers": too_many_headers},
    )
    assert headers_resp.status_code == 422


def test_rate_limit_per_minute_and_daily_cap() -> None:
    now = 1_700_000_000.0

    def fake_clock() -> float:
        return now

    app_minute = create_app(
        Settings(classify_per_minute=10, demo_daily_limit=200),
        FakeLLM(_sample_llm_output()),
        clock=fake_clock,
    )
    client_minute = TestClient(app_minute)

    for _ in range(10):
        resp = client_minute.post("/classify", json={"body": "Hello!"})
        assert resp.status_code == 200

    blocked = client_minute.post("/classify", json={"body": "Hello!"})
    assert blocked.status_code == 429
    assert blocked.json() == {"detail": "Too many requests. Please wait a minute."}

    now += 61.0
    after_minute = client_minute.post("/classify", json={"body": "Hello!"})
    assert after_minute.status_code == 200

    app_daily = create_app(
        Settings(classify_per_minute=10, demo_daily_limit=3),
        FakeLLM(_sample_llm_output()),
        clock=fake_clock,
    )
    client_daily = TestClient(app_daily)
    for _ in range(3):
        assert client_daily.post("/classify", json={"body": "Hi"}).status_code == 200

    daily_blocked = client_daily.post("/classify", json={"body": "Hi"})
    assert daily_blocked.status_code == 429
    assert daily_blocked.json() == {
        "detail": "The demo's daily limit has been reached. Please try again tomorrow."
    }

    now += 86_400.0
    assert client_daily.post("/classify", json={"body": "Hi"}).status_code == 200


def test_llm_unavailable_returns_503() -> None:
    app = create_app(Settings(), _UnavailableLLM())
    client = TestClient(app)

    response = client.post("/classify", json={"body": "Can we chat?"})
    assert response.status_code == 503
    assert response.json() == {
        "detail": "The classifier is temporarily unavailable. Please try again later."
    }


def test_missing_api_key_in_production_mode() -> None:
    app = create_app(Settings(gemini_api_key=None))
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok", "prompt_version": "v3"}

    classify_resp = client.post("/classify", json={"body": "Let's talk next week."})
    assert classify_resp.status_code == 503
    assert classify_resp.json() == {
        "detail": "The classifier is temporarily unavailable. Please try again later."
    }


def test_examples_returns_five_curated_rows_without_labels_or_notes() -> None:
    app = create_app(Settings(), FakeLLM(_sample_llm_output()))
    client = TestClient(app)

    response = client.get("/examples")
    assert response.status_code == 200
    rows = response.json()
    assert [row["id"] for row in rows] == ["r01", "r20", "r29", "r37", "r47"]

    expected_keys = {"id", "title", "context", "from", "subject", "headers", "body", "sent_date"}
    for row in rows:
        assert set(row.keys()) == expected_keys
        assert "expected_label" not in row
        assert "acceptable_labels" not in row
        assert "expected_details" not in row
        assert "note" not in row


def test_demo_page_contains_notice_and_no_innerhtml() -> None:
    app = create_app(Settings(target_roles="backend,ml"), FakeLLM(_sample_llm_output()))
    client = TestClient(app)

    response = client.get("/")
    assert response.status_code == 200
    html_text = response.text
    normalized = " ".join(html_text.split())
    assert (
        "Don't paste real emails containing personal information. "
        "This demo uses the Gemini API's free tier, where Google may use inputs "
        "to improve its products."
        in normalized
    )
    assert "innerHTML" not in html_text
    assert "backend,ml" in html_text
    assert "v3" in html_text
    assert "Development set:" in html_text
    assert "50/50" in html_text
    assert "17/20 (85%)" in html_text
    assert 'href="https://github.com/suyashpjadhav/replyclerk/tree/main/reports"' in html_text
    assert 'href="https://github.com/suyashpjadhav/replyclerk"' in html_text
    assert 'id="result-card"' in html_text
    assert 'style="display: none;"' in html_text
    assert "Model's self-reported confidence: " in html_text
    assert "Decided by a rule" in html_text
    assert "Agreement across samples: " in html_text
    assert "Try an example" in html_text
    assert "Classify example" in html_text
    assert "Examples are unavailable" in html_text
    assert "label-interested" in html_text


def test_examples_missing_data_returns_empty_list_and_logs_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    app = create_app(
        Settings(),
        FakeLLM(_sample_llm_output()),
        examples_path=tmp_path / "missing.json",
    )
    client = TestClient(app)

    with caplog.at_level(logging.INFO):
        response = client.get("/examples")

    assert response.status_code == 200
    assert response.json() == []
    combined_logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "examples_load_failed" in combined_logs


def test_classify_logs_no_body_text(caplog: pytest.LogCaptureFixture) -> None:
    secret_body = "UNIQUE_SENSITIVE_BODY_STRING_98765"
    secret_subject = "UNIQUE_SENSITIVE_SUBJECT_12345"

    app = create_app(Settings(), FakeLLM(_sample_llm_output()))
    client = TestClient(app)

    with caplog.at_level(logging.INFO):
        response = client.post(
            "/classify",
            json={"subject": secret_subject, "body": secret_body},
        )

    assert response.status_code == 200
    combined_logs = "\n".join(record.getMessage() for record in caplog.records)
    assert secret_body not in combined_logs
    assert secret_subject not in combined_logs
