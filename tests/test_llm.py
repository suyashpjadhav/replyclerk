"""Offline tests for prompt builders, caching, pacing, and GeminiClient."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors

from replyclerk.config import Settings
from replyclerk.llm import (
    PROMPT_VERSION,
    REPLY_END_DELIMITER,
    REPLY_START_DELIMITER,
    GeminiClient,
    LLMUnavailableError,
    build_classification_prompt,
    build_details_prompt,
    compute_cache_key,
)
from replyclerk.schemas import ExtractedDetails, Label, LLMOutput, ReplyInput


def _make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "gemini_api_key": "test-key",
        "llm_model": "gemini-primary",
        "llm_fallback_model": "gemini-fallback",
        "llm_rpm": 5,
        "review_threshold": 0.7,
        "samples": 1,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _valid_output_json(label: str = "interested") -> str:
    return LLMOutput(
        intents=[Label(label)],
        language="en",
        details=ExtractedDetails(),
        injection=False,
        reason="Clear reply.",
        self_confidence=0.9,
    ).model_dump_json()


class _FakeSDKModels:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def generate_content(
        self, *, model: str, contents: str, config: Any
    ) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents, "config": config})
        result = self._handler(model, contents, config, len(self.calls))
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(text=result)


class _FakeSDKClient:
    def __init__(self, handler: Any) -> None:
        self.models = _FakeSDKModels(handler)


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_classification_prompt_delimiters_and_allowed_fields() -> None:
    reply = ReplyInput(
        id="r01",
        sent_date="2026-12-22",
        context="Candidate asked about a backend role.",
        sender="founder@acme.example",
        subject="Re: Backend role",
        headers={"Auto-Submitted": "no", "X-Custom": "ignored"},
        body="Happy to chat Thursday!",
    )
    prompt = build_classification_prompt(reply)
    start_idx = prompt.index(REPLY_START_DELIMITER)
    end_idx = prompt.index(REPLY_END_DELIMITER)
    assert start_idx < end_idx
    inside = prompt[start_idx:end_idx]
    outside = prompt[:start_idx]
    assert "Reference date: the original email was sent on 2026-12-22." in outside
    assert "Reference date:" not in inside
    assert "Happy to chat Thursday!" in inside
    assert "sender_role" not in prompt
    assert "expected_label" not in prompt
    assert "acceptable_labels" not in prompt
    assert PROMPT_VERSION == "v3"


def test_prompt_defaults_reference_date_to_today_when_sent_date_missing() -> None:
    reply = ReplyInput(
        sender="founder@acme.example",
        subject="Re: Intern",
        body="Let's talk.",
    )
    prompt = build_classification_prompt(reply)
    start_idx = prompt.index(REPLY_START_DELIMITER)
    outside = prompt[:start_idx]
    assert f"sent on {date.today().isoformat()}" in outside


def test_details_prompt_states_fixed_label() -> None:
    reply = ReplyInput(
        sent_date=date(2026, 12, 22),
        sender="founder@acme.example",
        subject="OOO",
        headers={"Auto-Submitted": "auto-replied"},
        body="Back on Jan 5.",
    )
    prompt = build_details_prompt(reply, Label.AWAITING_REPLY)
    start_idx = prompt.index(REPLY_START_DELIMITER)
    assert "awaiting_reply" in prompt
    assert "2026-12-22" in prompt[:start_idx]
    assert REPLY_START_DELIMITER in prompt
    assert REPLY_END_DELIMITER in prompt
    assert "Back on Jan 5." in prompt


def test_missing_api_key_raises_only_at_client_creation() -> None:
    settings = _make_settings(gemini_api_key=None)
    assert settings.gemini_api_key is None
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiClient(settings)


def test_retry_on_429_then_success(tmp_path: Any) -> None:
    clock = _FakeClock()

    def handler(model: str, contents: str, config: Any, call_num: int) -> Any:
        if call_num == 1:
            return genai_errors.APIError(429, {"error": {"message": "rate limited"}})
        return _valid_output_json("interested")

    sdk = _FakeSDKClient(handler)
    client = GeminiClient(
        _make_settings(),
        cache_dir=tmp_path,
        clock=clock,
        sleep_fn=clock.sleep,
        sdk_client=sdk,
    )
    out = client.generate("hello")
    assert out.intents == [Label.INTERESTED]
    assert len(sdk.models.calls) == 2
    assert clock.sleeps == [1.0]


def test_invalid_json_is_retried(tmp_path: Any) -> None:
    clock = _FakeClock()

    def handler(model: str, contents: str, config: Any, call_num: int) -> Any:
        if call_num == 1:
            return "{not valid json"
        return _valid_output_json("not_now")

    sdk = _FakeSDKClient(handler)
    client = GeminiClient(
        _make_settings(),
        cache_dir=tmp_path,
        clock=clock,
        sleep_fn=clock.sleep,
        sdk_client=sdk,
    )
    out = client.generate("hello")
    assert out.intents == [Label.NOT_NOW]
    assert len(sdk.models.calls) == 2


def test_fallback_model_used_after_primary_fails_three_times(tmp_path: Any) -> None:
    clock = _FakeClock()

    def handler(model: str, contents: str, config: Any, call_num: int) -> Any:
        if model == "gemini-primary":
            return genai_errors.APIError(503, {"error": {"message": "unavailable"}})
        return _valid_output_json("referral")

    sdk = _FakeSDKClient(handler)
    client = GeminiClient(
        _make_settings(),
        cache_dir=tmp_path,
        clock=clock,
        sleep_fn=clock.sleep,
        sdk_client=sdk,
    )
    out = client.generate("hello")
    assert out.intents == [Label.REFERRAL]
    assert [c["model"] for c in sdk.models.calls] == [
        "gemini-primary",
        "gemini-primary",
        "gemini-primary",
        "gemini-fallback",
    ]
    assert client.last_model_used == "gemini-fallback"


def test_raises_llm_unavailable_when_both_models_fail(tmp_path: Any) -> None:
    clock = _FakeClock()

    def handler(model: str, contents: str, config: Any, call_num: int) -> Any:
        return json.JSONDecodeError("bad", "", 0)

    sdk = _FakeSDKClient(handler)
    client = GeminiClient(
        _make_settings(),
        cache_dir=tmp_path,
        clock=clock,
        sleep_fn=clock.sleep,
        sdk_client=sdk,
    )
    with pytest.raises(LLMUnavailableError):
        client.generate("hello")
    assert len(sdk.models.calls) == 6


def _always_interested(
    model: str, contents: str, config: Any, call_num: int
) -> str:
    return _valid_output_json("interested")


def test_pacing_respects_llm_rpm_with_fake_clock(tmp_path: Any) -> None:
    clock = _FakeClock(start=100.0)
    sdk = _FakeSDKClient(_always_interested)
    client = GeminiClient(
        _make_settings(llm_rpm=2),
        cache_dir=tmp_path,
        clock=clock,
        sleep_fn=clock.sleep,
        sdk_client=sdk,
    )

    client.generate("p1", sample_index=0)
    client.generate("p2", sample_index=0)
    assert clock.sleeps == []

    # Third call within the same 60s window must sleep 60.0s before running.
    client.generate("p3", sample_index=0)
    assert clock.sleeps == [60.0]
    assert clock.now == 160.0


def test_cache_key_differs_by_sample_index_prompt_version_and_temperature(
    tmp_path: Any,
) -> None:
    k0 = compute_cache_key("same prompt", "gemini-primary", PROMPT_VERSION, 0, 0.0)
    k1 = compute_cache_key("same prompt", "gemini-primary", PROMPT_VERSION, 1, 0.0)
    k_other_version = compute_cache_key("same prompt", "gemini-primary", "v1", 0, 0.0)
    k_temp = compute_cache_key("same prompt", "gemini-primary", PROMPT_VERSION, 0, 0.7)
    assert k0 != k1
    assert k0 != k_other_version
    assert k0 != k_temp

    clock = _FakeClock()
    sdk = _FakeSDKClient(_always_interested)
    client = GeminiClient(
        _make_settings(),
        cache_dir=tmp_path,
        clock=clock,
        sleep_fn=clock.sleep,
        sdk_client=sdk,
    )
    client.generate("same prompt", sample_index=0, temperature=0.0)
    client.generate("same prompt", sample_index=0, temperature=0.0)
    client.generate("same prompt", sample_index=1, temperature=0.0)
    client.generate("same prompt", sample_index=0, temperature=0.7)
    # Call 2 hits cache; sample_index=1 and temperature=0.7 miss cache.
    assert len(sdk.models.calls) == 3


def test_c08_proposed_times_without_timezone_validates() -> None:
    details = ExtractedDetails.model_validate({"proposed_times": ["2026-12-25 16:00"]})
    assert details.proposed_times == ["2026-12-25 16:00"]


def test_invalid_detail_field_is_dropped_without_retry(tmp_path: Any) -> None:
    clock = _FakeClock()
    bad_detail_json = json.dumps(
        {
            "intents": ["awaiting_reply"],
            "language": "en",
            "details": {"return_date": "28th", "alternate_contact": "Sam"},
            "injection": False,
            "reason": "OOO",
            "self_confidence": 0.9,
        }
    )

    def handler(model: str, contents: str, config: Any, call_num: int) -> Any:
        return bad_detail_json

    sdk = _FakeSDKClient(handler)
    client = GeminiClient(
        _make_settings(),
        cache_dir=tmp_path,
        clock=clock,
        sleep_fn=clock.sleep,
        sdk_client=sdk,
    )
    out = client.generate("ooo prompt")
    assert out.intents == [Label.AWAITING_REPLY]
    assert out.details.return_date is None
    assert out.details.alternate_contact == "Sam"
    assert out.dropped_fields == ["return_date"]
    assert len(sdk.models.calls) == 1


def test_structural_validation_error_is_retried(tmp_path: Any) -> None:
    clock = _FakeClock()
    missing_intents_json = json.dumps(
        {
            "intents": [],
            "language": "en",
            "details": {},
            "injection": False,
            "reason": "missing",
            "self_confidence": 0.9,
        }
    )

    def handler(model: str, contents: str, config: Any, call_num: int) -> Any:
        return missing_intents_json if call_num == 1 else _valid_output_json("interested")

    sdk = _FakeSDKClient(handler)
    client = GeminiClient(
        _make_settings(),
        cache_dir=tmp_path,
        clock=clock,
        sleep_fn=clock.sleep,
        sdk_client=sdk,
    )
    out = client.generate("missing intents prompt")
    assert out.intents == [Label.INTERESTED]
    assert len(sdk.models.calls) == 2


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("follow_up_date", "March 2027"),
        ("return_date", "2027-01"),
        ("proposed_times", ["2027-01-06 11:00 AM IST"]),
        ("proposed_times", ["01/06/2027"]),
    ],
)
def test_extracted_details_rejects_invalid_date_and_time_formats(
    field: str, bad_value: Any
) -> None:
    with pytest.raises(ValueError):
        ExtractedDetails.model_validate({field: bad_value})


def test_gemini_client_creates_cache_dir_from_settings(tmp_path: Path) -> None:
    target_dir = tmp_path / "nested" / "llm-cache"
    assert not target_dir.exists()

    settings = Settings(
        gemini_api_key="fake-key",
        llm_cache_dir=str(target_dir),
    )
    sdk = _FakeSDKClient(lambda _m, _c, _cfg: _valid_output_json("interested"))
    GeminiClient(settings, sdk_client=sdk)

    assert target_dir.is_dir()
