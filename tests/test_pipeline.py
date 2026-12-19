"""Offline end-to-end tests for pipeline.sort_reply using FakeLLM."""

from __future__ import annotations

from replyclerk.config import Settings
from replyclerk.fakes import FakeLLM
from replyclerk.pipeline import sort_reply
from replyclerk.schemas import Action, ExtractedDetails, Label, LLMOutput, ReplyInput


def _settings() -> Settings:
    return Settings(
        gemini_api_key="fake-key",
        llm_model="gemini-test",
        llm_fallback_model="gemini-test-fallback",
        llm_rpm=5,
        review_threshold=0.7,
        samples=1,
        target_roles="software engineer,sde,backend,ai,ml",
    )


def test_sort_reply_llm_case_end_to_end() -> None:
    reply = ReplyInput(
        id="r-llm-1",
        sender="founder@acme.example",
        subject="Re: Backend Engineer role",
        body="Happy to chat Thursday afternoon! Book here: https://cal.acme.example/chat",
    )
    fake = FakeLLM(
        [
            LLMOutput(
                intents=[Label.INTERESTED],
                language="en",
                details=ExtractedDetails(
                    proposed_times=["Thursday afternoon"],
                    scheduling_link="https://cal.acme.example/chat",
                ),
                injection=False,
                reason="Founder proposed a call and shared a scheduling link.",
                self_confidence=0.92,
            )
        ]
    )

    response = sort_reply(reply, fake, _settings())

    assert len(fake.calls) == 1
    assert response.classification.primary_label == Label.INTERESTED
    assert response.classification.confidence == 0.92
    assert response.classification.confidence_source == "self_reported"
    assert response.decision.action == Action.NOTIFY_USER_NOW
    assert response.decision.needs_review is False
    assert response.decision.display_links == ["https://cal.acme.example/chat"]


def test_sort_reply_rule_bounce_case_end_to_end() -> None:
    reply = ReplyInput(
        id="r37",
        sender="mailer-daemon@acme.example",
        subject="Delivery Status Notification (Failure)",
        headers={"Content-Type": "multipart/report; report-type=delivery-status"},
        body=(
            "550 5.1.1 The email account that you tried to reach does not exist. "
            "You can contact jobs@acme.example instead."
        ),
    )
    fake = FakeLLM([])

    response = sort_reply(reply, fake, _settings())

    # Deterministic permanent bounce rule does not need an LLM call.
    assert len(fake.calls) == 0
    assert response.classification.primary_label == Label.BOUNCE
    assert response.classification.confidence == 1.0
    assert response.classification.confidence_source == "rule"
    assert response.decision.action == Action.TRY_BACKUP_CONTACT
    assert response.decision.needs_review is False
