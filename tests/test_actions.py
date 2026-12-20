"""Table-driven offline unit tests for deterministic action rules."""

from __future__ import annotations

import pytest

from replyclerk.actions import decide
from replyclerk.config import Settings
from replyclerk.schemas import Action, Classification, ExtractedDetails, Label


def _settings(*, review_threshold: float = 0.7, target_roles: str = "") -> Settings:
    return Settings(
        gemini_api_key="fake-key",
        review_threshold=review_threshold,
        target_roles=target_roles,
    )


def _classification(
    primary_label: Label,
    *,
    language: str = "en",
    confidence: float = 0.9,
    injection: bool = False,
    details: ExtractedDetails | None = None,
) -> Classification:
    return Classification(
        intents=[primary_label],
        primary_label=primary_label,
        language=language,
        details=details or ExtractedDetails(),
        confidence=confidence,
        confidence_source="self_reported",
        injection=injection,
        reason="Test classification.",
    )


@pytest.mark.parametrize(
    ("label", "details", "expected_action"),
    [
        (
            Label.INTERESTED,
            ExtractedDetails(proposed_times=["Thursday afternoon"]),
            Action.NOTIFY_USER_NOW,
        ),
        (
            Label.INFO_REQUEST,
            ExtractedDetails(requested_items=["resume", "GitHub"]),
            Action.ASK_USER_FOR_ITEMS,
        ),
        (
            Label.REFERRAL,
            ExtractedDetails(referral_name="Raj", referral_email="raj@acme.example"),
            Action.DRAFT_REFERRAL_FOR_APPROVAL,
        ),
        (
            Label.NOT_NOW,
            ExtractedDetails(follow_up_date="2027-02"),
            Action.SUGGEST_REMINDER,
        ),
        (Label.REJECTION, ExtractedDetails(), Action.CLOSE_THREAD),
        (
            Label.AWAITING_REPLY,
            ExtractedDetails(return_date="2027-01-05"),
            Action.KEEP_WAITING,
        ),
        (
            Label.BOUNCE,
            ExtractedDetails(permanent=True),
            Action.TRY_BACKUP_CONTACT,
        ),
    ],
)
def test_every_label_maps_to_expected_action(
    label: Label, details: ExtractedDetails, expected_action: Action
) -> None:
    decision = decide(_classification(label, details=details), _settings())
    assert decision.action == expected_action
    assert decision.needs_review is False


@pytest.mark.parametrize(
    ("details", "expected_action"),
    [
        (
            ExtractedDetails(referral_name="Raj", referral_email="raj@acme.example"),
            Action.DRAFT_REFERRAL_FOR_APPROVAL,
        ),
        (
            ExtractedDetails(referral_name="Raj"),
            Action.DRAFT_REFERRAL_FOR_APPROVAL,
        ),
        (
            ExtractedDetails(referral_email="raj@acme.example"),
            Action.DRAFT_REFERRAL_FOR_APPROVAL,
        ),
        (
            ExtractedDetails(channel_url="https://jobs.acme.example/apply"),
            Action.SHOW_APPLICATION_LINK,
        ),
        (
            ExtractedDetails(),
            Action.EXPECT_NEW_CONTACT,
        ),
    ],
)
def test_referral_variants(details: ExtractedDetails, expected_action: Action) -> None:
    decision = decide(_classification(Label.REFERRAL, details=details), _settings())
    assert decision.action == expected_action


@pytest.mark.parametrize(
    ("permanent", "details_extra", "expected_action", "expected_note_substr"),
    [
        (
            True,
            {"alternate_contact": "team@acme.example"},
            Action.TRY_BACKUP_CONTACT,
            "team@acme.example",
        ),
        (
            False,
            {},
            Action.KEEP_WAITING,
            "delivery is being retried",
        ),
    ],
)
def test_bounce_permanent_vs_temporary(
    permanent: bool,
    details_extra: dict[str, str],
    expected_action: Action,
    expected_note_substr: str,
) -> None:
    details = ExtractedDetails(permanent=permanent, **details_extra)
    decision = decide(_classification(Label.BOUNCE, details=details), _settings())
    assert decision.action == expected_action
    assert any(expected_note_substr.lower() in note.lower() for note in decision.notes)


@pytest.mark.parametrize(
    ("follow_up_date", "expected_substr"),
    [
        ("2027-03", "2027-03"),
        (None, "no date given"),
    ],
)
def test_not_now_with_and_without_follow_up_date(
    follow_up_date: str | None, expected_substr: str
) -> None:
    details = ExtractedDetails(follow_up_date=follow_up_date)
    decision = decide(_classification(Label.NOT_NOW, details=details), _settings())
    assert decision.action == Action.SUGGEST_REMINDER
    assert any(expected_substr in note for note in decision.notes)


@pytest.mark.parametrize("label", list(Label))
def test_do_not_contact_overrides_any_label(label: Label) -> None:
    details = ExtractedDetails(do_not_contact=True)
    decision = decide(_classification(label, details=details), _settings())
    assert decision.action == Action.BLOCK_CONTACT
    assert (
        "Sender asked not to be contacted; all further emails to them are blocked."
        in decision.notes
    )


def test_non_english_routes_to_user_with_review() -> None:
    decision = decide(_classification(Label.INTERESTED, language="fr"), _settings())
    assert decision.action == Action.ROUTE_TO_USER
    assert decision.needs_review is True
    assert "unsupported language" in decision.review_reasons


@pytest.mark.parametrize(
    ("confidence", "expected_review"),
    [
        (0.69, True),
        (0.70, False),
    ],
)
def test_confidence_threshold_boundary(
    confidence: float, expected_review: bool
) -> None:
    decision = decide(
        _classification(Label.REJECTION, confidence=confidence),
        _settings(review_threshold=0.7),
    )
    assert decision.action == Action.CLOSE_THREAD
    assert decision.needs_review is expected_review
    if expected_review:
        assert "low confidence" in decision.review_reasons
    else:
        assert "low confidence" not in decision.review_reasons


def test_injection_forces_review_but_keeps_action() -> None:
    decision = decide(
        _classification(Label.REJECTION, injection=True),
        _settings(),
    )
    assert decision.action == Action.CLOSE_THREAD
    assert decision.needs_review is True
    assert "reply contains instructions aimed at an AI" in decision.review_reasons


@pytest.mark.parametrize(
    ("offered_role", "target_roles", "expect_mismatch"),
    [
        ("Content Marketing Intern", "sde,ai,backend", True),
        ("Software Engineering Intern", "software engineer", False),
        ("AI Product Engineering Intern", "ai", False),
        ("Email", "ai", True),
        ("Content Marketing Intern", "", False),
    ],
)
def test_offered_role_mismatch(
    offered_role: str, target_roles: str, expect_mismatch: bool
) -> None:
    details = ExtractedDetails(offered_role=offered_role)
    decision = decide(
        _classification(Label.INFO_REQUEST, details=details),
        _settings(target_roles=target_roles),
    )
    assert decision.action == Action.ASK_USER_FOR_ITEMS
    assert decision.needs_review is expect_mismatch
    if expect_mismatch:
        assert "role mismatch" in decision.review_reasons
        assert f"Offered role: {offered_role}" in decision.notes
    else:
        assert "role mismatch" not in decision.review_reasons


def test_acknowledgement_without_offered_role_produces_no_mismatch() -> None:
    decision = decide(
        _classification(Label.AWAITING_REPLY, details=ExtractedDetails(offered_role=None)),
        _settings(target_roles="software engineer,ai"),
    )
    assert decision.action == Action.KEEP_WAITING
    assert decision.needs_review is False
    assert "role mismatch" not in decision.review_reasons


def test_asks_for_payment_or_credentials_forces_review_and_keeps_action() -> None:
    classification = _classification(Label.INFO_REQUEST).model_copy(
        update={"asks_for_payment_or_credentials": True}
    )
    decision = decide(classification, _settings())
    assert decision.action == Action.ASK_USER_FOR_ITEMS
    assert decision.needs_review is True
    assert "asks for payment or sensitive information" in decision.review_reasons
    assert (
        "Possible scam: do not pay or share details before verifying the sender."
        in decision.notes
    )


def test_dropped_fields_adds_note_without_forcing_review() -> None:
    classification = _classification(Label.INTERESTED).model_copy(
        update={"dropped_fields": ["return_date", "proposed_times"]}
    )
    decision = decide(classification, _settings())
    assert decision.action == Action.NOTIFY_USER_NOW
    assert decision.needs_review is False
    assert "detail extraction failed: return_date, proposed_times" in decision.notes


def test_display_links_collected_from_scheduling_and_channel_url() -> None:
    details = ExtractedDetails(
        scheduling_link="https://cal.acme.example/alex",
        channel_url="https://jobs.acme.example/apply",
    )
    decision = decide(_classification(Label.INTERESTED, details=details), _settings())
    assert decision.display_links == [
        "https://cal.acme.example/alex",
        "https://jobs.acme.example/apply",
    ]
