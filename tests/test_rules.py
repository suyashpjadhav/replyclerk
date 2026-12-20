"""Tests for the deterministic pre-LLM rules layer."""

from __future__ import annotations

from pathlib import Path

import pytest

from replyclerk.dataset import load_dataset
from replyclerk.rules import apply_rules
from replyclerk.schemas import EvalCase, Label, ReplyInput


@pytest.fixture(scope="module")
def dataset_by_id() -> dict[str, EvalCase]:
    repo_root = Path(__file__).resolve().parent.parent
    cases = load_dataset(repo_root / "test_replies.jsonl")
    return {case.id: case for case in cases}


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


@pytest.mark.parametrize("case_id", ["r37", "r38"])
def test_permanent_bounces(dataset_by_id: dict[str, EvalCase], case_id: str) -> None:
    result = apply_rules(_to_reply_input(dataset_by_id[case_id]))
    assert result is not None
    assert result.label == Label.BOUNCE
    assert result.details.permanent is True
    assert result.needs_detail_extraction is False
    assert result.rule_name


def test_temporary_bounce(dataset_by_id: dict[str, EvalCase]) -> None:
    result = apply_rules(_to_reply_input(dataset_by_id["r40"]))
    assert result is not None
    assert result.label == Label.BOUNCE
    assert result.details.permanent is False
    assert result.needs_detail_extraction is False
    assert result.rule_name


@pytest.mark.parametrize("case_id", ["r33", "r34", "r36"])
def test_auto_reply_awaiting_reply(
    dataset_by_id: dict[str, EvalCase], case_id: str
) -> None:
    result = apply_rules(_to_reply_input(dataset_by_id[case_id]))
    assert result is not None
    assert result.label == Label.AWAITING_REPLY
    assert result.needs_detail_extraction is True
    assert result.rule_name


def test_auto_generated_is_sent_to_llm(dataset_by_id: dict[str, EvalCase]) -> None:
    assert apply_rules(_to_reply_input(dataset_by_id["r45"])) is None
    reply = ReplyInput(
        sender="ats@acme.example",
        headers={"AUTO-SUBMITTED": "AUTO-GENERATED"},
        body="Thank you for applying.",
    )
    assert apply_rules(reply) is None


def test_auto_reply_exception_returns_none(dataset_by_id: dict[str, EvalCase]) -> None:
    result = apply_rules(_to_reply_input(dataset_by_id["r39"]))
    assert result is None


def test_normal_human_reply_returns_none(dataset_by_id: dict[str, EvalCase]) -> None:
    result = apply_rules(_to_reply_input(dataset_by_id["r01"]))
    assert result is None


def test_auto_submitted_no_returns_none() -> None:
    reply = ReplyInput(
        sender="founder@acme.example",
        headers={"Auto-Submitted": " no "},
        body="Happy to chat next week.",
    )
    assert apply_rules(reply) is None


@pytest.mark.parametrize(
    ("headers", "expected_label"),
    [
        ({"auto-submitted": "auto-replied"}, Label.AWAITING_REPLY),
        ({"x-autoreply": "yes"}, Label.AWAITING_REPLY),
        (
            {"content-type": "multipart/report; report-type=delivery-status"},
            Label.BOUNCE,
        ),
    ],
)
def test_header_names_are_case_insensitive(
    headers: dict[str, str], expected_label: Label
) -> None:
    reply = ReplyInput(
        sender="someone@acme.example",
        headers=headers,
        body="Automated message.",
    )
    result = apply_rules(reply)
    assert result is not None
    assert result.label == expected_label
    assert result.rule_name


def test_bounce_detected_by_sender_without_header() -> None:
    reply = ReplyInput(
        sender="Postmaster@acme.example",
        headers={},
        body="550 User unknown",
    )
    result = apply_rules(reply)
    assert result is not None
    assert result.label == Label.BOUNCE
    assert result.details.permanent is True
    assert result.needs_detail_extraction is False
    assert result.rule_name
