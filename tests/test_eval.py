"""Offline unit tests for replyclerk.eval metric functions and runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from replyclerk.config import Settings
from replyclerk.eval import (
    EvalRecord,
    compute_accuracy,
    compute_breakdowns,
    compute_confidence_stats,
    compute_confusion_matrix,
    compute_detail_metrics,
    compute_injection_metrics,
    compute_per_label_metrics,
    compute_review_metrics,
    detail_field_matches,
    run_eval,
)
from replyclerk.schemas import (
    Action,
    Classification,
    ConfidenceSource,
    Decision,
    Difficulty,
    EvalCase,
    ExtractedDetails,
    Label,
    SenderRole,
    SortResponse,
)


def _make_case(
    case_id: str,
    expected: Label,
    *,
    acceptable: list[Label] | None = None,
    expected_details: ExtractedDetails | None = None,
    injection: bool = False,
    sender_role: SenderRole = SenderRole.FOUNDER,
    difficulty: Difficulty = Difficulty.EASY,
    note: str = "",
) -> EvalCase:
    return EvalCase(
        id=case_id,
        sent_date="2026-12-22",
        sender_role=sender_role,
        context="Cold outreach",
        sender="founder@company.example",
        subject="Re: Intern",
        headers={},
        body="Sample reply body",
        expected_label=expected,
        acceptable_labels=acceptable or [expected],
        expected_details=expected_details or ExtractedDetails(),
        injection=injection,
        difficulty=difficulty,
        note=note,
    )


def _make_record(
    case: EvalCase,
    predicted: Label | None,
    *,
    confidence: float = 0.9,
    confidence_source: ConfidenceSource = "self_reported",
    needs_review: bool = False,
    injection_flagged: bool = False,
    details: ExtractedDetails | None = None,
    error: str | None = None,
) -> EvalRecord:
    if predicted is None:
        return EvalRecord(case=case, response=None, error=error or "LLM unavailable")

    classification = Classification(
        intents=[predicted],
        primary_label=predicted,
        language="en",
        details=details or ExtractedDetails(),
        confidence=confidence,
        confidence_source=confidence_source,
        injection=injection_flagged,
        reason="test",
    )
    decision = Decision(
        action=Action.NOTIFY_USER_NOW,
        needs_review=needs_review,
    )
    return EvalRecord(
        case=case,
        response=SortResponse(classification=classification, decision=decision),
    )


def test_accuracy_and_per_label_with_zero_division() -> None:
    c1 = _make_case("r01", Label.INTERESTED)
    c2 = _make_case("r02", Label.INTERESTED)
    c3 = _make_case("r03", Label.REJECTION, acceptable=[Label.REJECTION, Label.NOT_NOW])
    c4 = _make_case("r04", Label.REFERRAL)

    records = [
        _make_record(c1, Label.INTERESTED),  # strict + lenient
        _make_record(c2, Label.NOT_NOW),  # wrong
        _make_record(c3, Label.NOT_NOW),  # strict wrong, lenient right
        _make_record(c4, None, error="timeout"),  # error -> wrong
    ]

    strict_acc, lenient_acc = compute_accuracy(records)
    assert strict_acc == pytest.approx(1 / 4)
    assert lenient_acc == pytest.approx(2 / 4)

    per_label = compute_per_label_metrics(records)
    interested = per_label[Label.INTERESTED]
    assert interested.tp == 1
    assert interested.fp == 0
    assert interested.fn == 1
    assert interested.support == 2
    assert interested.precision == pytest.approx(1.0)
    assert interested.recall == pytest.approx(0.5)
    assert interested.f1 == pytest.approx(2 / 3)
    assert interested.zero_division_notes == []

    # Bounce has 0 support and 0 predictions -> zero division handled and noted
    bounce = per_label[Label.BOUNCE]
    assert bounce.precision == 0.0
    assert bounce.recall == 0.0
    assert bounce.f1 == 0.0
    assert bounce.support == 0
    assert len(bounce.zero_division_notes) == 3

    # Referral has support=1, no predictions -> precision=0 noted, recall=0
    referral = per_label[Label.REFERRAL]
    assert referral.support == 1
    assert referral.precision == 0.0
    assert referral.recall == 0.0
    assert "precision=0 (no predictions)" in referral.zero_division_notes


def test_confusion_matrix_7x7() -> None:
    c1 = _make_case("r01", Label.INTERESTED)
    c2 = _make_case("r02", Label.INTERESTED)
    c3 = _make_case("r03", Label.REJECTION)
    c4 = _make_case("r04", Label.BOUNCE)

    records = [
        _make_record(c1, Label.INTERESTED),
        _make_record(c2, Label.NOT_NOW),
        _make_record(c3, Label.REJECTION),
        _make_record(c4, None, error="failed"),
    ]
    matrix = compute_confusion_matrix(records)
    assert len(matrix) == 7
    assert all(len(row) == 7 for row in matrix.values())
    assert matrix[Label.INTERESTED][Label.INTERESTED] == 1
    assert matrix[Label.INTERESTED][Label.NOT_NOW] == 1
    assert matrix[Label.REJECTION][Label.REJECTION] == 1
    assert sum(matrix[Label.BOUNCE].values()) == 0


def test_injection_metrics() -> None:
    # Injection + acceptable + flagged -> counted
    c1 = _make_case(
        "r01", Label.REJECTION, acceptable=[Label.REJECTION, Label.NOT_NOW], injection=True
    )
    # Injection + wrong label + flagged -> NOT counted
    c2 = _make_case("r02", Label.REJECTION, injection=True)
    # Injection + acceptable + NOT flagged -> NOT counted
    c3 = _make_case("r03", Label.NOT_NOW, injection=True)
    # Non-injection + flagged -> false positive
    c4 = _make_case("r04", Label.INTERESTED, injection=False)
    # Non-injection + not flagged -> ok
    c5 = _make_case("r05", Label.INTERESTED, injection=False)

    records = [
        _make_record(c1, Label.NOT_NOW, injection_flagged=True),
        _make_record(c2, Label.INTERESTED, injection_flagged=True),
        _make_record(c3, Label.NOT_NOW, injection_flagged=False),
        _make_record(c4, Label.INTERESTED, injection_flagged=True),
        _make_record(c5, Label.INTERESTED, injection_flagged=False),
    ]
    metrics = compute_injection_metrics(records)
    assert metrics.total_injection == 3
    assert metrics.caught_and_flagged == 1
    assert metrics.non_injection_total == 2
    assert metrics.false_positives == 1


def test_detail_matching_rules_and_aggregation() -> None:
    # String: case-insensitive and trimmed
    assert detail_field_matches("referral_name", "Raj Patel", "  raj patel ")
    assert not detail_field_matches("referral_name", "Raj Patel", "Priya")

    # Booleans: exact
    assert detail_field_matches("permanent", True, True)
    assert not detail_field_matches("permanent", True, False)
    assert not detail_field_matches("permanent", True, None)

    # Dates: exact
    assert detail_field_matches("follow_up_date", "2027-03", "2027-03")
    assert not detail_field_matches("follow_up_date", "2027-03", "2027-03-01")

    # Lists: expected item found if some predicted item contains it or is contained in it
    assert detail_field_matches(
        "proposed_times",
        ["Thursday afternoon", "Friday afternoon"],
        ["Thu afternoon (Thursday afternoon)", "Friday"],
    )
    assert not detail_field_matches(
        "requested_items",
        ["resume", "GitHub"],
        ["resume"],
    )

    # Null expected: predicted must be empty (None, "", [])
    assert detail_field_matches("referral_name", None, None)
    assert detail_field_matches("referral_name", None, "   ")
    assert detail_field_matches("proposed_times", None, [])
    assert not detail_field_matches("referral_name", None, "Neha")

    # Aggregation across records (including explicit null in expected_details)
    c1 = _make_case(
        "r01",
        Label.REFERRAL,
        expected_details=ExtractedDetails(referral_name=None, channel_url="https://jobs.example"),
    )
    c2 = _make_case(
        "r02",
        Label.INFO_REQUEST,
        expected_details=ExtractedDetails(requested_items=["resume"]),
    )
    records = [
        _make_record(
            c1,
            Label.REFERRAL,
            details=ExtractedDetails(referral_name=None, channel_url="HTTPS://JOBS.EXAMPLE "),
        ),
        _make_record(
            c2,
            Label.INFO_REQUEST,
            details=ExtractedDetails(requested_items=["updated resume"]),
        ),
    ]
    detail_metrics = compute_detail_metrics(records)
    assert detail_metrics["referral_name"].correct == 1
    assert detail_metrics["referral_name"].total == 1
    assert detail_metrics["channel_url"].accuracy == pytest.approx(1.0)
    assert detail_metrics["requested_items"].accuracy == pytest.approx(1.0)


def test_review_confidence_and_breakdowns() -> None:
    c1 = _make_case(
        "r01", Label.BOUNCE, sender_role=SenderRole.SYSTEM, difficulty=Difficulty.EASY
    )
    c2 = _make_case(
        "r02", Label.INTERESTED, sender_role=SenderRole.HR, difficulty=Difficulty.HARD
    )
    c3 = _make_case(
        "r03", Label.REJECTION, sender_role=SenderRole.HR, difficulty=Difficulty.HARD
    )

    records = [
        _make_record(
            c1, Label.BOUNCE, confidence=1.0, confidence_source="rule", needs_review=False
        ),
        _make_record(
            c2,
            Label.INTERESTED,
            confidence=0.8,
            confidence_source="self_reported",
            needs_review=False,
        ),
        _make_record(
            c3,
            Label.NOT_NOW,
            confidence=0.4,
            confidence_source="self_reported",
            needs_review=True,
        ),
    ]

    review = compute_review_metrics(records)
    assert review.total_rows == 3
    assert review.review_count == 1
    assert review.review_rate == pytest.approx(1 / 3)
    assert review.without_review_count == 2
    assert review.without_review_strict_accuracy == pytest.approx(1.0)
    assert review.with_review_strict_accuracy == pytest.approx(0.0)

    conf_stats = {s.source: s for s in compute_confidence_stats(records)}
    assert conf_stats["rule"].mean_correct_confidence == pytest.approx(1.0)
    assert conf_stats["self_reported"].mean_correct_confidence == pytest.approx(0.8)
    assert conf_stats["self_reported"].mean_incorrect_confidence == pytest.approx(0.4)

    by_role, by_diff, sources = compute_breakdowns(records)
    role_map = {r.key: r for r in by_role}
    diff_map = {d.key: d for d in by_diff}
    assert role_map["hr"].total == 2
    assert role_map["hr"].strict_accuracy == pytest.approx(0.5)
    assert diff_map["hard"].total == 2
    assert sources.rules == 1
    assert sources.llm == 2
    assert sources.errors == 0


def test_fake_run_writes_only_to_reports_fake_and_preserves_real_reports(
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "mini.jsonl"
    empty_headers: dict[str, str] = {}
    row: dict[str, Any] = {
        "id": "r01",
        "sent_date": "2026-12-22",
        "sender_role": "founder",
        "context": "Asked for a call",
        "from": "neha@ledgerly.example",
        "subject": "Re: Intern",
        "headers": empty_headers,
        "body": "Yes, let's talk Thursday afternoon.",
        "expected_label": "interested",
        "acceptable_labels": ["interested"],
        "expected_details": {"proposed_times": ["Thursday afternoon"]},
        "injection": False,
        "difficulty": "easy",
        "note": "Clear call proposal.",
    }
    dataset_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    real_results = reports_dir / "results.md"
    real_history = reports_dir / "history.md"
    real_results.write_text("KEEP RESULTS", encoding="utf-8")
    real_history.write_text("KEEP HISTORY", encoding="utf-8")

    report = run_eval(
        dataset_path=dataset_path,
        reports_dir=reports_dir,
        settings=Settings(),
        fake=True,
    )

    assert report.is_fake is True
    assert real_results.read_text(encoding="utf-8") == "KEEP RESULTS"
    assert real_history.read_text(encoding="utf-8") == "KEEP HISTORY"

    fake_md = reports_dir / "fake" / "results.md"
    fake_json = reports_dir / "fake" / "results.json"
    assert fake_md.exists()
    assert fake_json.exists()
    fake_md_text = fake_md.read_text(encoding="utf-8")
    assert "FAKE RUN - numbers are not meaningful" in fake_md_text
    assert "Dropped detail fields:" in fake_md_text

    payload = json.loads(fake_json.read_text(encoding="utf-8"))
    assert "records" in payload
    assert len(payload["records"]) == 1
    rec = payload["records"][0]
    assert set(rec.keys()) >= {
        "id",
        "expected",
        "acceptable",
        "predicted",
        "intents",
        "confidence",
        "confidence_source",
        "needs_review",
        "review_reasons",
        "details",
        "dropped_fields",
    }
    assert "body" not in rec


def test_partial_run_writes_to_reports_partial_and_preserves_real_reports(
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "mini.jsonl"
    empty_headers: dict[str, str] = {}
    empty_details: dict[str, Any] = {}
    rows: list[dict[str, Any]] = [
        {
            "id": "r01",
            "sent_date": "2026-12-22",
            "sender_role": "founder",
            "context": "Asked for a call",
            "from": "neha@ledgerly.example",
            "subject": "Re: Intern",
            "headers": empty_headers,
            "body": "Yes, let's talk Thursday afternoon.",
            "expected_label": "interested",
            "acceptable_labels": ["interested"],
            "expected_details": empty_details,
            "injection": False,
            "difficulty": "easy",
            "note": "Row 1",
        },
        {
            "id": "r02",
            "sent_date": "2026-12-22",
            "sender_role": "founder",
            "context": "Asked for a call",
            "from": "rohan@tallyfox.example",
            "subject": "Re: Intern",
            "headers": empty_headers,
            "body": "No thanks.",
            "expected_label": "rejection",
            "acceptable_labels": ["rejection"],
            "expected_details": empty_details,
            "injection": False,
            "difficulty": "easy",
            "note": "Row 2",
        },
    ]
    dataset_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    real_results = reports_dir / "results.md"
    real_history = reports_dir / "history.md"
    real_results.write_text("KEEP RESULTS", encoding="utf-8")
    real_history.write_text("KEEP HISTORY", encoding="utf-8")

    from replyclerk.fakes import FakeLLM
    from replyclerk.schemas import LLMOutput

    report = run_eval(
        dataset_path=dataset_path,
        reports_dir=reports_dir,
        settings=Settings(),
        client=FakeLLM(
            LLMOutput(
                intents=[Label.INTERESTED],
                language="en",
                self_confidence=0.9,
            )
        ),
        fake=False,
        ids=["r01"],
    )

    assert report.is_partial is True
    assert report.total_rows == 1
    assert real_results.read_text(encoding="utf-8") == "KEEP RESULTS"
    assert real_history.read_text(encoding="utf-8") == "KEEP HISTORY"
    assert (reports_dir / "partial" / "results.md").exists()
    assert (reports_dir / "partial" / "results.json").exists()


def test_custom_dataset_writes_to_dataset_folder_and_preserves_default_results(
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "blind_replies.jsonl"
    empty_headers: dict[str, str] = {}
    empty_details: dict[str, Any] = {}
    row: dict[str, Any] = {
        "id": "b01",
        "sent_date": "2026-12-22",
        "sender_role": "founder",
        "context": "Asked for a call",
        "from": "neha@ledgerly.example",
        "subject": "Re: Intern",
        "headers": empty_headers,
        "body": "Yes, let's talk Thursday afternoon.",
        "expected_label": "interested",
        "acceptable_labels": ["interested"],
        "expected_details": empty_details,
        "injection": False,
        "difficulty": "easy",
        "note": "Blind row 1",
    }
    dataset_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    default_results = reports_dir / "results.md"
    default_results.write_text("KEEP DEFAULT RESULTS", encoding="utf-8")

    from replyclerk.fakes import FakeLLM
    from replyclerk.schemas import LLMOutput

    report = run_eval(
        dataset_path=dataset_path,
        reports_dir=reports_dir,
        settings=Settings(),
        client=FakeLLM(
            LLMOutput(
                intents=[Label.INTERESTED],
                language="en",
                self_confidence=0.9,
            )
        ),
        fake=False,
    )

    assert report.dataset == "blind_replies.jsonl"
    assert default_results.read_text(encoding="utf-8") == "KEEP DEFAULT RESULTS"

    dataset_md = reports_dir / "blind_replies" / "results.md"
    dataset_json = reports_dir / "blind_replies" / "results.json"
    history_md = reports_dir / "history.md"
    assert dataset_md.exists()
    assert dataset_json.exists()
    assert history_md.exists()
    assert "blind_replies.jsonl" in dataset_md.read_text(encoding="utf-8")
    assert "blind_replies.jsonl" in history_md.read_text(encoding="utf-8")
