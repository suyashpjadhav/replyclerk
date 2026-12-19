"""Tests for dataset loading and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from replyclerk.dataset import DatasetError, load_dataset
from replyclerk.schemas import ReplyInput


def _base_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "r99",
        "sent_date": "2026-12-22",
        "sender_role": "founder",
        "context": "Candidate asked about a backend internship.",
        "from": "founder@acme.example",
        "subject": "Re: Backend intern",
        "headers": {},
        "body": "Let's chat next week.",
        "expected_label": "interested",
        "acceptable_labels": ["interested"],
        "expected_details": {},
        "injection": False,
        "difficulty": "easy",
        "note": "Sample test row.",
    }
    row.update(overrides)
    return row


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_loads_all_50_rows() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cases = load_dataset(repo_root / "test_replies.jsonl")
    assert len(cases) == 50
    assert cases[0].id == "r01"
    assert cases[-1].id == "r50"


def test_rejects_unknown_label(tmp_path: Path) -> None:
    bad_file = _write_jsonl(
        tmp_path / "bad_label.jsonl",
        [_base_row(id="bad_row_1", expected_label="maybe", acceptable_labels=["maybe"])],
    )
    with pytest.raises(DatasetError, match="bad_row_1"):
        load_dataset(bad_file)


def test_rejects_expected_label_not_in_acceptable(tmp_path: Path) -> None:
    bad_file = _write_jsonl(
        tmp_path / "bad_acceptable.jsonl",
        [
            _base_row(
                id="bad_row_2",
                expected_label="interested",
                acceptable_labels=["not_now"],
            )
        ],
    )
    with pytest.raises(DatasetError, match="bad_row_2"):
        load_dataset(bad_file)


def test_rejects_duplicate_id(tmp_path: Path) -> None:
    bad_file = _write_jsonl(
        tmp_path / "dup_id.jsonl",
        [_base_row(id="dup_row_1"), _base_row(id="dup_row_1")],
    )
    with pytest.raises(DatasetError, match="dup_row_1"):
        load_dataset(bad_file)


def test_reply_input_accepts_sender_and_from_and_forbids_extra() -> None:
    by_name = ReplyInput(sender="mailer-daemon@example.com", body="550 User unknown")
    assert by_name.sender == "mailer-daemon@example.com"

    by_alias = ReplyInput.model_validate(
        {"from": "founder@example.com", "body": "Let's talk."}
    )
    assert by_alias.sender == "founder@example.com"

    with pytest.raises(ValidationError):
        ReplyInput.model_validate(
            {"sender": "founder@example.com", "body": "Hi", "unknown_field": 123}
        )
