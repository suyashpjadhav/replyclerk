"""Loader and validator for test_replies.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from replyclerk.schemas import EvalCase


class DatasetError(ValueError):
    """Raised when a dataset file contains invalid or inconsistent rows."""


def load_dataset(path: Path | str) -> list[EvalCase]:
    """Load and validate a JSONL dataset of EvalCase rows.

    Raises DatasetError with the offending row id (or line number) on any failure.
    """
    dataset_path = Path(path)
    cases: list[EvalCase] = []
    seen_ids: set[str] = set()

    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            try:
                raw_obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"Invalid JSON at line {line_no}: {exc}") from exc

            if not isinstance(raw_obj, dict):
                raise DatasetError(f"Expected JSON object at line {line_no}")

            row_id_val = raw_obj.get("id")
            row_label = str(row_id_val) if row_id_val is not None else f"line {line_no}"

            if isinstance(row_id_val, str):
                if row_id_val in seen_ids:
                    raise DatasetError(
                        f"Duplicate row id '{row_id_val}' at line {line_no}"
                    )
                seen_ids.add(row_id_val)

            try:
                case = EvalCase.model_validate(raw_obj)
            except ValidationError as exc:
                raise DatasetError(
                    f"Validation failed for row '{row_label}' (line {line_no}): {exc}"
                ) from exc

            cases.append(case)

    return cases
