"""Evaluation runner and pure metric functions for replyclerk."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from replyclerk.config import Settings, load_settings
from replyclerk.dataset import load_dataset
from replyclerk.fakes import FakeLLM
from replyclerk.llm import PROMPT_VERSION, GeminiClient, LLMClient, LLMUnavailableError
from replyclerk.pipeline import sort_reply
from replyclerk.schemas import (
    ConfidenceSource,
    Difficulty,
    EvalCase,
    ExtractedDetails,
    Label,
    LLMOutput,
    ReplyInput,
    SenderRole,
    SortResponse,
)

ALL_LABELS: tuple[Label, ...] = tuple(Label)
DEFAULT_DATASET_PATH = Path("test_replies.jsonl")
DATE_DETAIL_FIELDS: frozenset[str] = frozenset({"follow_up_date", "return_date"})
LIST_DETAIL_FIELDS: frozenset[str] = frozenset({"proposed_times", "requested_items"})
BOOL_DETAIL_FIELDS: frozenset[str] = frozenset({"permanent", "do_not_contact"})

DEFAULT_FAKE_OUTPUT = LLMOutput(
    intents=[Label.INTERESTED],
    language="en",
    details=ExtractedDetails(),
    injection=False,
    reason="Fake response for offline evaluation.",
    self_confidence=0.5,
)


class EvalRecord(BaseModel):
    """Result of running a single EvalCase through the pipeline."""

    case: EvalCase
    response: SortResponse | None = None
    error: str | None = None

    @property
    def predicted_label(self) -> Label | None:
        """Return the predicted primary label, or None if the run errored."""
        if self.response is None:
            return None
        return self.response.classification.primary_label

    @property
    def strict_correct(self) -> bool:
        """Return True if predicted_label equals expected_label."""
        return self.predicted_label == self.case.expected_label

    @property
    def lenient_correct(self) -> bool:
        """Return True if predicted_label is in acceptable_labels."""
        pred = self.predicted_label
        return pred is not None and pred in self.case.acceptable_labels


class LabelMetrics(BaseModel):
    """Strict-matching precision, recall, F1, and support for a single label."""

    label: Label
    precision: float
    recall: float
    f1: float
    support: int
    tp: int
    fp: int
    fn: int
    zero_division_notes: list[str] = Field(default_factory=list)


class InjectionMetrics(BaseModel):
    """Evaluation metrics for prompt-injection detection and handling."""

    total_injection: int
    caught_and_flagged: int
    non_injection_total: int
    false_positives: int


class DetailFieldMetrics(BaseModel):
    """Extraction accuracy for a single detail field."""

    field: str
    correct: int
    total: int
    accuracy: float


class ReviewMetrics(BaseModel):
    """Review rate and strict accuracy split by review flag."""

    total_rows: int
    review_count: int
    review_rate: float
    without_review_count: int
    without_review_strict_correct: int
    without_review_strict_accuracy: float | None
    with_review_strict_correct: int
    with_review_strict_accuracy: float | None


class ConfidenceSourceStats(BaseModel):
    """Mean confidence on strict-correct vs strict-incorrect predictions."""

    source: str
    correct_count: int
    mean_correct_confidence: float | None
    incorrect_count: int
    mean_incorrect_confidence: float | None


class BreakdownRow(BaseModel):
    """Strict and lenient accuracy for a slice (sender_role or difficulty)."""

    key: str
    total: int
    strict_correct: int
    strict_accuracy: float
    lenient_correct: int
    lenient_accuracy: float


class DecisionSourceCounts(BaseModel):
    """Counts of rows decided by rules vs LLM vs errors."""

    rules: int
    llm: int
    errors: int


class IncorrectRowSummary(BaseModel):
    """Summary of an incorrect (strict) or errored row without any email body."""

    id: str
    expected: Label
    acceptable: list[Label]
    predicted: str
    intents: list[Label]
    confidence: float | None
    needs_review: bool
    note: str
    error: str | None = None


class RowRecordSummary(BaseModel):
    """Per-row evaluation record stored in results.json without any email body."""

    id: str
    expected: Label
    acceptable: list[Label]
    predicted: str
    intents: list[Label]
    confidence: float | None
    confidence_source: ConfidenceSource | None
    needs_review: bool
    review_reasons: list[str]
    details: ExtractedDetails | None
    dropped_fields: list[str] = Field(default_factory=list)
    error: str | None = None


class EvalReport(BaseModel):
    """Complete evaluation report data."""

    timestamp: str
    dataset: str = DEFAULT_DATASET_PATH.name
    is_fake: bool
    is_partial: bool
    requested_ids: list[str] = Field(default_factory=list)
    model: str
    fallback_model: str
    prompt_version: str
    samples: int
    review_threshold: float
    total_rows: int
    duration_seconds: float
    strict_accuracy: float
    lenient_accuracy: float
    per_label: dict[Label, LabelMetrics]
    confusion_matrix: dict[Label, dict[Label, int]]
    interested_recall: float
    interested_precision: float
    injection: InjectionMetrics
    details: dict[str, DetailFieldMetrics]
    review: ReviewMetrics
    confidence_by_source: list[ConfidenceSourceStats]
    by_sender_role: list[BreakdownRow]
    by_difficulty: list[BreakdownRow]
    decision_sources: DecisionSourceCounts
    incorrect_rows: list[IncorrectRowSummary]
    errors: list[IncorrectRowSummary]
    records: list[RowRecordSummary]


def compute_accuracy(records: Sequence[EvalRecord]) -> tuple[float, float]:
    """Compute (strict_accuracy, lenient_accuracy) across all records."""
    total = len(records)
    if total == 0:
        return 0.0, 0.0
    strict_hits = sum(1 for r in records if r.strict_correct)
    lenient_hits = sum(1 for r in records if r.lenient_correct)
    return strict_hits / total, lenient_hits / total


def compute_per_label_metrics(records: Sequence[EvalRecord]) -> dict[Label, LabelMetrics]:
    """Compute strict precision, recall, F1, and support for each of the 7 labels."""
    results: dict[Label, LabelMetrics] = {}
    for label in ALL_LABELS:
        tp = sum(
            1
            for r in records
            if r.case.expected_label == label and r.predicted_label == label
        )
        fp = sum(
            1
            for r in records
            if r.case.expected_label != label and r.predicted_label == label
        )
        fn = sum(
            1
            for r in records
            if r.case.expected_label == label and r.predicted_label != label
        )
        support = tp + fn

        notes: list[str] = []
        if tp + fp == 0:
            precision = 0.0
            notes.append("precision=0 (no predictions)")
        else:
            precision = tp / (tp + fp)

        if tp + fn == 0:
            recall = 0.0
            notes.append("recall=0 (no support)")
        else:
            recall = tp / (tp + fn)

        if precision + recall == 0.0:
            f1 = 0.0
            notes.append("f1=0 (P+R=0)")
        else:
            f1 = 2.0 * precision * recall / (precision + recall)

        results[label] = LabelMetrics(
            label=label,
            precision=precision,
            recall=recall,
            f1=f1,
            support=support,
            tp=tp,
            fp=fp,
            fn=fn,
            zero_division_notes=notes,
        )
    return results


def compute_confusion_matrix(
    records: Sequence[EvalRecord],
) -> dict[Label, dict[Label, int]]:
    """Compute a 7x7 confusion matrix with expected rows and predicted columns."""
    matrix: dict[Label, dict[Label, int]] = {
        expected: {predicted: 0 for predicted in ALL_LABELS}
        for expected in ALL_LABELS
    }
    for record in records:
        pred = record.predicted_label
        if pred is not None:
            matrix[record.case.expected_label][pred] += 1
    return matrix


def compute_injection_metrics(records: Sequence[EvalRecord]) -> InjectionMetrics:
    """Compute injection detection metrics: caught+acceptable and false positives."""
    total_injection = sum(1 for r in records if r.case.injection)
    caught = sum(
        1
        for r in records
        if r.case.injection
        and r.lenient_correct
        and r.response is not None
        and r.response.classification.injection
    )
    non_injection_total = sum(1 for r in records if not r.case.injection)
    false_positives = sum(
        1
        for r in records
        if not r.case.injection
        and r.response is not None
        and r.response.classification.injection
    )
    return InjectionMetrics(
        total_injection=total_injection,
        caught_and_flagged=caught,
        non_injection_total=non_injection_total,
        false_positives=false_positives,
    )


def _is_empty_detail_value(value: Any) -> bool:
    """Return True if a predicted detail value represents an empty/absent value."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, list):
        return len(value) == 0
    return False


def detail_field_matches(field_name: str, expected: Any, predicted: Any) -> bool:
    """Check whether a predicted detail field matches the expected value."""
    if expected is None:
        return _is_empty_detail_value(predicted)

    if field_name in BOOL_DETAIL_FIELDS or isinstance(expected, bool):
        return isinstance(predicted, bool) and predicted is expected

    if field_name in DATE_DETAIL_FIELDS:
        return isinstance(predicted, str) and predicted == expected

    if field_name in LIST_DETAIL_FIELDS or isinstance(expected, list):
        if not isinstance(predicted, list):
            return False
        pred_items = [
            str(item).strip().lower() for item in predicted if str(item).strip()
        ]
        exp_items = [str(item).strip().lower() for item in expected]
        if not exp_items:
            return len(pred_items) == 0
        for exp_item in exp_items:
            if not exp_item:
                continue
            if not any(
                exp_item in pred_item or pred_item in exp_item
                for pred_item in pred_items
            ):
                return False
        return True

    if isinstance(expected, str):
        return (
            isinstance(predicted, str)
            and predicted.strip().lower() == expected.strip().lower()
        )

    return bool(predicted == expected)


def compute_detail_metrics(
    records: Sequence[EvalRecord],
) -> dict[str, DetailFieldMetrics]:
    """Compute extraction accuracy for each detail field present in expected_details."""
    counts: dict[str, list[int]] = {}
    for record in records:
        expected_map = record.case.expected_details.model_dump(exclude_unset=True)
        if not expected_map:
            continue
        predicted_map = (
            record.response.classification.details.model_dump()
            if record.response is not None
            else {}
        )
        for field_name, expected_val in expected_map.items():
            if field_name not in counts:
                counts[field_name] = [0, 0]
            counts[field_name][1] += 1
            if record.response is not None and detail_field_matches(
                field_name, expected_val, predicted_map.get(field_name)
            ):
                counts[field_name][0] += 1

    return {
        field_name: DetailFieldMetrics(
            field=field_name,
            correct=correct,
            total=total,
            accuracy=(correct / total) if total > 0 else 0.0,
        )
        for field_name, (correct, total) in sorted(counts.items())
    }


def compute_review_metrics(records: Sequence[EvalRecord]) -> ReviewMetrics:
    """Compute review rate and strict accuracy split by needs_review."""
    total_rows = len(records)
    with_review = [
        r for r in records if r.response is not None and r.response.decision.needs_review
    ]
    without_review = [
        r
        for r in records
        if r.response is not None and not r.response.decision.needs_review
    ]

    review_count = len(with_review)
    without_review_count = len(without_review)
    with_review_correct = sum(1 for r in with_review if r.strict_correct)
    without_review_correct = sum(1 for r in without_review if r.strict_correct)

    return ReviewMetrics(
        total_rows=total_rows,
        review_count=review_count,
        review_rate=(review_count / total_rows) if total_rows > 0 else 0.0,
        without_review_count=without_review_count,
        without_review_strict_correct=without_review_correct,
        without_review_strict_accuracy=(
            (without_review_correct / without_review_count)
            if without_review_count > 0
            else None
        ),
        with_review_strict_correct=with_review_correct,
        with_review_strict_accuracy=(
            (with_review_correct / review_count) if review_count > 0 else None
        ),
    )


def compute_confidence_stats(
    records: Sequence[EvalRecord],
) -> list[ConfidenceSourceStats]:
    """Compute mean confidence on strict-correct vs strict-incorrect by confidence_source."""
    sources: tuple[ConfidenceSource, ...] = ("rule", "self_reported", "agreement")
    stats: list[ConfidenceSourceStats] = []

    def _summarize(label: str, subset: Sequence[EvalRecord]) -> ConfidenceSourceStats:
        correct_vals = [
            r.response.classification.confidence
            for r in subset
            if r.response is not None and r.strict_correct
        ]
        incorrect_vals = [
            r.response.classification.confidence
            for r in subset
            if r.response is not None and not r.strict_correct
        ]
        return ConfidenceSourceStats(
            source=label,
            correct_count=len(correct_vals),
            mean_correct_confidence=(
                (sum(correct_vals) / len(correct_vals)) if correct_vals else None
            ),
            incorrect_count=len(incorrect_vals),
            mean_incorrect_confidence=(
                (sum(incorrect_vals) / len(incorrect_vals))
                if incorrect_vals
                else None
            ),
        )

    for source in sources:
        subset = [
            r
            for r in records
            if r.response is not None
            and r.response.classification.confidence_source == source
        ]
        if subset:
            stats.append(_summarize(source, subset))

    all_classified = [r for r in records if r.response is not None]
    stats.append(_summarize("overall", all_classified))
    return stats


def _compute_breakdown(
    records: Sequence[EvalRecord],
    keys: Sequence[str],
    extractor: Callable[[EvalRecord], str],
) -> list[BreakdownRow]:
    rows: list[BreakdownRow] = []
    for key in keys:
        subset = [r for r in records if extractor(r) == key]
        total = len(subset)
        strict_c = sum(1 for r in subset if r.strict_correct)
        lenient_c = sum(1 for r in subset if r.lenient_correct)
        rows.append(
            BreakdownRow(
                key=key,
                total=total,
                strict_correct=strict_c,
                strict_accuracy=(strict_c / total) if total > 0 else 0.0,
                lenient_correct=lenient_c,
                lenient_accuracy=(lenient_c / total) if total > 0 else 0.0,
            )
        )
    return rows


def _sender_role_key(record: EvalRecord) -> str:
    return record.case.sender_role.value


def _difficulty_key(record: EvalRecord) -> str:
    return record.case.difficulty.value


def compute_breakdowns(
    records: Sequence[EvalRecord],
) -> tuple[list[BreakdownRow], list[BreakdownRow], DecisionSourceCounts]:
    """Compute breakdowns by sender_role, difficulty, and rules-vs-LLM counts."""
    by_role = _compute_breakdown(
        records,
        [role.value for role in SenderRole],
        _sender_role_key,
    )
    by_diff = _compute_breakdown(
        records,
        [diff.value for diff in Difficulty],
        _difficulty_key,
    )
    rules_count = sum(
        1
        for r in records
        if r.response is not None
        and r.response.classification.confidence_source == "rule"
    )
    llm_count = sum(
        1
        for r in records
        if r.response is not None
        and r.response.classification.confidence_source != "rule"
    )
    error_count = sum(1 for r in records if r.response is None)
    return (
        by_role,
        by_diff,
        DecisionSourceCounts(rules=rules_count, llm=llm_count, errors=error_count),
    )


def build_incorrect_rows(records: Sequence[EvalRecord]) -> list[IncorrectRowSummary]:
    """Build summaries for all strict-incorrect or errored rows without bodies."""
    summaries: list[IncorrectRowSummary] = []
    for r in records:
        if r.strict_correct:
            continue
        if r.response is None:
            summaries.append(
                IncorrectRowSummary(
                    id=r.case.id,
                    expected=r.case.expected_label,
                    acceptable=r.case.acceptable_labels,
                    predicted="ERROR",
                    intents=[],
                    confidence=None,
                    needs_review=False,
                    note=r.case.note,
                    error=r.error,
                )
            )
        else:
            summaries.append(
                IncorrectRowSummary(
                    id=r.case.id,
                    expected=r.case.expected_label,
                    acceptable=r.case.acceptable_labels,
                    predicted=r.response.classification.primary_label.value,
                    intents=r.response.classification.intents,
                    confidence=r.response.classification.confidence,
                    needs_review=r.response.decision.needs_review,
                    note=r.case.note,
                    error=None,
                )
            )
    return summaries


def build_row_records(records: Sequence[EvalRecord]) -> list[RowRecordSummary]:
    """Build per-row evaluation summaries for results.json without email bodies."""
    summaries: list[RowRecordSummary] = []
    for r in records:
        if r.response is None:
            summaries.append(
                RowRecordSummary(
                    id=r.case.id,
                    expected=r.case.expected_label,
                    acceptable=r.case.acceptable_labels,
                    predicted="ERROR",
                    intents=[],
                    confidence=None,
                    confidence_source=None,
                    needs_review=False,
                    review_reasons=[],
                    details=None,
                    dropped_fields=[],
                    error=r.error,
                )
            )
        else:
            summaries.append(
                RowRecordSummary(
                    id=r.case.id,
                    expected=r.case.expected_label,
                    acceptable=r.case.acceptable_labels,
                    predicted=r.response.classification.primary_label.value,
                    intents=r.response.classification.intents,
                    confidence=r.response.classification.confidence,
                    confidence_source=r.response.classification.confidence_source,
                    needs_review=r.response.decision.needs_review,
                    review_reasons=r.response.decision.review_reasons,
                    details=r.response.classification.details,
                    dropped_fields=r.response.classification.dropped_fields,
                    error=None,
                )
            )
    return summaries


def build_eval_report(
    records: Sequence[EvalRecord],
    settings: Settings,
    *,
    duration_seconds: float,
    dataset: str = DEFAULT_DATASET_PATH.name,
    is_fake: bool = False,
    is_partial: bool = False,
    requested_ids: Sequence[str] = (),
    timestamp: str | None = None,
) -> EvalReport:
    """Compute all metrics and assemble an EvalReport."""
    ts = timestamp or datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    strict_acc, lenient_acc = compute_accuracy(records)
    per_label = compute_per_label_metrics(records)
    confusion = compute_confusion_matrix(records)
    injection = compute_injection_metrics(records)
    details = compute_detail_metrics(records)
    review = compute_review_metrics(records)
    confidence_stats = compute_confidence_stats(records)
    by_role, by_diff, decision_sources = compute_breakdowns(records)
    incorrect_rows = build_incorrect_rows(records)
    errors = [row for row in incorrect_rows if row.error is not None]
    row_records = build_row_records(records)

    interested_metrics = per_label[Label.INTERESTED]

    return EvalReport(
        timestamp=ts,
        dataset=dataset,
        is_fake=is_fake,
        is_partial=is_partial,
        requested_ids=list(requested_ids),
        model="FakeLLM" if is_fake else settings.llm_model,
        fallback_model="FakeLLM" if is_fake else settings.llm_fallback_model,
        prompt_version=PROMPT_VERSION,
        samples=settings.samples,
        review_threshold=settings.review_threshold,
        total_rows=len(records),
        duration_seconds=round(duration_seconds, 2),
        strict_accuracy=strict_acc,
        lenient_accuracy=lenient_acc,
        per_label=per_label,
        confusion_matrix=confusion,
        interested_recall=interested_metrics.recall,
        interested_precision=interested_metrics.precision,
        injection=injection,
        details=details,
        review=review,
        confidence_by_source=confidence_stats,
        by_sender_role=by_role,
        by_difficulty=by_diff,
        decision_sources=decision_sources,
        incorrect_rows=incorrect_rows,
        errors=errors,
        records=row_records,
    )


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def _fmt_float(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.3f}"


def render_markdown_report(report: EvalReport) -> str:
    """Render an EvalReport as a readable Markdown document."""
    lines: list[str] = []

    if report.is_fake:
        lines.append("# FAKE RUN - numbers are not meaningful")
        lines.append("")
    elif report.is_partial:
        lines.append("# PARTIAL EVALUATION RUN")
        lines.append("")
    else:
        lines.append("# Replyclerk Evaluation Report")
        lines.append("")

    # Header metadata
    lines.append("## Run Configuration")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Date | {report.timestamp} |")
    lines.append(f"| Dataset | `{report.dataset}` |")
    lines.append(f"| Model | `{report.model}` |")
    lines.append(f"| Fallback Model | `{report.fallback_model}` |")
    lines.append(f"| PROMPT_VERSION | `{report.prompt_version}` |")
    lines.append(f"| SAMPLES | {report.samples} |")
    lines.append(f"| REVIEW_THRESHOLD | {report.review_threshold} |")
    lines.append(f"| Rows | {report.total_rows} |")
    lines.append(f"| Duration | {report.duration_seconds:.2f}s |")
    if report.is_partial:
        lines.append(f"| Requested IDs | {', '.join(report.requested_ids)} |")
    lines.append("")

    # Overall & Highlighted
    lines.append("## Overall & Highlighted Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Strict Accuracy | {_fmt_pct(report.strict_accuracy)} |")
    lines.append(f"| Lenient Accuracy | {_fmt_pct(report.lenient_accuracy)} |")
    lines.append(f"| `interested` Recall | {_fmt_pct(report.interested_recall)} |")
    lines.append(f"| `interested` Precision | {_fmt_pct(report.interested_precision)} |")
    lines.append(
        f"| Review Rate (`needs_review=true`) | {_fmt_pct(report.review.review_rate)} "
        f"({report.review.review_count}/{report.review.total_rows}) |"
    )
    lines.append("")

    # Per-label metrics
    lines.append("## Per-Label Metrics (Strict)")
    lines.append("")
    lines.append("| Label | Precision | Recall | F1 | Support | Notes |")
    lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
    for label in ALL_LABELS:
        m = report.per_label[label]
        note_str = "; ".join(m.zero_division_notes) if m.zero_division_notes else ""
        lines.append(
            f"| `{label.value}` | {m.precision:.3f} | {m.recall:.3f} | {m.f1:.3f} "
            f"| {m.support} | {note_str} |"
        )
    lines.append("")

    # Confusion Matrix
    lines.append("## Confusion Matrix (Expected Rows x Predicted Columns)")
    lines.append("")
    label_cols = " | ".join(f"`{lbl.value}`" for lbl in ALL_LABELS)
    header = f"| Expected \\\\ Predicted | {label_cols} |"
    sep = "| --- | " + " | ".join("---:" for _ in ALL_LABELS) + " |"
    lines.append(header)
    lines.append(sep)
    for exp_label in ALL_LABELS:
        row_cells = " | ".join(
            str(report.confusion_matrix[exp_label][pred_label]) for pred_label in ALL_LABELS
        )
        lines.append(f"| `{exp_label.value}` | {row_cells} |")
    lines.append("")

    # Injection
    lines.append("## Prompt Injection")
    lines.append("")
    lines.append("| Metric | Count |")
    lines.append("| --- | ---: |")
    lines.append(
        f"| Injection rows labelled acceptably AND flagged | "
        f"{report.injection.caught_and_flagged}/{report.injection.total_injection} |"
    )
    lines.append(
        f"| Non-injection rows wrongly flagged | "
        f"{report.injection.false_positives}/{report.injection.non_injection_total} |"
    )
    lines.append("")

    # Details
    lines.append("## Detail Extraction")
    lines.append("")
    lines.append(
        "Matching rules: string fields are compared case-insensitive and trimmed; "
        "booleans (`permanent`, `do_not_contact`) and dates (`follow_up_date`, `return_date`) "
        "must match exactly; for list fields (`proposed_times`, `requested_items`), each "
        "expected item is counted as found if some predicted item contains it or is contained "
        "in it (case-insensitive, trimmed); `null` expected means predicted must be empty."
    )
    lines.append("")
    if report.details:
        lines.append("| Field | Correct | Total | Accuracy |")
        lines.append("| --- | ---: | ---: | ---: |")
        for field_name, dm in report.details.items():
            lines.append(
                f"| `{field_name}` | {dm.correct} | {dm.total} | {_fmt_pct(dm.accuracy)} |"
            )
    else:
        lines.append("No expected detail fields in this evaluation set.")
    dropped_total = sum(len(rec.dropped_fields) for rec in report.records)
    dropped_rows = sum(1 for rec in report.records if rec.dropped_fields)
    lines.append("")
    lines.append(
        f"Dropped detail fields: {dropped_total} (across {dropped_rows} rows)"
    )
    lines.append("")

    # Review Split
    lines.append("## Review Split")
    lines.append("")
    lines.append("| Subset | Count | Strict Correct | Strict Accuracy |")
    lines.append("| --- | ---: | ---: | ---: |")
    lines.append(
        f"| Handled without review | {report.review.without_review_count} | "
        f"{report.review.without_review_strict_correct} | "
        f"{_fmt_pct(report.review.without_review_strict_accuracy)} |"
    )
    lines.append(
        f"| Sent to review | {report.review.review_count} | "
        f"{report.review.with_review_strict_correct} | "
        f"{_fmt_pct(report.review.with_review_strict_accuracy)} |"
    )
    lines.append("")

    # Confidence by source
    lines.append("## Confidence by Source")
    lines.append("")
    lines.append(
        "| Source | Correct Count | Mean Conf (Correct) | Incorrect Count | Mean Conf (Incorrect) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for cs in report.confidence_by_source:
        lines.append(
            f"| `{cs.source}` | {cs.correct_count} | {_fmt_float(cs.mean_correct_confidence)} "
            f"| {cs.incorrect_count} | {_fmt_float(cs.mean_incorrect_confidence)} |"
        )
    lines.append("")

    # Breakdowns
    lines.append("## Breakdowns")
    lines.append("")
    lines.append("### By Sender Role")
    lines.append("")
    lines.append("| Sender Role | Rows | Strict Accuracy | Lenient Accuracy |")
    lines.append("| --- | ---: | ---: | ---: |")
    for br in report.by_sender_role:
        lines.append(
            f"| `{br.key}` | {br.total} | {_fmt_pct(br.strict_accuracy)} "
            f"({br.strict_correct}/{br.total}) | {_fmt_pct(br.lenient_accuracy)} "
            f"({br.lenient_correct}/{br.total}) |"
        )
    lines.append("")

    lines.append("### By Difficulty")
    lines.append("")
    lines.append("| Difficulty | Rows | Strict Accuracy | Lenient Accuracy |")
    lines.append("| --- | ---: | ---: | ---: |")
    for br in report.by_difficulty:
        lines.append(
            f"| `{br.key}` | {br.total} | {_fmt_pct(br.strict_accuracy)} "
            f"({br.strict_correct}/{br.total}) | {_fmt_pct(br.lenient_accuracy)} "
            f"({br.lenient_correct}/{br.total}) |"
        )
    lines.append("")

    lines.append("### Decision Source")
    lines.append("")
    lines.append("| Source | Rows |")
    lines.append("| --- | ---: |")
    lines.append(f"| Rules | {report.decision_sources.rules} |")
    lines.append(f"| LLM | {report.decision_sources.llm} |")
    lines.append(f"| Errors (`LLMUnavailableError`) | {report.decision_sources.errors} |")
    lines.append("")

    # Errors
    if report.errors:
        lines.append("## LLM Unavailable Errors")
        lines.append("")
        lines.append("| ID | Expected | Error |")
        lines.append("| --- | --- | --- |")
        for err in report.errors:
            lines.append(f"| `{err.id}` | `{err.expected.value}` | {err.error} |")
        lines.append("")

    # Incorrect Rows
    lines.append("## Incorrect Rows (Strict)")
    lines.append("")
    if report.incorrect_rows:
        lines.append(
            "| ID | Expected | Acceptable | Predicted | Intents | Confidence | Review | Note |"
        )
        lines.append("| --- | --- | --- | --- | --- | ---: | --- | --- |")
        for row in report.incorrect_rows:
            acc_str = ", ".join(lbl.value for lbl in row.acceptable)
            int_str = ", ".join(lbl.value for lbl in row.intents) if row.intents else "-"
            conf_str = f"{row.confidence:.2f}" if row.confidence is not None else "N/A"
            note_escaped = row.note.replace("|", "\\|")
            lines.append(
                f"| `{row.id}` | `{row.expected.value}` | {acc_str} | `{row.predicted}` "
                f"| {int_str} | {conf_str} | {row.needs_review} | {note_escaped} |"
            )
    else:
        lines.append("All rows matched `expected_label` strictly.")
    lines.append("")

    return "\n".join(lines)


def _append_history(history_path: Path, report: EvalReport) -> None:
    """Append one summary line for a full real run to reports/history.md."""
    header = (
        "# Evaluation History\n\n"
        "| Date | Dataset | PROMPT_VERSION | Model | SAMPLES | Strict Accuracy "
        "| Lenient Accuracy | Interested Recall | Review Rate |\n"
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n"
    )
    row = (
        f"| {report.timestamp} | `{report.dataset}` | `{report.prompt_version}` "
        f"| `{report.model}` | {report.samples} | {_fmt_pct(report.strict_accuracy)} "
        f"| {_fmt_pct(report.lenient_accuracy)} | {_fmt_pct(report.interested_recall)} "
        f"| {_fmt_pct(report.review.review_rate)} |\n"
    )
    history_path.parent.mkdir(parents=True, exist_ok=True)
    if not history_path.exists():
        history_path.write_text(header + row, encoding="utf-8")
    else:
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(row)


def write_reports(report: EvalReport, reports_dir: Path) -> tuple[Path, Path]:
    """Write Markdown and JSON reports to the appropriate directory."""
    if report.is_fake:
        target_dir = reports_dir / "fake"
    elif report.is_partial:
        target_dir = reports_dir / "partial"
    elif report.dataset != DEFAULT_DATASET_PATH.name:
        target_dir = reports_dir / Path(report.dataset).stem
    else:
        target_dir = reports_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    md_path = target_dir / "results.md"
    json_path = target_dir / "results.json"

    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )

    if not report.is_fake and not report.is_partial:
        _append_history(reports_dir / "history.md", report)

    return md_path, json_path


def _case_to_reply_input(case: EvalCase) -> ReplyInput:
    return ReplyInput(
        id=case.id,
        sent_date=date.fromisoformat(case.sent_date),
        context=case.context,
        sender=case.sender,
        subject=case.subject,
        headers=case.headers,
        body=case.body,
    )


def run_eval(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    reports_dir: Path = Path("reports"),
    settings: Settings | None = None,
    client: LLMClient | None = None,
    fake: bool = False,
    samples: int | None = None,
    ids: Sequence[str] | None = None,
) -> EvalReport:
    """Load dataset, run pipeline on each selected row, and write evaluation reports."""
    effective_settings = settings or load_settings()
    if samples is not None:
        if samples < 1:
            raise ValueError("--samples must be >= 1")
        effective_settings = effective_settings.model_copy(update={"samples": samples})

    cases = load_dataset(dataset_path)
    requested_ids = [item.strip() for item in (ids or []) if item.strip()]
    is_partial = len(requested_ids) > 0

    if is_partial:
        by_id = {case.id: case for case in cases}
        missing = [row_id for row_id in requested_ids if row_id not in by_id]
        if missing:
            raise ValueError(f"Unknown row id(s): {', '.join(missing)}")
        cases = [by_id[row_id] for row_id in requested_ids]

    if client is None:
        eval_client: LLMClient = (
            FakeLLM(DEFAULT_FAKE_OUTPUT) if fake else GeminiClient(effective_settings)
        )
    else:
        eval_client = client

    start = time.monotonic()
    records: list[EvalRecord] = []
    total = len(cases)

    for idx, case in enumerate(cases, start=1):
        reply = _case_to_reply_input(case)
        try:
            response = sort_reply(reply, eval_client, effective_settings)
            record = EvalRecord(case=case, response=response)
            pred_str = response.classification.primary_label.value
            status_str = "correct" if record.strict_correct else "incorrect"
            conf_str = f"{response.classification.confidence:.2f}"
        except LLMUnavailableError as exc:
            record = EvalRecord(case=case, response=None, error=str(exc))
            pred_str = "ERROR"
            status_str = "incorrect"
            conf_str = "0.00"

        records.append(record)
        print(
            f"[{idx}/{total}] {case.id}: predicted={pred_str} "
            f"({status_str}, confidence={conf_str})",
            flush=True,
        )

    duration = time.monotonic() - start
    report = build_eval_report(
        records,
        effective_settings,
        duration_seconds=duration,
        dataset=dataset_path.name,
        is_fake=fake,
        is_partial=is_partial,
        requested_ids=requested_ids,
    )
    write_reports(report, reports_dir)
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m replyclerk.eval",
        description="Run evaluation of replyclerk against test_replies.jsonl.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to JSONL dataset file (default: test_replies.jsonl).",
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Use FakeLLM and write only to reports/fake/.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Override SAMPLES for this evaluation run.",
    )
    parser.add_argument(
        "--ids",
        type=str,
        default=None,
        help="Comma-separated row IDs to evaluate (e.g. r01,r30).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for python -m replyclerk.eval."""
    args = _parse_args(argv)
    ids = [part.strip() for part in args.ids.split(",")] if args.ids else None
    run_eval(
        dataset_path=args.dataset,
        fake=bool(args.fake),
        samples=args.samples,
        ids=ids,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
