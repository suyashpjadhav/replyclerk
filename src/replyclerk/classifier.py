"""Reply classifier combining deterministic rules and LLM classification."""

from __future__ import annotations

import time
from collections import Counter

from replyclerk.config import Settings
from replyclerk.llm import (
    CLASSIFICATION_SYSTEM_INSTRUCTION,
    DETAILS_SYSTEM_INSTRUCTION,
    PROMPT_VERSION,
    LLMClient,
    build_classification_prompt,
    build_details_prompt,
)
from replyclerk.logging_utils import StructuredLogger, get_structured_logger
from replyclerk.rules import apply_rules
from replyclerk.schemas import (
    Classification,
    ExtractedDetails,
    Label,
    LLMOutput,
    ReplyInput,
)

LABEL_PRECEDENCE: tuple[Label, ...] = (
    Label.BOUNCE,
    Label.AWAITING_REPLY,
    Label.INTERESTED,
    Label.INFO_REQUEST,
    Label.REFERRAL,
    Label.NOT_NOW,
    Label.REJECTION,
)

_PRECEDENCE_RANK: dict[Label, int] = {
    label: idx for idx, label in enumerate(LABEL_PRECEDENCE)
}


def pick_primary_label(intents: list[Label]) -> Label:
    """Pick the single primary label from intents using LABEL_PRECEDENCE."""
    if not intents:
        raise ValueError("intents must contain at least one label")
    return min(intents, key=lambda label: _PRECEDENCE_RANK[label])


def _merge_details(
    rule_details: ExtractedDetails, llm_details: ExtractedDetails
) -> ExtractedDetails:
    """Merge rule-extracted details with LLM-extracted details, preferring rule values."""
    merged = llm_details.model_dump()
    for field_name, value in rule_details.model_dump().items():
        if value is not None:
            merged[field_name] = value
    return ExtractedDetails.model_validate(merged)


def _select_majority_label(primary_labels: list[Label]) -> Label:
    """Pick the most common primary label, breaking ties by LABEL_PRECEDENCE."""
    counts = Counter(primary_labels)
    return min(
        counts.keys(),
        key=lambda label: (-counts[label], _PRECEDENCE_RANK[label]),
    )


def _resolve_model_name(client: LLMClient, settings: Settings) -> str | None:
    """Return the model name used by the client if available."""
    last_model = getattr(client, "last_model_used", None)
    if isinstance(last_model, str):
        return last_model
    return settings.llm_model


def classify(
    reply: ReplyInput,
    client: LLMClient,
    settings: Settings,
    *,
    logger: StructuredLogger | None = None,
) -> Classification:
    """Classify a reply using deterministic rules first, then LLM sampling."""
    start = time.monotonic()
    log = logger or get_structured_logger()

    rule_result = apply_rules(reply)
    if rule_result is not None:
        if not rule_result.needs_detail_extraction:
            classification = Classification(
                intents=[rule_result.label],
                primary_label=rule_result.label,
                language="en",
                details=rule_result.details,
                confidence=1.0,
                confidence_source="rule",
                injection=False,
                reason=f"Matched rule: {rule_result.rule_name}",
            )
            model_used: str | None = None
        else:
            details_prompt = build_details_prompt(reply, rule_result.label)
            llm_out = client.generate(
                details_prompt,
                system_instruction=DETAILS_SYSTEM_INSTRUCTION,
                temperature=0.0,
                sample_index=0,
            )
            merged_details = _merge_details(rule_result.details, llm_out.details)
            classification = Classification(
                intents=[rule_result.label],
                primary_label=rule_result.label,
                language=llm_out.language,
                details=merged_details,
                confidence=1.0,
                confidence_source="rule",
                injection=llm_out.injection,
                asks_for_payment_or_credentials=llm_out.asks_for_payment_or_credentials,
                dropped_fields=llm_out.dropped_fields,
                reason=f"Matched rule: {rule_result.rule_name}",
            )
            model_used = _resolve_model_name(client, settings)

        duration_ms = round((time.monotonic() - start) * 1000.0, 2)
        log.log_event(
            "classification",
            reply_id=reply.id,
            primary_label=classification.primary_label.value,
            confidence=classification.confidence,
            confidence_source=classification.confidence_source,
            model=model_used,
            prompt_version=PROMPT_VERSION,
            rule_name=rule_result.rule_name,
            duration=duration_ms,
        )
        return classification

    prompt = build_classification_prompt(reply)
    temperature = 0.0 if settings.samples == 1 else 0.7
    samples: list[LLMOutput] = [
        client.generate(
            prompt,
            system_instruction=CLASSIFICATION_SYSTEM_INSTRUCTION,
            temperature=temperature,
            sample_index=idx,
        )
        for idx in range(settings.samples)
    ]

    sample_primaries = [pick_primary_label(sample.intents) for sample in samples]

    if settings.samples == 1:
        only = samples[0]
        classification = Classification(
            intents=only.intents,
            primary_label=sample_primaries[0],
            language=only.language,
            details=only.details,
            confidence=only.self_confidence,
            confidence_source="self_reported",
            injection=only.injection,
            asks_for_payment_or_credentials=only.asks_for_payment_or_credentials,
            dropped_fields=only.dropped_fields,
            reason=only.reason,
        )
    else:
        winning_label = _select_majority_label(sample_primaries)
        winning_count = sum(1 for label in sample_primaries if label == winning_label)
        first_matching_idx = sample_primaries.index(winning_label)
        first_matching = samples[first_matching_idx]
        classification = Classification(
            intents=first_matching.intents,
            primary_label=winning_label,
            language=first_matching.language,
            details=first_matching.details,
            confidence=winning_count / len(samples),
            confidence_source="agreement",
            injection=any(sample.injection for sample in samples),
            asks_for_payment_or_credentials=any(
                sample.asks_for_payment_or_credentials for sample in samples
            ),
            dropped_fields=first_matching.dropped_fields,
            reason=first_matching.reason,
        )

    duration_ms = round((time.monotonic() - start) * 1000.0, 2)
    log.log_event(
        "classification",
        reply_id=reply.id,
        primary_label=classification.primary_label.value,
        confidence=classification.confidence,
        confidence_source=classification.confidence_source,
        model=_resolve_model_name(client, settings),
        prompt_version=PROMPT_VERSION,
        rule_name=None,
        duration=duration_ms,
    )
    return classification
