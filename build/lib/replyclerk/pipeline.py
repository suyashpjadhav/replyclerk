"""End-to-end reply sorting pipeline combining classification and action decision."""

from __future__ import annotations

from replyclerk.actions import decide
from replyclerk.classifier import classify
from replyclerk.config import Settings
from replyclerk.llm import LLMClient
from replyclerk.logging_utils import StructuredLogger
from replyclerk.schemas import ReplyInput, SortResponse


def sort_reply(
    reply: ReplyInput,
    client: LLMClient,
    settings: Settings,
    *,
    logger: StructuredLogger | None = None,
) -> SortResponse:
    """Classify a reply and derive its deterministic suggested decision."""
    classification = classify(reply, client, settings, logger=logger)
    decision = decide(classification, settings)
    return SortResponse(classification=classification, decision=decision)
