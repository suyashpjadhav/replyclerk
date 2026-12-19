"""Structured logging utilities that strip sensitive reply fields."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

FORBIDDEN_LOG_FIELDS: frozenset[str] = frozenset({"body", "subject", "text", "details"})


def sanitize_log_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of fields with any forbidden reply content keys stripped."""
    sanitized: dict[str, Any] = {}
    for key, value in fields.items():
        if key.lower() in FORBIDDEN_LOG_FIELDS:
            continue
        if isinstance(value, Mapping):
            sanitized[key] = sanitize_log_fields(value)
        else:
            sanitized[key] = value
    return sanitized


class StructuredLogger:
    """Thin structured JSON logger that never emits body, subject, text, or details."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("replyclerk")

    def log_event(self, event: str, **fields: Any) -> str:
        """Sanitize fields, emit a JSON log line at INFO level, and return the payload."""
        payload: dict[str, Any] = {"event": event, **sanitize_log_fields(fields)}
        serialized = json.dumps(payload, default=str, sort_keys=True)
        self._logger.info(serialized)
        return serialized


def get_structured_logger(name: str = "replyclerk") -> StructuredLogger:
    """Return a StructuredLogger backed by the named standard library logger."""
    return StructuredLogger(logging.getLogger(name))
