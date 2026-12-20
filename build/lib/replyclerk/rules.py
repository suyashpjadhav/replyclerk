"""Deterministic pre-LLM rules layer for obvious bounces and auto-replies."""

from __future__ import annotations

from replyclerk.schemas import ExtractedDetails, Label, ReplyInput, RuleResult

DELIVERY_STATUS_CONTENT_TYPE = "report-type=delivery-status"

BOUNCE_SENDER_PREFIXES: tuple[str, ...] = (
    "mailer-daemon@",
    "postmaster@",
)

TEMPORARY_BOUNCE_KEYWORDS: tuple[str, ...] = (
    "temporary problem",
    "will retry",
    "delivery incomplete",
    "delayed",
)

AUTO_REPLY_EXCEPTION_KEYWORDS: tuple[str, ...] = (
    "no longer works",
    "no longer with",
    "left the company",
    "mailbox is not monitored",
    "not monitored",
    "unmonitored",
)


def _normalize_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return a copy of headers with lowercased names and trimmed values."""
    return {name.strip().lower(): value.strip() for name, value in headers.items()}


def _is_temporary_bounce(body: str) -> bool:
    """Return True if the bounce body indicates a temporary/retried failure."""
    lowered = body.lower()
    return any(keyword in lowered for keyword in TEMPORARY_BOUNCE_KEYWORDS)


def _has_auto_reply_header(headers: dict[str, str]) -> bool:
    """Return True if Auto-Submitted is 'auto-replied' (RFC 3834) or X-Autoreply is present."""
    auto_submitted = headers.get("auto-submitted")
    if auto_submitted is not None and auto_submitted.lower() == "auto-replied":
        return True
    return "x-autoreply" in headers


def _is_auto_reply_exception(body: str) -> bool:
    """Return True if an auto-reply indicates the person left or mailbox is unmonitored."""
    lowered = body.lower()
    return any(keyword in lowered for keyword in AUTO_REPLY_EXCEPTION_KEYWORDS)


def apply_rules(reply: ReplyInput) -> RuleResult | None:
    """Apply deterministic pre-LLM rules to a reply.

    Returns a RuleResult when a rule matches, or None when the reply should be
    sent to the LLM.
    """
    headers = _normalize_headers(reply.headers)
    content_type = headers.get("content-type", "").lower()
    sender = reply.sender.strip().lower()

    # 1. Bounce: delivery-status report or mailer-daemon / postmaster sender.
    is_delivery_status = DELIVERY_STATUS_CONTENT_TYPE in content_type
    is_bounce_sender = sender.startswith(BOUNCE_SENDER_PREFIXES)
    if is_delivery_status or is_bounce_sender:
        permanent = not _is_temporary_bounce(reply.body)
        rule_name = "bounce_delivery_status" if is_delivery_status else "bounce_sender"
        return RuleResult(
            label=Label.BOUNCE,
            details=ExtractedDetails(permanent=permanent),
            rule_name=rule_name,
            needs_detail_extraction=False,
        )

    # 2. Auto-reply exception: header present, but body says person left / unmonitored.
    if _has_auto_reply_header(headers):
        if _is_auto_reply_exception(reply.body):
            return None

        # 3. Awaiting reply: Auto-Submitted (!= "no") or X-Autoreply present.
        return RuleResult(
            label=Label.AWAITING_REPLY,
            details=ExtractedDetails(),
            rule_name="auto_reply_header",
            needs_detail_extraction=True,
        )

    # 4. Otherwise let the LLM classify.
    return None
