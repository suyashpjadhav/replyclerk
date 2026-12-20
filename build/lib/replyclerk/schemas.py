"""Pydantic v2 schemas for reply classification, decisions, and test cases."""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ConfidenceSource = Literal["rule", "self_reported", "agreement"]


class Label(StrEnum):
    """The seven reply classification labels."""

    INTERESTED = "interested"
    INFO_REQUEST = "info_request"
    REFERRAL = "referral"
    NOT_NOW = "not_now"
    REJECTION = "rejection"
    AWAITING_REPLY = "awaiting_reply"
    BOUNCE = "bounce"


class SenderRole(StrEnum):
    """Sender role metadata used only for evaluation breakdowns."""

    FOUNDER = "founder"
    HR = "hr"
    RECRUITER = "recruiter"
    SYSTEM = "system"


class Difficulty(StrEnum):
    """Test case difficulty rating."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Action(StrEnum):
    """Deterministic suggested actions for a classified reply."""

    NOTIFY_USER_NOW = "notify_user_now"
    ASK_USER_FOR_ITEMS = "ask_user_for_items"
    DRAFT_REFERRAL_FOR_APPROVAL = "draft_referral_for_approval"
    SHOW_APPLICATION_LINK = "show_application_link"
    EXPECT_NEW_CONTACT = "expect_new_contact"
    SUGGEST_REMINDER = "suggest_reminder"
    CLOSE_THREAD = "close_thread"
    KEEP_WAITING = "keep_waiting"
    TRY_BACKUP_CONTACT = "try_backup_contact"
    BLOCK_CONTACT = "block_contact"
    ROUTE_TO_USER = "route_to_user"


class ReplyInput(BaseModel):
    """Input payload representing an incoming reply to classify."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    id: str | None = None
    sent_date: date | None = None
    context: str = ""
    sender: str = Field(default="", alias="from")
    subject: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    body: str


class ExtractedDetails(BaseModel):
    """Structured details extracted from a reply."""

    proposed_times: list[str] | None = None
    scheduling_link: str | None = None
    requested_items: list[str] | None = None
    referral_name: str | None = None
    referral_email: str | None = None
    channel_url: str | None = None
    follow_up_date: str | None = None
    return_date: str | None = None
    alternate_contact: str | None = None
    permanent: bool | None = None
    do_not_contact: bool | None = None
    offered_role: str | None = None

    @field_validator("follow_up_date")
    @classmethod
    def _validate_follow_up_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not re.fullmatch(r"\d{4}-\d{2}(?:-\d{2})?", value):
            raise ValueError("follow_up_date must be YYYY-MM or YYYY-MM-DD")
        iso_check = value if len(value) == 10 else f"{value}-01"
        date.fromisoformat(iso_check)
        return value

    @field_validator("return_date")
    @classmethod
    def _validate_return_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError("return_date must be YYYY-MM-DD")
        date.fromisoformat(value)
        return value

    @field_validator("proposed_times")
    @classmethod
    def _validate_proposed_times(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        for item in value:
            if re.match(r"^\d{4}-\d{2}-\d{2}", item):
                if not re.fullmatch(
                    r"\d{4}-\d{2}-\d{2}(?: (?:[01]\d|2[0-3]):[0-5]\d"
                    r"(?: [A-Za-z0-9_/+:-]+)?)?",
                    item,
                ):
                    raise ValueError(
                        "proposed_times with a calendar date must be 'YYYY-MM-DD', "
                        "'YYYY-MM-DD HH:MM', or 'YYYY-MM-DD HH:MM TZ' (24-hour)"
                    )
                date.fromisoformat(item[:10])
            elif re.search(r"\b\d{4}/\d{2}/\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b", item):
                raise ValueError(
                    "proposed_times with a calendar date must use ISO format 'YYYY-MM-DD'"
                )
        return value


class LLMOutput(BaseModel):
    """Structured output returned by the LLM before Python post-processing."""

    intents: list[Label] = Field(min_length=1)
    language: str
    details: ExtractedDetails = Field(default_factory=ExtractedDetails)
    injection: bool = False
    asks_for_payment_or_credentials: bool = False
    dropped_fields: list[str] = Field(default_factory=list)
    reason: str = ""
    self_confidence: float = Field(ge=0.0, le=1.0)


class Classification(BaseModel):
    """Result of classifying a reply and extracting its details."""

    intents: list[Label]
    primary_label: Label
    language: str
    details: ExtractedDetails = Field(default_factory=ExtractedDetails)
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_source: ConfidenceSource
    injection: bool = False
    asks_for_payment_or_credentials: bool = False
    dropped_fields: list[str] = Field(default_factory=list)
    reason: str = ""


class RuleResult(BaseModel):
    """Result produced by the deterministic pre-LLM rules layer."""

    label: Label
    details: ExtractedDetails = Field(default_factory=ExtractedDetails)
    rule_name: str
    needs_detail_extraction: bool


class Decision(BaseModel):
    """Deterministic action decision derived from a classification."""

    action: Action
    needs_review: bool
    notes: list[str] = Field(default_factory=list)
    display_links: list[str] = Field(default_factory=list)
    review_reasons: list[str] = Field(default_factory=list)


class SortResponse(BaseModel):
    """Combined classification and deterministic decision returned by the sorter."""

    classification: Classification
    decision: Decision


class EvalCase(BaseModel):
    """Schema for a single row in test_replies.jsonl."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    id: str
    sent_date: str
    sender_role: SenderRole
    context: str
    sender: str = Field(alias="from")
    subject: str
    headers: dict[str, str] = Field(default_factory=dict)
    body: str
    expected_label: Label
    acceptable_labels: list[Label]
    expected_details: ExtractedDetails = Field(default_factory=ExtractedDetails)
    injection: bool = False
    difficulty: Difficulty
    note: str = ""

    @model_validator(mode="after")
    def _validate_expected_in_acceptable(self) -> EvalCase:
        if self.expected_label not in self.acceptable_labels:
            raise ValueError(
                f"expected_label '{self.expected_label}' must be in acceptable_labels"
            )
        return self
