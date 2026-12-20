"""Deterministic action rules that map a Classification to a Decision."""

from __future__ import annotations

import re

from replyclerk.config import Settings
from replyclerk.schemas import Action, Classification, Decision, ExtractedDetails, Label


def _parse_target_roles(target_roles: str) -> list[str]:
    """Parse comma-separated target role keywords into a stripped list."""
    return [kw.strip() for kw in target_roles.split(",") if kw.strip()]


def _role_matches(offered_role: str, keywords: list[str]) -> bool:
    """Return True if every word in some keyword is a prefix of a word in offered_role."""
    offered_words = re.findall(r"[a-z0-9]+", offered_role.lower())
    if not offered_words:
        return False
    for keyword in keywords:
        kw_words = re.findall(r"[a-z0-9]+", keyword.lower())
        if kw_words and all(
            any(offered_word.startswith(kw_word) for offered_word in offered_words)
            for kw_word in kw_words
        ):
            return True
    return False


def _collect_display_links(details: ExtractedDetails) -> list[str]:
    """Collect URLs from extracted details for the user to inspect manually."""
    links: list[str] = []
    if details.scheduling_link:
        links.append(details.scheduling_link)
    if details.channel_url and details.channel_url not in links:
        links.append(details.channel_url)
    return links


def _map_normal_action(
    primary_label: Label, details: ExtractedDetails
) -> tuple[Action, list[str]]:
    """Map primary_label and extracted details to an Action and informational notes."""
    notes: list[str] = []

    if primary_label is Label.INTERESTED:
        if details.proposed_times:
            notes.append(f"Proposed times: {', '.join(details.proposed_times)}")
        if details.scheduling_link:
            notes.append(f"Scheduling link: {details.scheduling_link}")
        return Action.NOTIFY_USER_NOW, notes

    if primary_label is Label.INFO_REQUEST:
        if details.requested_items:
            notes.append(f"Requested items: {', '.join(details.requested_items)}")
        return Action.ASK_USER_FOR_ITEMS, notes

    if primary_label is Label.REFERRAL:
        if details.referral_name or details.referral_email:
            parts = [p for p in (details.referral_name, details.referral_email) if p]
            notes.append(f"Referral: {' '.join(parts)}")
            return Action.DRAFT_REFERRAL_FOR_APPROVAL, notes
        if details.channel_url:
            notes.append(f"Application link: {details.channel_url}")
            return Action.SHOW_APPLICATION_LINK, notes
        return Action.EXPECT_NEW_CONTACT, notes

    if primary_label is Label.NOT_NOW:
        follow_up = details.follow_up_date or "no date given"
        notes.append(f"Follow-up date: {follow_up}")
        return Action.SUGGEST_REMINDER, notes

    if primary_label is Label.REJECTION:
        return Action.CLOSE_THREAD, notes

    if primary_label is Label.AWAITING_REPLY:
        if details.return_date:
            notes.append(f"Return date: {details.return_date}")
        if details.alternate_contact:
            notes.append(f"Alternate contact: {details.alternate_contact}")
        return Action.KEEP_WAITING, notes

    # Label.BOUNCE
    if details.permanent is True:
        if details.alternate_contact:
            notes.append(f"Alternate contact: {details.alternate_contact}")
        return Action.TRY_BACKUP_CONTACT, notes

    notes.append("Delivery is being retried.")
    return Action.KEEP_WAITING, notes


def decide(classification: Classification, settings: Settings) -> Decision:
    """Derive a deterministic suggested Decision from a Classification and Settings."""
    details = classification.details
    needs_review = False
    review_reasons: list[str] = []
    notes: list[str] = []

    # 1. Overrides (checked first; they replace the normal action)
    if details.do_not_contact is True:
        action = Action.BLOCK_CONTACT
        notes.append(
            "Sender asked not to be contacted; all further emails to them are blocked."
        )
    elif classification.language.strip().lower() != "en":
        action = Action.ROUTE_TO_USER
        needs_review = True
        review_reasons.append("unsupported language")
    else:
        # 2. Normal mapping by primary_label
        action, label_notes = _map_normal_action(classification.primary_label, details)
        notes.extend(label_notes)

    # 3. Flags (add to the Decision without removing the action)
    if classification.confidence < settings.review_threshold:
        needs_review = True
        review_reasons.append("low confidence")

    if classification.injection:
        needs_review = True
        review_reasons.append("reply contains instructions aimed at an AI")

    if classification.asks_for_payment_or_credentials:
        needs_review = True
        review_reasons.append("asks for payment or sensitive information")
        notes.append(
            "Possible scam: do not pay or share details before verifying the sender."
        )

    if classification.dropped_fields:
        notes.append(
            f"detail extraction failed: {', '.join(classification.dropped_fields)}"
        )

    target_keywords = _parse_target_roles(settings.target_roles)
    if (
        details.offered_role
        and details.offered_role.strip()
        and target_keywords
        and not _role_matches(details.offered_role, target_keywords)
    ):
        needs_review = True
        review_reasons.append("role mismatch")
        notes.append(f"Offered role: {details.offered_role}")

    # 4. Collect display links without fetching them
    display_links = _collect_display_links(details)

    return Decision(
        action=action,
        needs_review=needs_review,
        notes=notes,
        display_links=display_links,
        review_reasons=review_reasons,
    )
