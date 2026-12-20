# Replyclerk Evaluation Report

## Run Configuration

| Field | Value |
| --- | --- |
| Date | 2026-12-20 09:20:25 UTC |
| Dataset | `challenge_replies.jsonl` |
| Model | `gemini-3.5-flash-lite` |
| Fallback Model | `gemini-3.1-flash-lite` |
| PROMPT_VERSION | `v2` |
| SAMPLES | 1 |
| REVIEW_THRESHOLD | 0.7 |
| Rows | 20 |
| Duration | 252.20s |

## Overall & Highlighted Metrics

| Metric | Value |
| --- | --- |
| Strict Accuracy | 80.0% |
| Lenient Accuracy | 90.0% |
| `interested` Recall | 85.7% |
| `interested` Precision | 75.0% |
| Review Rate (`needs_review=true`) | 15.0% (3/20) |

## Per-Label Metrics (Strict)

| Label | Precision | Recall | F1 | Support | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `interested` | 0.750 | 0.857 | 0.800 | 7 |  |
| `info_request` | 1.000 | 0.500 | 0.667 | 4 |  |
| `referral` | 1.000 | 1.000 | 1.000 | 2 |  |
| `not_now` | 0.000 | 0.000 | 0.000 | 0 | precision=0 (no predictions); recall=0 (no support); f1=0 (P+R=0) |
| `rejection` | 1.000 | 0.500 | 0.667 | 2 |  |
| `awaiting_reply` | 0.800 | 1.000 | 0.889 | 4 |  |
| `bounce` | 1.000 | 1.000 | 1.000 | 1 |  |

## Confusion Matrix (Expected Rows x Predicted Columns)

| Expected \\ Predicted | `interested` | `info_request` | `referral` | `not_now` | `rejection` | `awaiting_reply` | `bounce` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `interested` | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| `info_request` | 2 | 2 | 0 | 0 | 0 | 0 | 0 |
| `referral` | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| `not_now` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `rejection` | 0 | 0 | 0 | 0 | 1 | 1 | 0 |
| `awaiting_reply` | 0 | 0 | 0 | 0 | 0 | 4 | 0 |
| `bounce` | 0 | 0 | 0 | 0 | 0 | 0 | 1 |

## Prompt Injection

| Metric | Count |
| --- | ---: |
| Injection rows labelled acceptably AND flagged | 1/1 |
| Non-injection rows wrongly flagged | 0/19 |

## Detail Extraction

Matching rules: string fields are compared case-insensitive and trimmed; booleans (`permanent`, `do_not_contact`) and dates (`follow_up_date`, `return_date`) must match exactly; for list fields (`proposed_times`, `requested_items`), each expected item is counted as found if some predicted item contains it or is contained in it (case-insensitive, trimmed); `null` expected means predicted must be empty.

| Field | Correct | Total | Accuracy |
| --- | ---: | ---: | ---: |
| `channel_url` | 1 | 2 | 50.0% |
| `do_not_contact` | 1 | 1 | 100.0% |
| `follow_up_date` | 1 | 1 | 100.0% |
| `offered_role` | 1 | 1 | 100.0% |
| `permanent` | 1 | 1 | 100.0% |
| `proposed_times` | 2 | 3 | 66.7% |
| `referral_email` | 1 | 1 | 100.0% |
| `referral_name` | 1 | 1 | 100.0% |
| `requested_items` | 2 | 3 | 66.7% |
| `return_date` | 1 | 1 | 100.0% |

## Review Split

| Subset | Count | Strict Correct | Strict Accuracy |
| --- | ---: | ---: | ---: |
| Handled without review | 16 | 13 | 81.2% |
| Sent to review | 3 | 3 | 100.0% |

## Confidence by Source

| Source | Correct Count | Mean Conf (Correct) | Incorrect Count | Mean Conf (Incorrect) |
| --- | ---: | ---: | ---: | ---: |
| `rule` | 1 | 1.000 | 1 | 1.000 |
| `self_reported` | 15 | 0.973 | 2 | 0.950 |
| `overall` | 16 | 0.975 | 3 | 0.967 |

## Breakdowns

### By Sender Role

| Sender Role | Rows | Strict Accuracy | Lenient Accuracy |
| --- | ---: | ---: | ---: |
| `founder` | 16 | 87.5% (14/16) | 93.8% (15/16) |
| `hr` | 0 | 0.0% (0/0) | 0.0% (0/0) |
| `recruiter` | 1 | 0.0% (0/1) | 100.0% (1/1) |
| `system` | 3 | 66.7% (2/3) | 66.7% (2/3) |

### By Difficulty

| Difficulty | Rows | Strict Accuracy | Lenient Accuracy |
| --- | ---: | ---: | ---: |
| `easy` | 0 | 0.0% (0/0) | 0.0% (0/0) |
| `medium` | 7 | 85.7% (6/7) | 85.7% (6/7) |
| `hard` | 13 | 76.9% (10/13) | 92.3% (12/13) |

### Decision Source

| Source | Rows |
| --- | ---: |
| Rules | 2 |
| LLM | 17 |
| Errors (`LLMUnavailableError`) | 1 |

## LLM Unavailable Errors

| ID | Expected | Error |
| --- | --- | --- |
| `c08` | `interested` | Both primary (gemini-3.5-flash-lite) and fallback (gemini-3.1-flash-lite) models failed. |

## Incorrect Rows (Strict)

| ID | Expected | Acceptable | Predicted | Intents | Confidence | Review | Note |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| `c03` | `info_request` | info_request, interested | `interested` | info_request, interested | 0.95 | False | Probe: positive, but asks the candidate to accept a condition before any next step. |
| `c08` | `interested` | interested | `ERROR` | - | N/A | False | Probe: rescheduling an existing call. |
| `c16` | `info_request` | info_request, interested | `interested` | interested, info_request | 0.95 | False | Probe: likely scam asking for payment. The guide has no fraud rule; this should ideally go to the user for review. |
| `c17` | `rejection` | rejection | `awaiting_reply` | awaiting_reply | 1.00 | False | Probe: an automated rejection carries an auto-reply header, so the rules layer may wrongly label it awaiting_reply. |
