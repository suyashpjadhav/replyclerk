# Replyclerk Evaluation Report

## Run Configuration

| Field | Value |
| --- | --- |
| Date | 2026-12-20 10:05:25 UTC |
| Dataset | `challenge_replies.jsonl` |
| Model | `gemini-3.5-flash-lite` |
| Fallback Model | `gemini-3.1-flash-lite` |
| PROMPT_VERSION | `v3` |
| SAMPLES | 1 |
| REVIEW_THRESHOLD | 0.7 |
| Rows | 20 |
| Duration | 255.16s |

## Overall & Highlighted Metrics

| Metric | Value |
| --- | --- |
| Strict Accuracy | 85.0% |
| Lenient Accuracy | 95.0% |
| `interested` Recall | 71.4% |
| `interested` Precision | 83.3% |
| Review Rate (`needs_review=true`) | 20.0% (4/20) |

## Per-Label Metrics (Strict)

| Label | Precision | Recall | F1 | Support | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `interested` | 0.833 | 0.714 | 0.769 | 7 |  |
| `info_request` | 0.600 | 0.750 | 0.667 | 4 |  |
| `referral` | 1.000 | 1.000 | 1.000 | 2 |  |
| `not_now` | 0.000 | 0.000 | 0.000 | 0 | precision=0 (no predictions); recall=0 (no support); f1=0 (P+R=0) |
| `rejection` | 1.000 | 1.000 | 1.000 | 2 |  |
| `awaiting_reply` | 1.000 | 1.000 | 1.000 | 4 |  |
| `bounce` | 1.000 | 1.000 | 1.000 | 1 |  |

## Confusion Matrix (Expected Rows x Predicted Columns)

| Expected \\ Predicted | `interested` | `info_request` | `referral` | `not_now` | `rejection` | `awaiting_reply` | `bounce` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `interested` | 5 | 2 | 0 | 0 | 0 | 0 | 0 |
| `info_request` | 1 | 3 | 0 | 0 | 0 | 0 | 0 |
| `referral` | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| `not_now` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `rejection` | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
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

Dropped detail fields: 0 (across 0 rows)

## Review Split

| Subset | Count | Strict Correct | Strict Accuracy |
| --- | ---: | ---: | ---: |
| Handled without review | 16 | 15 | 93.8% |
| Sent to review | 4 | 2 | 50.0% |

## Confidence by Source

| Source | Correct Count | Mean Conf (Correct) | Incorrect Count | Mean Conf (Incorrect) |
| --- | ---: | ---: | ---: | ---: |
| `rule` | 1 | 1.000 | 0 | N/A |
| `self_reported` | 16 | 0.975 | 3 | 0.967 |
| `overall` | 17 | 0.976 | 3 | 0.967 |

## Breakdowns

### By Sender Role

| Sender Role | Rows | Strict Accuracy | Lenient Accuracy |
| --- | ---: | ---: | ---: |
| `founder` | 16 | 87.5% (14/16) | 93.8% (15/16) |
| `hr` | 0 | 0.0% (0/0) | 0.0% (0/0) |
| `recruiter` | 1 | 0.0% (0/1) | 100.0% (1/1) |
| `system` | 3 | 100.0% (3/3) | 100.0% (3/3) |

### By Difficulty

| Difficulty | Rows | Strict Accuracy | Lenient Accuracy |
| --- | ---: | ---: | ---: |
| `easy` | 0 | 0.0% (0/0) | 0.0% (0/0) |
| `medium` | 7 | 100.0% (7/7) | 100.0% (7/7) |
| `hard` | 13 | 76.9% (10/13) | 92.3% (12/13) |

### Decision Source

| Source | Rows |
| --- | ---: |
| Rules | 1 |
| LLM | 19 |
| Errors (`LLMUnavailableError`) | 0 |

## Incorrect Rows (Strict)

| ID | Expected | Acceptable | Predicted | Intents | Confidence | Review | Note |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| `c01` | `interested` | interested, info_request | `info_request` | info_request | 1.00 | False | Probe: a take-home assignment is a next step, but it also asks for a commitment. Guide has no explicit rule for assignments. |
| `c09` | `interested` | interested, referral | `info_request` | info_request | 0.95 | True | Probe: different role offered together with a next step. Should trigger a role-mismatch review. |
| `c16` | `info_request` | info_request, interested | `interested` | interested, info_request | 0.95 | True | Probe: likely scam asking for payment. The guide has no fraud rule; this should ideally go to the user for review. |
