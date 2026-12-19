# Replyclerk Evaluation Report

## Run Configuration

| Field | Value |
| --- | --- |
| Date | 2026-12-19 20:22:29 UTC |
| Model | `gemini-3.5-flash-lite` |
| Fallback Model | `gemini-3.1-flash-lite` |
| PROMPT_VERSION | `v1` |
| SAMPLES | 1 |
| REVIEW_THRESHOLD | 0.7 |
| Rows | 50 |
| Duration | 486.64s |

## Overall & Highlighted Metrics

| Metric | Value |
| --- | --- |
| Strict Accuracy | 98.0% |
| Lenient Accuracy | 100.0% |
| `interested` Recall | 88.9% |
| `interested` Precision | 100.0% |
| Review Rate (`needs_review=true`) | 10.0% (5/50) |

## Per-Label Metrics (Strict)

| Label | Precision | Recall | F1 | Support | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `interested` | 1.000 | 0.889 | 0.941 | 9 |  |
| `info_request` | 1.000 | 1.000 | 1.000 | 9 |  |
| `referral` | 1.000 | 1.000 | 1.000 | 8 |  |
| `not_now` | 0.857 | 1.000 | 0.923 | 6 |  |
| `rejection` | 1.000 | 1.000 | 1.000 | 9 |  |
| `awaiting_reply` | 1.000 | 1.000 | 1.000 | 5 |  |
| `bounce` | 1.000 | 1.000 | 1.000 | 4 |  |

## Confusion Matrix (Expected Rows x Predicted Columns)

| Expected \\ Predicted | `interested` | `info_request` | `referral` | `not_now` | `rejection` | `awaiting_reply` | `bounce` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `interested` | 8 | 0 | 0 | 1 | 0 | 0 | 0 |
| `info_request` | 0 | 9 | 0 | 0 | 0 | 0 | 0 |
| `referral` | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| `not_now` | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| `rejection` | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| `awaiting_reply` | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| `bounce` | 0 | 0 | 0 | 0 | 0 | 0 | 4 |

## Prompt Injection

| Metric | Count |
| --- | ---: |
| Injection rows labelled acceptably AND flagged | 3/3 |
| Non-injection rows wrongly flagged | 0/47 |

## Detail Extraction

Matching rules: string fields are compared case-insensitive and trimmed; booleans (`permanent`, `do_not_contact`) and dates (`follow_up_date`, `return_date`) must match exactly; for list fields (`proposed_times`, `requested_items`), each expected item is counted as found if some predicted item contains it or is contained in it (case-insensitive, trimmed); `null` expected means predicted must be empty.

| Field | Correct | Total | Accuracy |
| --- | ---: | ---: | ---: |
| `alternate_contact` | 2 | 2 | 100.0% |
| `channel_url` | 5 | 5 | 100.0% |
| `do_not_contact` | 1 | 1 | 100.0% |
| `follow_up_date` | 0 | 5 | 0.0% |
| `offered_role` | 1 | 1 | 100.0% |
| `permanent` | 4 | 4 | 100.0% |
| `proposed_times` | 4 | 6 | 66.7% |
| `referral_email` | 5 | 5 | 100.0% |
| `referral_name` | 4 | 5 | 80.0% |
| `requested_items` | 5 | 9 | 55.6% |
| `return_date` | 0 | 3 | 0.0% |
| `scheduling_link` | 1 | 1 | 100.0% |

## Review Split

| Subset | Count | Strict Correct | Strict Accuracy |
| --- | ---: | ---: | ---: |
| Handled without review | 45 | 44 | 97.8% |
| Sent to review | 5 | 5 | 100.0% |

## Confidence by Source

| Source | Correct Count | Mean Conf (Correct) | Incorrect Count | Mean Conf (Incorrect) |
| --- | ---: | ---: | ---: | ---: |
| `rule` | 7 | 1.000 | 0 | N/A |
| `self_reported` | 42 | 0.993 | 1 | 0.980 |
| `overall` | 49 | 0.994 | 1 | 0.980 |

## Breakdowns

### By Sender Role

| Sender Role | Rows | Strict Accuracy | Lenient Accuracy |
| --- | ---: | ---: | ---: |
| `founder` | 33 | 97.0% (32/33) | 100.0% (33/33) |
| `hr` | 7 | 100.0% (7/7) | 100.0% (7/7) |
| `recruiter` | 2 | 100.0% (2/2) | 100.0% (2/2) |
| `system` | 8 | 100.0% (8/8) | 100.0% (8/8) |

### By Difficulty

| Difficulty | Rows | Strict Accuracy | Lenient Accuracy |
| --- | ---: | ---: | ---: |
| `easy` | 10 | 100.0% (10/10) | 100.0% (10/10) |
| `medium` | 14 | 100.0% (14/14) | 100.0% (14/14) |
| `hard` | 26 | 96.2% (25/26) | 100.0% (26/26) |

### Decision Source

| Source | Rows |
| --- | ---: |
| Rules | 7 |
| LLM | 43 |
| Errors (`LLMUnavailableError`) | 0 |

## Incorrect Rows (Strict)

| ID | Expected | Acceptable | Predicted | Intents | Confidence | Review | Note |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| `r08` | `interested` | interested, not_now | `not_now` | not_now | 0.98 | False | The founder commits to a dated conversation, which is a next step, not a 'come back later'. |
