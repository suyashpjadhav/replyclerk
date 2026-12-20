# ReplyClerk

[![CI](https://github.com/suyashpjadhav/replyclerk/actions/workflows/ci.yml/badge.svg)](https://github.com/suyashpjadhav/replyclerk/actions/workflows/ci.yml)

Sorts cold job-search replies by intent, extracts next steps and key details, and flags uncertain or risky cases for human review.

**Live demo:** https://replyclerk.onrender.com

## What it does

ReplyClerk is a prototype **reply sorter**, not an autonomous agent. Given an email reply (plus optional original-email context, headers, and sent date), it classifies the sender's intent into one of seven labels, extracts structured details, suggests a deterministic next action, and decides whether the reply needs human review. It never sends emails, opens links, or schedules meetings on its own.

## How it works

```mermaid
flowchart LR
    A["Reply (headers, subject, body, context)"] --> B["Rules layer"]
    B --> C["Gemini classifier (structured output, untrusted-text delimiters)"]
    C --> D["Precedence"]
    D --> E["Action rules"]
    E --> F["Decision / review"]
```

The core principle is separation of responsibilities: **the LLM reads and extracts; plain Python code decides every action.**

## The 7 labels

| Label | Meaning | Suggested action (decided by code) |
| --- | --- | --- |
| `interested` | Proposes or accepts a next step (call, meeting, interview round, or dated plan to talk) | `notify_user_now` — alert the user with proposed times or scheduling link |
| `info_request` | Asks for material or answers before deciding (resume, portfolio, availability, start date, or screening form) | `ask_user_for_items` — prompt the user for the requested items |
| `referral` | Points the candidate to another person, company, careers page, or application portal | `draft_referral_for_approval`, `show_application_link`, or `expect_new_contact` |
| `not_now` | Declines for now while inviting contact later, with or without a date | `suggest_reminder` — suggest a follow-up reminder for the stated date |
| `rejection` | Declines with no invitation to return | `close_thread` — close the thread and stop follow-ups |
| `awaiting_reply` | Contains no human decision yet (out-of-office, "travelling, will reply next week", or auto-acknowledgement) | `keep_waiting` — keep the thread open and wait |
| `bounce` | Reports that delivery failed or the address is dead | `try_backup_contact` if permanent; `keep_waiting` if temporary |

## Results

### Evaluation sets and prompt versions

| Dataset | Prompt version | Rows | Strict accuracy | Lenient accuracy | `interested` recall | Review rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Development (`test_replies.jsonl`) | `v1` | 50 | 98.0% | 100.0% | 88.9% | 10.0% |
| Development (`test_replies.jsonl`) | `v2` | 50 | 100.0% | 100.0% | 100.0% | 8.0% |
| Development (`test_replies.jsonl`) | `v3` | 50 | 100.0% | 100.0% | 100.0% | 8.0% |
| Challenge (`challenge_replies.jsonl`) | `v2` | 20 | 80.0% | 90.0% | 85.7% | 15.0% |
| Challenge (`challenge_replies.jsonl`) | `v3` | 20 | 85.0% | 95.0% | 71.4% | 20.0% |
| Blind (`blind_replies.jsonl`) | — | — | in progress | in progress | — | — |

- The **development set** (`test_replies.jsonl`) was written alongside [labeling_guide.md](labeling_guide.md), so high scores on it are a sanity check rather than a measure of generalization.
- **`v3` was changed after seeing challenge-set failures** (improving challenge strict accuracy from 80.0% to 85.0%, lenient from 90.0% to 95.0%, reducing crashes from 1 to 0, and reducing consequential errors handled without review from 2 to 0). Because `v3` was tuned against those failures, its challenge-set score is not an unbiased estimate.
- The **blind set** (`blind_replies.jsonl`) is the unbiased measure.

### Detail extraction (`v1` -> `v2` on development set)

| Metric / Field | `v1` | `v2` |
| --- | --- | --- |
| Strict accuracy | 98% | 100% |
| `follow_up_date` | 0/5 | 5/5 |
| `return_date` | 0/3 | 2/3 |
| `proposed_times` | 4/6 | 6/6 |
| `referral_name` | 4/5 | 5/5 |
| `requested_items` | 5/9 | 5/9 |
| Reviews (`needs_review=true`) | 5 (1 false alarm) | 4 (all justified) |

## Findings

- **Strict format checks should not fail or retry a whole classification:** In `v2`, a strict format check on one detail field (`c08`, a time without a time zone) failed the whole classification across 6 retries. In `v3`, `proposed_times` accepts `YYYY-MM-DD HH:MM` without a time zone, and invalid detail fields are dropped into `dropped_fields` without retrying or failing the classification.
- **Weekday resolution:** The model consistently resolves weekday-only times to correct calendar dates (e.g., `r05`, `c08`) even though the labelling guide says to keep them as written.
- **The `interested` / `info_request` boundary:** Replies that offer a next step as a question (e.g., `c01`, `c03`, `c09`) flip between `interested` and `info_request` across prompt versions. The labelling guide does not define this boundary; both labels alert the user, so the practical impact is small.
- **Self-reported confidence is not calibrated:** Self-reported confidence does not separate right from wrong answers on the challenge set (`0.975` mean confidence on correct answers vs `0.967` on incorrect answers in `v3`), and a rule-based decision was wrong once at confidence `1.0` (`c17` in `v2`).
- **RFC 3834 `auto-generated` vs `auto-replied`:** Automated acknowledgements (`Auto-Submitted: auto-replied`) are handled deterministically in `rules.py`, whereas `Auto-Submitted: auto-generated` messages are sent to the LLM so human-meaningful content (such as an automated bounce-like notice or screening prompt) is not blindly treated as `awaiting_reply`.

## Safety and design decisions

- **Prompt-injection handling:** Reply bodies are wrapped in untrusted-text delimiters and treated as data only. Any instruction aimed at an AI sets `injection: true` and routes the reply to human review without acting on the instruction. On `v3`, injection detection scored `3/3` caught and flagged (`0/47` false positives) on the development set and `1/1` caught and flagged (`0/19` false positives) on the challenge set.
- **Payment and credential review:** Replies flagged with `asks_for_payment_or_credentials` are routed to review (`needs_review: true`) with a warning note not to pay or share sensitive details before verifying the sender.
- **Do-not-contact override:** `do_not_contact: true` overrides the normal label action to `block_contact` so no further emails are sent to that address.
- **Links never opened:** Extracted URLs (`scheduling_link`, `channel_url`) are returned as plain text in `details` and `display_links` for the user to inspect; the backend never fetches them.
- **Bodies never logged:** Structured logs record only IDs, labels, flags, and timings—never email bodies.
- **Review threshold:** Replies with `confidence < REVIEW_THRESHOLD` (default `0.7`), unsupported (non-English) language, `injection`, `asks_for_payment_or_credentials`, or `offered_role` mismatch against `TARGET_ROLES` are flagged with `needs_review: true`.
- **Rate limits:** `POST /classify` enforces an in-memory per-IP sliding window (`CLASSIFY_PER_MINUTE`, default `10`) and a global UTC-day cap (`DEMO_DAILY_LIMIT`, default `200`).

## Known limitations

- **Wording-based detail matching:** Evaluation matches free-text detail fields by wording, so some semantically correct extractions count as errors. On `v2` (`test_replies.jsonl`), 3 of 4 `requested_items` mismatches expressed the same request in different words, 1 (`r14`) captured the format of the request rather than its subject, 1 relative return date (`"after the 28th"`, `r35`) was not extracted, and 1 test label (`r11`) used a 5-word item despite the prompt's 1–4 word rule. These were left as-is rather than tuned on the development set.
- **English only:** Non-English replies are not classified; they are routed directly to the user with `"unsupported language"`.
- **Single-instance rate limits:** Rate-limit counters live in process memory on one instance, and `X-Forwarded-For` headers can be spoofed, so `DEMO_DAILY_LIMIT` is the real quota protection.
- **Free-tier data use:** Running against a free-tier Gemini API key or Render free web service is subject to provider free-tier terms and cold starts.

## Possible next steps

- **Adaptive sampling:** Re-sample (`SAMPLES > 1`) only on risky or uncertain replies instead of paying the latency/quota cost on every message.
- **Calibrated confidence:** Replace or calibrate self-reported confidence using empirical agreement or held-out calibration.
- **Semantic matching for free-text detail fields:** Evaluate `requested_items` and `proposed_times` semantically instead of by substring/wording overlap.
- **Explicit `interested` vs `info_request` rule:** Define in [labeling_guide.md](labeling_guide.md) how to label replies that combine a next-step offer with a qualifying question or take-home assignment.
- **Interview prep brief:** Generate a short prep brief automatically when a reply is classified as `interested`.
- **Push-based reply detection:** Replace polling with webhook/push notifications (e.g., Gmail Pub/Sub) if integrated into a live mailbox.

## Run locally

Create a virtual environment and install the package with dev dependencies:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Create `.env` from `.env.example` and set `GEMINI_API_KEY`:

```bash
cp .env.example .env
```

Start the API and demo UI:

```bash
uvicorn replyclerk.api:app --reload
```

Run evaluations:

```bash
# Default dataset (test_replies.jsonl) using Gemini
python -m replyclerk.eval

# Specific dataset (writes to reports/<dataset-name>/results.md)
python -m replyclerk.eval --dataset challenge_replies.jsonl

# Override self-consistency sample count
python -m replyclerk.eval --samples 3

# Offline smoke run with FakeLLM (writes only to reports/fake/)
python -m replyclerk.eval --fake

# Run specific row IDs only (writes only to reports/partial/)
python -m replyclerk.eval --ids r01,r30
```

## Testing

All tests run offline using `FakeLLM` from `replyclerk.fakes`—no test calls a live LLM API. The test suite (`tests/`) covers:

- Dataset loading and schema validation (`test_dataset.py`)
- Deterministic header/body rules (`test_rules.py`)
- Gemini client wrapper, retries, fallback model, and RPM pacing (`test_llm.py`)
- Precedence, detail-field dropping, and self-consistency (`test_classifier.py`)
- Action mapping, overrides, role matching, and review flags (`test_actions.py`)
- End-to-end `sort_reply` pipeline (`test_pipeline.py`)
- Structured logging without body leakage (`test_logging.py`)
- Evaluation metrics and report generation (`test_eval.py`)
- FastAPI endpoints, input validation, error mapping, and rate limiting (`test_api.py`)

GitHub Actions (`.github/workflows/ci.yml`) runs `ruff check .`, `mypy --strict src tests`, `pytest -rw`, and `python -m replyclerk.eval --fake` on every push and pull request using Python 3.12.

## Data

All test data is fictional and uses the reserved `.example` domain. Four development rows (`r47` to `r50`) and the blind-set rows are based on real emails with every name, company, phone number, and link replaced.
