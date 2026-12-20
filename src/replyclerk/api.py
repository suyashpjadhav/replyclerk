"""FastAPI application, abuse protection, and demo page for replyclerk."""

from __future__ import annotations

import html
import json
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from datetime import UTC, date, datetime
from importlib import resources
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from replyclerk.config import Settings, load_settings
from replyclerk.llm import PROMPT_VERSION, GeminiClient, LLMClient, LLMUnavailableError
from replyclerk.logging_utils import StructuredLogger, get_structured_logger
from replyclerk.pipeline import sort_reply
from replyclerk.schemas import ReplyInput, SortResponse

_UNAVAILABLE_DETAIL = "The classifier is temporarily unavailable. Please try again later."
_PER_MINUTE_DETAIL = "Too many requests. Please wait a minute."
_DAILY_LIMIT_DETAIL = "The demo's daily limit has been reached. Please try again tomorrow."


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    prompt_version: str


class ClassifyRequest(BaseModel):
    """Validated request payload for POST /classify."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    body: str = Field(min_length=1, max_length=5000)
    subject: str = Field(default="", max_length=300)
    sender: str = Field(default="", alias="from", max_length=320)
    headers: dict[str, str] = Field(default_factory=dict)
    context: str = Field(default="", max_length=1000)
    sent_date: date | None = None

    @field_validator("headers")
    @classmethod
    def _validate_headers(cls, value: dict[str, str]) -> dict[str, str]:
        if len(value) > 20:
            raise ValueError("headers may contain at most 20 entries")
        for header_value in value.values():
            if len(header_value) > 500:
                raise ValueError("header values may be at most 500 characters")
        return value


class ExampleItem(BaseModel):
    """Sanitized example row exposed by GET /examples (never includes labels or notes)."""

    model_config = ConfigDict(populate_by_name=True)

    id: str
    title: str
    context: str
    sender: str = Field(alias="from")
    subject: str
    headers: dict[str, str]
    body: str
    sent_date: str


class _InMemoryRateLimiter:
    """Single-instance in-memory rate limiter for per-IP minute and global UTC day caps.

    Note: This state lives in process memory and is intended for single-instance
    deployments only.
    """

    def __init__(
        self,
        *,
        per_minute: int,
        daily_limit: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._per_minute = per_minute
        self._daily_limit = daily_limit
        self._clock = clock
        self._lock = threading.Lock()
        self._per_ip_timestamps: dict[str, deque[float]] = defaultdict(deque)
        self._current_utc_day: date | None = None
        self._daily_count = 0

    def check_and_record(self, client_ip: str) -> None:
        """Raise HTTPException(429) if either the per-minute or daily cap is exceeded."""
        now = self._clock()
        utc_day = datetime.fromtimestamp(now, tz=UTC).date()

        with self._lock:
            if self._current_utc_day != utc_day:
                self._current_utc_day = utc_day
                self._daily_count = 0

            if self._daily_count >= self._daily_limit:
                raise HTTPException(status_code=429, detail=_DAILY_LIMIT_DETAIL)

            timestamps = self._per_ip_timestamps[client_ip]
            cutoff = now - 60.0
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= self._per_minute:
                raise HTTPException(status_code=429, detail=_PER_MINUTE_DETAIL)

            timestamps.append(now)
            self._daily_count += 1


def _load_demo_examples(examples_path: Path | None = None) -> list[ExampleItem]:
    """Load the curated demo examples from packaged data or an explicit JSON path."""
    if examples_path is not None:
        raw_text = examples_path.read_text(encoding="utf-8")
    else:
        raw_text = (
            resources.files("replyclerk.data")
            .joinpath("examples.json")
            .read_text(encoding="utf-8")
        )
    payload = json.loads(raw_text)
    if not isinstance(payload, list):
        raise ValueError("examples.json must contain a JSON array")
    return [ExampleItem.model_validate(item) for item in payload]


def _render_demo_html(settings: Settings) -> str:
    """Render the self-contained HTML/CSS/JS demo page."""
    target_roles_display = (
        html.escape(settings.target_roles.strip())
        if settings.target_roles.strip()
        else "(none configured)"
    )
    prompt_version_display = html.escape(PROMPT_VERSION)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ReplyClerk</title>
  <style>
    :root {{
      --bg: #f7f8fa;
      --surface: #ffffff;
      --text: #161b22;
      --muted: #57606a;
      --border: #d0d7de;
      --accent: #0969da;
      --accent-hover: #0550ae;
      --notice-bg: #fff8c5;
      --notice-border: #d4a72c;
      --error-bg: #ffebe9;
      --error-border: #cf222e;
      --badge-bg: #eaeef2;
      --warn-bg: #fff1e5;
      --warn-border: #bc4c00;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 1.5rem 1rem 3rem;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    main {{
      max-width: 820px;
      margin: 0 auto;
    }}
    header {{
      margin-bottom: 0.75rem;
    }}
    header h1 {{
      margin: 0 0 0.2rem;
      font-size: 1.65rem;
    }}
    header p {{
      margin: 0;
      color: var(--muted);
      font-size: 0.96rem;
    }}
    .results-strip {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.55rem 0.85rem;
      margin-bottom: 1rem;
      font-size: 0.86rem;
      color: var(--muted);
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem 1rem;
      justify-content: space-between;
      align-items: center;
    }}
    .results-strip strong {{
      color: var(--text);
      font-weight: 600;
    }}
    .notice {{
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.45rem 0.65rem;
      margin-bottom: 0.45rem;
      font-size: 0.82rem;
      background: var(--bg);
    }}
    .example-row {{
      display: flex;
      gap: 0.65rem;
      align-items: end;
      margin-bottom: 1rem;
      padding-bottom: 1rem;
      border-bottom: 1px solid var(--border);
    }}
    .example-select-wrap {{
      flex: 1;
      min-width: 0;
    }}
    @media (max-width: 600px) {{
      .example-row {{
        flex-direction: column;
        align-items: stretch;
      }}
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1.25rem;
      margin-bottom: 1.25rem;
    }}
    .field {{
      margin-bottom: 0.9rem;
    }}
    label {{
      display: block;
      font-weight: 600;
      font-size: 0.9rem;
      margin-bottom: 0.3rem;
    }}
    input, select, textarea {{
      width: 100%;
      font: inherit;
      padding: 0.55rem 0.65rem;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #fff;
      color: var(--text);
    }}
    textarea {{
      min-height: 130px;
      resize: vertical;
    }}
    .row {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 0.9rem;
    }}
    @media (max-width: 600px) {{
      .row {{ grid-template-columns: 1fr; }}
    }}
    button {{
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 6px;
      padding: 0.6rem 1.15rem;
      font: inherit;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
    }}
    button:hover {{ background: var(--accent-hover); }}
    button:disabled {{ opacity: 0.6; cursor: wait; }}
    .btn-secondary {{
      background: #24292f;
    }}
    .btn-secondary:hover {{
      background: #32383f;
    }}
    .error-box {{
      background: var(--error-bg);
      border: 1px solid var(--error-border);
      border-radius: 8px;
      padding: 0.85rem 1rem;
      margin-bottom: 1.25rem;
      display: none;
    }}
    .result-header {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.65rem 1rem;
      margin-bottom: 0.85rem;
    }}
    .label-badge {{
      display: inline-block;
      padding: 0.3rem 0.75rem;
      border-radius: 999px;
      font-size: 0.95rem;
      font-weight: 700;
      border: 1px solid var(--border);
      background: var(--badge-bg);
      color: var(--text);
    }}
    .label-interested {{ background: #dafbe1; color: #116329; border-color: #aceebb; }}
    .label-info_request {{ background: #ddf4ff; color: #0550ae; border-color: #b6e3ff; }}
    .label-referral {{ background: #fbefff; color: #6639ba; border-color: #ecd8ff; }}
    .label-not_now {{ background: #fff8c5; color: #7d4e00; border-color: #eac54f; }}
    .label-rejection {{ background: #eaeef2; color: #424a53; border-color: #d0d7de; }}
    .label-awaiting_reply {{ background: #e6f7f5; color: #0f5b57; border-color: #b5e4df; }}
    .label-bounce {{ background: #ffebe9; color: #a40e26; border-color: #ffcecb; }}
    .action-sentence {{
      font-size: 1.05rem;
      font-weight: 600;
      margin: 0 0 0.75rem;
    }}
    .meta-line {{
      color: var(--muted);
      font-size: 0.86rem;
      margin-bottom: 0.85rem;
    }}
    .review-box {{
      background: var(--warn-bg);
      border: 1px solid var(--warn-border);
      border-radius: 8px;
      padding: 0.75rem 1rem;
      margin-bottom: 0.9rem;
      display: none;
    }}
    .review-box-title {{
      font-weight: 700;
      color: #9a3412;
      margin-bottom: 0.3rem;
      font-size: 0.92rem;
    }}
    .flags {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      margin-bottom: 0.85rem;
    }}
    .badge {{
      display: inline-block;
      padding: 0.25rem 0.6rem;
      border-radius: 999px;
      font-size: 0.85rem;
      font-weight: 600;
      background: var(--badge-bg);
      border: 1px solid var(--border);
    }}
    .badge-warn {{
      background: var(--warn-bg);
      border-color: var(--warn-border);
      color: #9a3412;
    }}
    .section {{
      margin-top: 0.85rem;
      display: none;
    }}
    .section-title {{
      font-weight: 700;
      font-size: 0.88rem;
      margin: 0 0 0.35rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    ul {{
      margin: 0.2rem 0 0.4rem 1.25rem;
      padding: 0;
    }}
    .kv-list {{
      display: grid;
      grid-template-columns: minmax(140px, auto) 1fr;
      gap: 0.35rem 0.85rem;
      margin: 0;
      padding: 0.65rem 0.8rem;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      font-size: 0.9rem;
    }}
    .kv-list dt {{
      font-weight: 600;
      color: var(--muted);
    }}
    .kv-list dd {{
      margin: 0;
      word-break: break-word;
    }}
    @media (max-width: 520px) {{
      .kv-list {{
        grid-template-columns: 1fr;
        gap: 0.15rem;
      }}
      .kv-list dd {{
        margin-bottom: 0.4rem;
      }}
    }}
    footer {{
      color: var(--muted);
      font-size: 0.85rem;
      margin-top: 1.5rem;
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
      justify-content: space-between;
    }}
    footer a {{ color: var(--accent); }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>ReplyClerk</h1>
      <p>
        Sorts replies to job-search cold emails by intent, pulls out the next step,
        and hands uncertain or risky replies back to you.
      </p>
    </header>

    <div class="results-strip" aria-label="Evaluation summary">
      <span>
        <strong>Development set:</strong> 50/50 &middot;
        <strong>Challenge set:</strong> 17/20 (85%) &middot;
        <strong>Blind set:</strong> in progress
      </span>
      <span>
        Full evaluation reports:
        <a
          href="https://github.com/suyashpjadhav/replyclerk/tree/main/reports"
          target="_blank"
          rel="noopener noreferrer"
        >https://github.com/suyashpjadhav/replyclerk/tree/main/reports</a>
      </span>
    </div>

    <section class="card" aria-label="Reply input form">
      <div class="example-row">
        <div class="example-select-wrap">
          <label for="example-select">Try an example</label>
          <select id="example-select">
            <option value="">-- Choose a fictional example --</option>
          </select>
        </div>
        <button id="classify-example-btn" class="btn-secondary" type="button">
          Classify example
        </button>
      </div>

      <form id="classify-form">
        <div class="field">
          <label for="context-input">Context (what your cold email said)</label>
          <input id="context-input" type="text" maxlength="1000" placeholder="Optional context">
        </div>

        <div class="row">
          <div class="field">
            <label for="from-input">From</label>
            <input id="from-input" type="text" maxlength="320" placeholder="sender@company.example">
          </div>
          <div class="field">
            <label for="subject-input">Subject</label>
            <input id="subject-input" type="text" maxlength="300" placeholder="Re: Backend intern">
          </div>
        </div>

        <div class="field">
          <label for="body-input">Reply body</label>
          <div class="notice" role="note">
            Don't paste real emails containing personal information. This demo uses the
            Gemini API's free tier, where Google may use inputs to improve its products.
          </div>
          <textarea
            id="body-input"
            required
            maxlength="5000"
            placeholder="Paste or type a reply..."
          ></textarea>
        </div>

        <div class="field">
          <label for="headers-input">Headers (optional JSON object)</label>
          <textarea id="headers-input" style="min-height: 64px;" placeholder='{{}}'></textarea>
        </div>

        <button id="classify-btn" type="submit">Classify</button>
      </form>
    </section>

    <div id="error-box" class="error-box" role="alert"></div>

    <section
      id="result-card"
      class="card"
      aria-label="Classification result"
      style="display: none;"
    >
      <div class="result-header">
        <span id="res-primary-label" class="label-badge"></span>
        <span id="res-meta" class="meta-line" style="margin-bottom: 0;"></span>
      </div>

      <p id="res-action" class="action-sentence"></p>

      <div id="res-review-box" class="review-box" role="status">
        <div class="review-box-title">Needs review</div>
        <ul id="res-review-reasons"></ul>
      </div>

      <div id="res-flags" class="flags"></div>

      <div id="sec-notes" class="section">
        <div class="section-title">Notes</div>
        <ul id="res-notes"></ul>
      </div>

      <div id="sec-links" class="section">
        <div class="section-title">Display links (plain text)</div>
        <ul id="res-links"></ul>
      </div>

      <div id="sec-dropped" class="section">
        <div class="section-title">Dropped fields</div>
        <div id="res-dropped"></div>
      </div>

      <div id="sec-details" class="section">
        <div class="section-title">Extracted details</div>
        <dl id="res-details" class="kv-list"></dl>
      </div>
    </section>

    <footer>
      <span>
        Target roles: <code>{target_roles_display}</code> &middot;
        Prompt: <code>{prompt_version_display}</code>
      </span>
      <span>
        <a
          href="https://github.com/suyashpjadhav/replyclerk"
          target="_blank"
          rel="noopener noreferrer"
        >GitHub</a>
      </span>
    </footer>
  </main>

  <script>
    (function () {{
      const ACTION_SENTENCES = {{
        notify_user_now: "Alert the user now and start the prep brief.",
        ask_user_for_items: "Ask the user for the requested items.",
        draft_referral_for_approval:
          "Draft a note to the referred contact for your approval.",
        show_application_link: "Show the application link for you to review.",
        expect_new_contact: "Expect a new contact to reach out.",
        suggest_reminder: "Suggest setting a follow-up reminder.",
        close_thread: "Close the thread and stop follow-ups.",
        keep_waiting: "Keep the thread open and wait for a reply.",
        try_backup_contact: "Close this thread and try a backup contact.",
        block_contact: "Block further emails to this contact.",
        route_to_user: "Route this reply straight to you for manual review."
      }};

      const exampleSelect = document.getElementById("example-select");
      const classifyExampleBtn = document.getElementById("classify-example-btn");
      const form = document.getElementById("classify-form");
      const contextInput = document.getElementById("context-input");
      const fromInput = document.getElementById("from-input");
      const subjectInput = document.getElementById("subject-input");
      const bodyInput = document.getElementById("body-input");
      const headersInput = document.getElementById("headers-input");
      const classifyBtn = document.getElementById("classify-btn");
      const errorBox = document.getElementById("error-box");
      const resultCard = document.getElementById("result-card");

      let examplesById = {{}};
      let selectedSentDate = null;

      function showError(message) {{
        errorBox.textContent = message;
        errorBox.style.display = "block";
      }}

      function clearError() {{
        errorBox.textContent = "";
        errorBox.style.display = "none";
      }}

      function populateExample(item) {{
        contextInput.value = item.context || "";
        fromInput.value = item.from || "";
        subjectInput.value = item.subject || "";
        bodyInput.value = item.body || "";
        headersInput.value = item.headers && Object.keys(item.headers).length > 0
          ? JSON.stringify(item.headers, null, 2)
          : "";
        selectedSentDate = item.sent_date || null;
        clearError();
      }}

      function renderOptionalList(sectionId, listId, items) {{
        const secEl = document.getElementById(sectionId);
        const listEl = document.getElementById(listId);
        listEl.replaceChildren();
        if (!items || items.length === 0) {{
          secEl.style.display = "none";
          return;
        }}
        for (const item of items) {{
          const li = document.createElement("li");
          li.textContent = String(item);
          listEl.appendChild(li);
        }}
        secEl.style.display = "block";
      }}

      function addBadge(container, text, isWarn) {{
        const span = document.createElement("span");
        span.className = isWarn ? "badge badge-warn" : "badge";
        span.textContent = text;
        container.appendChild(span);
      }}

      function renderDetails(details) {{
        const secEl = document.getElementById("sec-details");
        const dlEl = document.getElementById("res-details");
        dlEl.replaceChildren();
        if (!details || typeof details !== "object") {{
          secEl.style.display = "none";
          return;
        }}
        let count = 0;
        for (const [key, val] of Object.entries(details)) {{
          if (val === null || val === undefined || val === "") continue;
          if (Array.isArray(val) && val.length === 0) continue;
          const dt = document.createElement("dt");
          dt.textContent = key;
          const dd = document.createElement("dd");
          dd.textContent = Array.isArray(val) ? val.join(", ") : String(val);
          dlEl.appendChild(dt);
          dlEl.appendChild(dd);
          count += 1;
        }}
        secEl.style.display = count > 0 ? "block" : "none";
      }}

      function markExamplesUnavailable() {{
        if (exampleSelect.options.length > 0) {{
          exampleSelect.options[0].textContent = "Examples are unavailable";
        }}
        exampleSelect.disabled = true;
        classifyExampleBtn.disabled = true;
      }}

      async function loadExamples() {{
        try {{
          const resp = await fetch("/examples");
          if (!resp.ok) {{
            markExamplesUnavailable();
            return;
          }}
          const items = await resp.json();
          if (!Array.isArray(items) || items.length === 0) {{
            markExamplesUnavailable();
            return;
          }}
          for (const item of items) {{
            examplesById[item.id] = item;
            const opt = document.createElement("option");
            opt.value = item.id;
            opt.textContent = item.title;
            exampleSelect.appendChild(opt);
          }}
        }} catch (_err) {{
          markExamplesUnavailable();
        }}
      }}

      exampleSelect.addEventListener("change", function () {{
        const item = examplesById[exampleSelect.value];
        if (!item) {{
          selectedSentDate = null;
          return;
        }}
        populateExample(item);
      }});

      classifyExampleBtn.addEventListener("click", function () {{
        const item = examplesById[exampleSelect.value];
        if (!item) {{
          showError("Please choose an example from the dropdown first.");
          return;
        }}
        populateExample(item);
        runClassify();
      }});

      async function runClassify() {{
        clearError();

        let parsedHeaders = {{}};
        const rawHeaders = headersInput.value.trim();
        if (rawHeaders) {{
          try {{
            const obj = JSON.parse(rawHeaders);
            if (typeof obj !== "object" || obj === null || Array.isArray(obj)) {{
              showError("Headers must be a JSON object of key/value strings.");
              return;
            }}
            parsedHeaders = obj;
          }} catch (_err) {{
            showError("Headers must be valid JSON.");
            return;
          }}
        }}

        const payload = {{
          context: contextInput.value,
          from: fromInput.value,
          subject: subjectInput.value,
          body: bodyInput.value,
          headers: parsedHeaders
        }};
        if (selectedSentDate) {{
          payload.sent_date = selectedSentDate;
        }}

        classifyBtn.disabled = true;
        classifyExampleBtn.disabled = true;
        try {{
          const resp = await fetch("/classify", {{
            method: "POST",
            headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify(payload)
          }});

          if (!resp.ok) {{
            let detail = "";
            try {{
              const errData = await resp.json();
              if (typeof errData.detail === "string") {{
                detail = errData.detail;
              }}
            }} catch (_e) {{}}

            if (resp.status === 422) {{
              showError(
                "Please check your input: body is required (1-5000 chars) "
                + "and headers must be at most 20 short entries."
              );
            }} else if (resp.status === 429) {{
              showError(detail || "Rate limit reached. Please try again later.");
            }} else if (resp.status === 503) {{
              showError(
                detail || "The classifier is temporarily unavailable. Please try again later."
              );
            }} else {{
              showError(detail || "Request failed with status " + resp.status + ".");
            }}
            resultCard.style.display = "none";
            return;
          }}

          const data = await resp.json();
          const cls = data.classification;
          const dec = data.decision;

          const labelEl = document.getElementById("res-primary-label");
          labelEl.className = "label-badge label-" + String(cls.primary_label);
          labelEl.textContent = cls.primary_label;

          const confValue = Number(cls.confidence).toFixed(2);
          let confText;
          if (cls.confidence_source === "self_reported") {{
            confText = "Model's self-reported confidence: " + confValue + " (not calibrated)";
          }} else if (cls.confidence_source === "rule") {{
            confText = "Decided by a rule";
          }} else if (cls.confidence_source === "agreement") {{
            confText = "Agreement across samples: " + confValue;
          }} else {{
            confText = "Confidence: " + confValue + " (" + cls.confidence_source + ")";
          }}
          const intents = cls.intents || [];
          const metaParts = [confText];
          if (intents.length > 1) {{
            metaParts.push("All intents: " + intents.join(", "));
          }}
          document.getElementById("res-meta").textContent = metaParts.join(" · ");

          document.getElementById("res-action").textContent =
            ACTION_SENTENCES[dec.action] || dec.action;

          const reviewBox = document.getElementById("res-review-box");
          const reviewList = document.getElementById("res-review-reasons");
          reviewList.replaceChildren();
          if (dec.needs_review) {{
            const reasons = dec.review_reasons && dec.review_reasons.length > 0
              ? dec.review_reasons
              : ["Flagged for manual review."];
            for (const reason of reasons) {{
              const li = document.createElement("li");
              li.textContent = String(reason);
              reviewList.appendChild(li);
            }}
            reviewBox.style.display = "block";
          }} else {{
            reviewBox.style.display = "none";
          }}

          const flagsEl = document.getElementById("res-flags");
          flagsEl.replaceChildren();
          if (cls.injection) {{
            addBadge(flagsEl, "Prompt injection detected", true);
          }}
          if (cls.asks_for_payment_or_credentials) {{
            addBadge(flagsEl, "Asks for payment or credentials", true);
          }}
          flagsEl.style.display = flagsEl.childElementCount > 0 ? "flex" : "none";

          renderOptionalList("sec-notes", "res-notes", dec.notes);
          renderOptionalList("sec-links", "res-links", dec.display_links);

          const dropped = cls.dropped_fields || [];
          const droppedSec = document.getElementById("sec-dropped");
          if (dropped.length > 0) {{
            document.getElementById("res-dropped").textContent = dropped.join(", ");
            droppedSec.style.display = "block";
          }} else {{
            droppedSec.style.display = "none";
          }}

          renderDetails(cls.details);
          resultCard.style.display = "block";
        }} catch (_err) {{
          resultCard.style.display = "none";
          showError("Network error while contacting the server.");
        }} finally {{
          classifyBtn.disabled = false;
          classifyExampleBtn.disabled = false;
        }}
      }}

      form.addEventListener("submit", function (event) {{
        event.preventDefault();
        runClassify();
      }});

      loadExamples();
    }})();
  </script>
</body>
</html>
"""


def create_app(
    settings: Settings | None = None,
    client: LLMClient | None = None,
    *,
    clock: Callable[[], float] = time.time,
    examples_path: Path | str | None = None,
    logger: StructuredLogger | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    When ``client`` is omitted, a ``GeminiClient`` is constructed lazily on the first
    ``POST /classify`` call so missing ``GEMINI_API_KEY`` does not fail startup.
    """
    resolved_settings = settings or load_settings()
    resolved_logger = logger or get_structured_logger("replyclerk.api")
    resolved_examples_path = Path(examples_path) if examples_path is not None else None

    rate_limiter = _InMemoryRateLimiter(
        per_minute=resolved_settings.classify_per_minute,
        daily_limit=resolved_settings.demo_daily_limit,
        clock=clock,
    )
    client_lock = threading.Lock()
    lazy_client: LLMClient | None = client

    def _get_llm_client() -> LLMClient:
        nonlocal lazy_client
        if lazy_client is not None:
            return lazy_client
        with client_lock:
            if lazy_client is None:
                if not resolved_settings.gemini_api_key:
                    raise HTTPException(status_code=503, detail=_UNAVAILABLE_DETAIL)
                try:
                    lazy_client = GeminiClient(resolved_settings)
                except ValueError as exc:
                    raise HTTPException(status_code=503, detail=_UNAVAILABLE_DETAIL) from exc
            return lazy_client

    demo_html = _render_demo_html(resolved_settings)

    fastapi_app = FastAPI(title="ReplyClerk", version="0.1.0")

    @fastapi_app.get("/", response_class=HTMLResponse)
    def demo_page() -> HTMLResponse:
        return HTMLResponse(content=demo_html)

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", prompt_version=PROMPT_VERSION)

    @fastapi_app.get("/examples", response_model=list[ExampleItem])
    def examples() -> list[ExampleItem]:
        try:
            return _load_demo_examples(resolved_examples_path)
        except (OSError, ValueError) as exc:
            resolved_logger.log_event(
                "examples_load_failed",
                error=type(exc).__name__,
                detail=str(exc),
            )
            return []

    @fastapi_app.post("/classify", response_model=SortResponse)
    def classify_endpoint(payload: ClassifyRequest, request: Request) -> SortResponse:
        client_ip = request.client.host if request.client is not None else "unknown"
        rate_limiter.check_and_record(client_ip)

        active_client = _get_llm_client()
        reply = ReplyInput(
            sent_date=payload.sent_date,
            context=payload.context,
            sender=payload.sender,
            subject=payload.subject,
            headers=payload.headers,
            body=payload.body,
        )
        try:
            return sort_reply(
                reply,
                active_client,
                resolved_settings,
                logger=resolved_logger,
            )
        except LLMUnavailableError as exc:
            raise HTTPException(status_code=503, detail=_UNAVAILABLE_DETAIL) from exc

    return fastapi_app


app = create_app()
