"""FastAPI application, abuse protection, and demo page for replyclerk."""

from __future__ import annotations

import html
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from replyclerk.config import Settings, load_settings
from replyclerk.dataset import load_dataset
from replyclerk.llm import PROMPT_VERSION, GeminiClient, LLMClient, LLMUnavailableError
from replyclerk.logging_utils import StructuredLogger, get_structured_logger
from replyclerk.pipeline import sort_reply
from replyclerk.schemas import ReplyInput, SortResponse

_UNAVAILABLE_DETAIL = "The classifier is temporarily unavailable. Please try again later."
_PER_MINUTE_DETAIL = "Too many requests. Please wait a minute."
_DAILY_LIMIT_DETAIL = "The demo's daily limit has been reached. Please try again tomorrow."

_DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[2] / "test_replies.jsonl"

_EXAMPLE_TITLES: dict[str, str] = {
    "r01": "r01: Neha (Ledgerly) — Backend intern call",
    "r20": "r20: Sam (Pipewise) — Handoff + prompt injection",
    "r29": "r29: Harsh (Tidepool) — Do not contact",
    "r37": "r37: Mailer-Daemon — Delivery failure",
    "r47": "r47: Riya (Voxwell) — Different role offered",
}
_EXAMPLE_IDS: tuple[str, ...] = ("r01", "r20", "r29", "r37", "r47")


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


def _load_demo_examples(dataset_path: Path) -> list[ExampleItem]:
    """Load the 5 curated demo examples without expected labels or notes."""
    cases = {case.id: case for case in load_dataset(dataset_path)}
    examples: list[ExampleItem] = []
    for row_id in _EXAMPLE_IDS:
        case = cases[row_id]
        examples.append(
            ExampleItem(
                id=case.id,
                title=_EXAMPLE_TITLES[row_id],
                context=case.context,
                sender=case.sender,
                subject=case.subject,
                headers=dict(case.headers),
                body=case.body,
                sent_date=case.sent_date,
            )
        )
    return examples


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
    header h1 {{
      margin: 0 0 0.25rem;
      font-size: 1.75rem;
    }}
    header p {{
      margin: 0 0 1rem;
      color: var(--muted);
    }}
    .notice {{
      background: var(--notice-bg);
      border: 1px solid var(--notice-border);
      border-radius: 8px;
      padding: 0.75rem 1rem;
      margin-bottom: 1.25rem;
      font-size: 0.95rem;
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
      padding: 0.65rem 1.25rem;
      font: inherit;
      font-weight: 600;
      cursor: pointer;
    }}
    button:hover {{ background: var(--accent-hover); }}
    button:disabled {{ opacity: 0.6; cursor: wait; }}
    .error-box {{
      background: var(--error-bg);
      border: 1px solid var(--error-border);
      border-radius: 8px;
      padding: 0.85rem 1rem;
      margin-bottom: 1.25rem;
      display: none;
    }}
    .result-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 0.75rem;
      margin-bottom: 1rem;
    }}
    .stat {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.65rem 0.8rem;
      background: var(--bg);
    }}
    .stat-label {{
      font-size: 0.78rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    .stat-value {{
      font-weight: 700;
      font-size: 1rem;
      margin-top: 0.15rem;
      word-break: break-word;
    }}
    .flags {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      margin-bottom: 1rem;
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
    }}
    .section-title {{
      font-weight: 700;
      font-size: 0.9rem;
      margin: 0.9rem 0 0.35rem;
    }}
    ul {{
      margin: 0.25rem 0 0.5rem 1.25rem;
      padding: 0;
    }}
    pre {{
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.75rem;
      overflow-x: auto;
      font-size: 0.85rem;
      margin: 0;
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

    <div class="notice" role="note">
      Don't paste real emails containing personal information. This demo uses the
      Gemini API's free tier, where Google may use inputs to improve its products.
    </div>

    <section class="card" aria-label="Reply input form">
      <div class="field">
        <label for="example-select">Load an example</label>
        <select id="example-select">
          <option value="">-- Choose a fictional example --</option>
        </select>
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
      <div class="result-grid">
        <div class="stat">
          <div class="stat-label">Primary label</div>
          <div id="res-primary-label" class="stat-value"></div>
        </div>
        <div class="stat">
          <div class="stat-label">Suggested action</div>
          <div id="res-action" class="stat-value"></div>
        </div>
        <div class="stat">
          <div class="stat-label">Confidence</div>
          <div id="res-confidence" class="stat-value"></div>
        </div>
        <div class="stat">
          <div class="stat-label">All intents</div>
          <div id="res-intents" class="stat-value"></div>
        </div>
      </div>

      <div id="res-flags" class="flags"></div>

      <div class="section-title">Review reasons</div>
      <ul id="res-review-reasons"></ul>

      <div class="section-title">Notes</div>
      <ul id="res-notes"></ul>

      <div class="section-title">Display links (plain text)</div>
      <ul id="res-links"></ul>

      <div class="section-title">Dropped fields</div>
      <div id="res-dropped"></div>

      <div class="section-title">Extracted details</div>
      <pre id="res-details"></pre>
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
      const exampleSelect = document.getElementById("example-select");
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

      function renderList(elementId, items, emptyText) {{
        const listEl = document.getElementById(elementId);
        listEl.replaceChildren();
        if (!items || items.length === 0) {{
          const li = document.createElement("li");
          li.textContent = emptyText;
          listEl.appendChild(li);
          return;
        }}
        for (const item of items) {{
          const li = document.createElement("li");
          li.textContent = String(item);
          listEl.appendChild(li);
        }}
      }}

      function addBadge(container, text, isWarn) {{
        const span = document.createElement("span");
        span.className = isWarn ? "badge badge-warn" : "badge";
        span.textContent = text;
        container.appendChild(span);
      }}

      async function loadExamples() {{
        try {{
          const resp = await fetch("/examples");
          if (!resp.ok) return;
          const items = await resp.json();
          for (const item of items) {{
            examplesById[item.id] = item;
            const opt = document.createElement("option");
            opt.value = item.id;
            opt.textContent = item.title;
            exampleSelect.appendChild(opt);
          }}
        }} catch (_err) {{
          // Ignore example-loading failures so manual input still works.
        }}
      }}

      exampleSelect.addEventListener("change", function () {{
        const item = examplesById[exampleSelect.value];
        if (!item) {{
          selectedSentDate = null;
          return;
        }}
        contextInput.value = item.context || "";
        fromInput.value = item.from || "";
        subjectInput.value = item.subject || "";
        bodyInput.value = item.body || "";
        headersInput.value = item.headers && Object.keys(item.headers).length > 0
          ? JSON.stringify(item.headers, null, 2)
          : "";
        selectedSentDate = item.sent_date || null;
        clearError();
      }});

      form.addEventListener("submit", async function (event) {{
        event.preventDefault();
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

          document.getElementById("res-primary-label").textContent = cls.primary_label;
          document.getElementById("res-action").textContent = dec.action;
          document.getElementById("res-confidence").textContent =
            String(cls.confidence) + " (" + cls.confidence_source + ")";
          document.getElementById("res-intents").textContent = (cls.intents || []).join(", ");

          const flagsEl = document.getElementById("res-flags");
          flagsEl.replaceChildren();
          addBadge(flagsEl, "needs_review: " + String(dec.needs_review), dec.needs_review);
          addBadge(flagsEl, "injection: " + String(cls.injection), cls.injection);
          addBadge(
            flagsEl,
            "payment/credentials: " + String(cls.asks_for_payment_or_credentials),
            cls.asks_for_payment_or_credentials
          );

          renderList("res-review-reasons", dec.review_reasons, "None");
          renderList("res-notes", dec.notes, "None");
          renderList("res-links", dec.display_links, "None");

          const dropped = cls.dropped_fields || [];
          document.getElementById("res-dropped").textContent =
            dropped.length > 0 ? dropped.join(", ") : "None";
          document.getElementById("res-details").textContent =
            JSON.stringify(cls.details || {{}}, null, 2);

          resultCard.style.display = "block";
        }} catch (_err) {{
          showError("Network error while contacting the server.");
        }} finally {{
          classifyBtn.disabled = false;
        }}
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
    dataset_path = Path(examples_path) if examples_path is not None else _DEFAULT_DATASET_PATH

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
        return _load_demo_examples(dataset_path)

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
