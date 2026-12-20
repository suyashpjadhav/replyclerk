# Deploying ReplyClerk on Render

This repository includes a [render.yaml](render.yaml) Blueprint for deploying the FastAPI demo on Render's free tier.

## Deploy from `render.yaml`

1. Push this repository to GitHub.
2. In the Render Dashboard, choose **New +** -> **Blueprint** and connect the repository.
3. Render will detect `render.yaml` and create the `replyclerk` web service using Python 3.12, `pip install .`, and `/health` as the health check path.

## Set `GEMINI_API_KEY`

`GEMINI_API_KEY` is declared with `sync: false` in `render.yaml` so no secret is stored in Git.

1. Before or right after creating the Blueprint, open the `replyclerk` service in the Render Dashboard.
2. Go to **Environment** and set `GEMINI_API_KEY` to your Google Gemini API key.
3. Trigger a deploy (or save changes) if the service started without the key. Note that `/health` and `/` still respond without `GEMINI_API_KEY`, while `POST /classify` returns `503` until the key is set.

## Operational notes

- **Free-plan cold starts:** Render's free web service spins down when idle, so the first request after an idle period can take tens of seconds.
- **In-memory, per-instance rate limits:** `CLASSIFY_PER_MINUTE` (default `10`) and `DEMO_DAILY_LIMIT` (default `200`, UTC day) are stored in process memory on a single instance. Restarting or scaling to multiple instances resets or splits those counters.
- **IP spoofing and quota protection:** The start command uses `--proxy-headers --forwarded-allow-ips="*"` behind Render's proxy. Because `X-Forwarded-For` headers can be spoofed, the per-IP minute limit is only a soft deterrent; `DEMO_DAILY_LIMIT` is the real global quota protection.
