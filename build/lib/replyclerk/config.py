"""Configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    """Runtime settings for replyclerk."""

    model_config = ConfigDict(frozen=True)

    gemini_api_key: str | None = None
    llm_model: str = "gemini-3.5-flash-lite"
    llm_fallback_model: str = "gemini-3.1-flash-lite"
    llm_rpm: int = Field(default=5, ge=1)
    review_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    samples: int = Field(default=1, ge=1)
    target_roles: str = ""
    classify_per_minute: int = Field(default=10, ge=1)
    demo_daily_limit: int = Field(default=200, ge=1)
    llm_cache_dir: str = ".cache/llm"


def load_settings(env_file: Path | str | None = None) -> Settings:
    """Load settings from environment variables and an optional .env file."""
    load_dotenv(dotenv_path=env_file)

    raw_key = os.getenv("GEMINI_API_KEY")
    gemini_api_key = raw_key.strip() if raw_key and raw_key.strip() else None

    return Settings(
        gemini_api_key=gemini_api_key,
        llm_model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"),
        llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", "gemini-3.1-flash-lite"),
        llm_rpm=int(os.getenv("LLM_RPM", "5")),
        review_threshold=float(os.getenv("REVIEW_THRESHOLD", "0.7")),
        samples=int(os.getenv("SAMPLES", "1")),
        target_roles=os.getenv("TARGET_ROLES", ""),
        classify_per_minute=int(os.getenv("CLASSIFY_PER_MINUTE", "10")),
        demo_daily_limit=int(os.getenv("DEMO_DAILY_LIMIT", "200")),
        llm_cache_dir=os.getenv("LLM_CACHE_DIR", ".cache/llm"),
    )
