"""Application configuration, read from environment variables (.env supported)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_name: str = "Nanded City AI"
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip())
    groq_base_url: str = field(
        default_factory=lambda: os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
    )
    groq_timeout_seconds: int = field(default_factory=lambda: _int("GROQ_TIMEOUT_SECONDS", 20))

    # --- Hosted LLMs. Primary: answers most questions. Secondary: tricky questions, and a backup when the primary
    #     fails. Each is "groq" (openai/gpt-oss-120b) or "openrouter" (Gemma 4 26B A4B, free); "" = none. ---
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq").strip().lower())
    llm_secondary_provider: str = field(
        default_factory=lambda: os.getenv("LLM_SECONDARY_PROVIDER", "openrouter").strip().lower()
    )
    openrouter_api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "").strip())
    openrouter_model: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_MODEL", "google/gemma-4-26b-a4b-it:free").strip()
    )
    openrouter_base_url: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    )
    # Gemma 4 thinking before it answers: off, low, medium (default, for tricky questions) or high.
    openrouter_reasoning: str = field(default_factory=lambda: os.getenv("OPENROUTER_REASONING", "medium").strip().lower())
    llm_timeout_seconds: int = field(default_factory=lambda: _int("LLM_TIMEOUT_SECONDS", 30))
    # Native tool calling for question understanding (falls back to the JSON plan when the model returns no tools).
    llm_tool_calling: bool = field(default_factory=lambda: _bool("LLM_TOOL_CALLING", True))
    # "when_needed": simple one-line questions the rules recognise are answered without a model call.
    # "always": every message goes through the model first (more calls).
    llm_planner_mode: str = field(default_factory=lambda: os.getenv("LLM_PLANNER_MODE", "when_needed").strip().lower())
    # Usage guard per provider: this app stops calling a model at these counts (0 = no limit of that kind).
    groq_max_requests_per_minute: int = field(default_factory=lambda: _int("GROQ_MAX_REQUESTS_PER_MINUTE", 25))
    groq_max_requests_per_day: int = field(default_factory=lambda: _int("GROQ_MAX_REQUESTS_PER_DAY", 900))
    openrouter_max_requests_per_minute: int = field(
        default_factory=lambda: _int("OPENROUTER_MAX_REQUESTS_PER_MINUTE", 15))
    openrouter_max_requests_per_day: int = field(default_factory=lambda: _int("OPENROUTER_MAX_REQUESTS_PER_DAY", 50))
    # Both providers together, per calendar month.
    llm_max_requests_per_month: int = field(default_factory=lambda: _int("LLM_MAX_REQUESTS_PER_MONTH", 2000))
    llm_usage_collection: str = field(
        default_factory=lambda: os.getenv("MONGODB_LLM_USAGE_COLLECTION", "NC_AI_LLM_Usage").strip()
    )
    frontend_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip()
            for o in os.getenv("FRONTEND_ORIGIN", "http://localhost:3000").split(",")
            if o.strip()
        )
    )
    data_file: Path = field(
        default_factory=lambda: Path(os.getenv("CUSTOMER_DATA_FILE", BASE_DIR / "data" / "customer_demo.json"))
    )
    max_message_length: int = field(default_factory=lambda: _int("MAX_MESSAGE_LENGTH", 1000))
    rate_limit_per_minute: int = field(default_factory=lambda: _int("RATE_LIMIT_PER_MINUTE", 30))

    # --- MongoDB (the customer collection is only ever read) ---
    mongodb_uri: str = field(default_factory=lambda: os.getenv("MONGODB_URI", "mongodb://localhost:27017/").strip())
    mongodb_database: str = field(default_factory=lambda: os.getenv("MONGODB_DATABASE", "NC_sample_Data").strip())
    mongodb_collection: str = field(
        default_factory=lambda: os.getenv("MONGODB_COLLECTION", "NC_sample_Data_collection").strip()
    )
    conversations_collection: str = field(
        default_factory=lambda: os.getenv("MONGODB_CONVERSATIONS_COLLECTION", "NC_AI_Conversations").strip()
    )
    sessions_collection: str = field(
        default_factory=lambda: os.getenv("MONGODB_SESSIONS_COLLECTION", "NC_AI_Sessions").strip()
    )
    mongodb_timeout_ms: int = field(default_factory=lambda: _int("MONGODB_TIMEOUT_MS", 4000))
    # Question learning: what customers ask (masked patterns, no customer ids) and admin-approved intent mappings.
    question_log_collection: str = field(
        default_factory=lambda: os.getenv("MONGODB_QUESTION_LOG_COLLECTION", "NC_AI_Question_Log").strip()
    )
    intent_examples_collection: str = field(
        default_factory=lambda: os.getenv("MONGODB_INTENT_EXAMPLES_COLLECTION", "NC_AI_Intent_Examples").strip()
    )
    # Admin review page. Empty ADMIN_KEY = the admin area is switched off.
    admin_key: str = field(default_factory=lambda: os.getenv("ADMIN_KEY", "").strip())
    admin_session_hours: int = field(default_factory=lambda: _int("ADMIN_SESSION_HOURS", 8))

    # --- Login / OTP ---
    demo_mode: bool = field(default_factory=lambda: _bool("DEMO_MODE", True))
    demo_otp: str = field(default_factory=lambda: os.getenv("DEMO_OTP", "1234").strip())
    otp_max_attempts: int = field(default_factory=lambda: _int("OTP_MAX_ATTEMPTS", 5))
    otp_resend_seconds: int = field(default_factory=lambda: _int("OTP_RESEND_SECONDS", 30))
    login_challenge_minutes: int = field(default_factory=lambda: _int("LOGIN_CHALLENGE_MINUTES", 10))
    auth_rate_limit_per_minute: int = field(default_factory=lambda: _int("AUTH_RATE_LIMIT_PER_MINUTE", 20))
    session_hours: int = field(default_factory=lambda: _int("SESSION_HOURS", 12))
    cookie_secure: bool = field(default_factory=lambda: _bool("COOKIE_SECURE", False))
    cookie_samesite: str = field(default_factory=lambda: os.getenv("COOKIE_SAMESITE", "lax").strip().lower())
    trust_proxy: bool = field(default_factory=lambda: _bool("TRUST_PROXY", False))

    def provider(self, name: Optional[str] = None) -> "Provider":
        """Connection details for a provider (default: the primary)."""
        name = (name or self.llm_provider).strip().lower()
        if name == "openrouter":
            return Provider("openrouter", self.openrouter_api_key, self.openrouter_model, self.openrouter_base_url,
                            self.openrouter_max_requests_per_minute, self.openrouter_max_requests_per_day)
        if name == "groq":
            return Provider("groq", self.groq_api_key, self.groq_model, self.groq_base_url,
                            self.groq_max_requests_per_minute, self.groq_max_requests_per_day)
        return Provider(name, "", "", "", 0, 0)

    @property
    def llm_model(self) -> str:
        return self.provider().model

    @property
    def llm_free_model_only(self) -> bool:
        return all(self.provider(n).free_model_only for n in (self.llm_provider, self.llm_secondary_provider) if n)

    @property
    def llm_configured(self) -> bool:
        return self.provider().configured

    @property
    def llm_secondary_configured(self) -> bool:
        return bool(self.llm_secondary_provider) and self.llm_secondary_provider != self.llm_provider and \
            self.provider(self.llm_secondary_provider).configured


@dataclass(frozen=True)
class Provider:
    name: str
    api_key: str
    model: str
    base_url: str
    max_per_minute: int
    max_per_day: int

    @property
    def free_model_only(self) -> bool:
        """OpenRouter: only a ":free" model is ever called, so no request can be billed (no paid fallback)."""
        return self.name != "openrouter" or self.model.endswith(":free")

    @property
    def configured(self) -> bool:
        return (self.name in ("openrouter", "groq") and bool(self.api_key) and not self.api_key.startswith("your_")
                and bool(self.model) and self.free_model_only)


settings = Settings()
