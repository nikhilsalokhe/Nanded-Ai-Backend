"""Application configuration, read from environment variables (.env supported)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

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
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip())
    groq_base_url: str = field(
        default_factory=lambda: os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
    )
    groq_timeout_seconds: int = field(default_factory=lambda: _int("GROQ_TIMEOUT_SECONDS", 20))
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

    @property
    def llm_configured(self) -> bool:
        return bool(self.groq_api_key) and self.groq_api_key != "your_groq_api_key"


settings = Settings()
