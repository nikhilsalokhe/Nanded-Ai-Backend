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

    @property
    def llm_configured(self) -> bool:
        return bool(self.groq_api_key) and self.groq_api_key != "your_groq_api_key"


settings = Settings()
