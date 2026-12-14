"""One-time-password providers.

Demo mode (DEMO_MODE=true) accepts the fixed DEMO_OTP and sends no SMS. Production OTP is a separate
provider that must be implemented against a real SMS gateway; until then, login is refused when
demo mode is off, so the fixed code can never work outside demo mode.
"""
from __future__ import annotations

import hmac
from typing import Protocol

from config import settings


class OtpUnavailable(Exception):
    """No OTP provider is configured for this environment."""


class OtpProvider(Protocol):
    is_demo: bool

    def send(self, mobile: str) -> None: ...

    def verify(self, mobile: str, code: str) -> bool: ...


class DemoOtpProvider:
    is_demo = True

    def send(self, mobile: str) -> None:  # no SMS in demo mode
        return None

    def verify(self, mobile: str, code: str) -> bool:
        return bool(settings.demo_otp) and hmac.compare_digest(code.strip(), settings.demo_otp)


class UnconfiguredOtpProvider:
    """Placeholder for the production SMS provider (not part of this phase)."""

    is_demo = False

    def send(self, mobile: str) -> None:
        raise OtpUnavailable("SMS OTP is not configured")

    def verify(self, mobile: str, code: str) -> bool:
        raise OtpUnavailable("SMS OTP is not configured")


def provider() -> OtpProvider:
    return DemoOtpProvider() if settings.demo_mode else UnconfiguredOtpProvider()
