"""Logging configuration with automatic secret redaction."""

from __future__ import annotations

import logging
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_QUERY_SECRET_RE = re.compile(
    r"((?:app_id|app_key|api_key|key)=)([^&\s'\"]+)",
    re.IGNORECASE,
)
_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{20,}")
_STRIPPED_URL_PARAMS = frozenset(
    {"app_id", "app_key", "api_key", "key", "token", "secret", "utm_source"}
)


def sanitize_public_url(url: str) -> str:
    """Allow only http(s) URLs and strip credential/identifier query parameters."""
    stripped = url.strip()
    if not stripped.startswith(("https://", "http://")):
        return ""
    parts = urlsplit(stripped)
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in _STRIPPED_URL_PARAMS
    ]
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(filtered_query), parts.fragment)
    )


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact API keys and credentials from URLs, logs, and exception strings."""
    if not text:
        return text
    redacted = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", text)
    redacted = _GOOGLE_KEY_RE.sub("[REDACTED]", redacted)
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


class SecretRedactingFilter(logging.Filter):
    """Logging filter that redacts credentials from log messages and arguments."""

    def __init__(self, secrets: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._secrets = secrets

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_secrets(record.getMessage(), self._secrets)
        record.args = None
        return True


def setup_logging(level: str = "INFO", secrets: tuple[str, ...] = ()) -> None:
    """Configure root logging with secret redaction and quiet HTTP client loggers."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    redactor = SecretRedactingFilter(secrets)
    root = logging.getLogger()
    for handler in root.handlers:
        handler.addFilter(redactor)

    # Adzuna puts credentials in URL query parameters; suppress verbose HTTP logs.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
