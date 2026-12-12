"""Request-scoped authentication credentials."""

from contextvars import ContextVar
from typing import Optional

request_auth_token: ContextVar[Optional[str]] = ContextVar(
    "request_auth_token",
    default=None,
)
