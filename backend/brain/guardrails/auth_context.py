"""Request-scoped authentication and client network context."""

from contextvars import ContextVar
from typing import Optional

request_auth_token: ContextVar[Optional[str]] = ContextVar(
    "request_auth_token",
    default=None,
)

request_client_ip: ContextVar[Optional[str]] = ContextVar(
    "request_client_ip",
    default=None,
)
