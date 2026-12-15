"""
Keycloak Authentication Middleware
Extracts and validates Keycloak tokens from requests
"""

import logging
from typing import Optional, Dict, Any
from fastapi import Request
from starlette.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from brain.guardrails import SessionManager
from brain.guardrails.auth_context import (
    request_auth_token,
    request_client_ip,
)

logger = logging.getLogger(__name__)


def extract_token_from_header(request: Request) -> Optional[str]:
    authorization = request.headers.get("Authorization")
    if authorization and authorization.startswith("Bearer "):
        return authorization[7:]
    return None


def extract_token_from_cookie(request: Request) -> Optional[str]:
    return request.cookies.get("keycloak_token") or request.cookies.get("access_token")


class KeycloakAuthMiddleware(BaseHTTPMiddleware):
    """Middleware to extract and validate Keycloak tokens"""
    
    def __init__(self, app, session_manager: Optional[SessionManager] = None):
        super().__init__(app)
        self.session_manager = session_manager or SessionManager()
        self.public_paths = [
            "/health",
            "/healthz",
            "/api/health",
            "/api/brain/health",
            "/api/zoe/health",
            "/docs",
            "/openapi.json",
            "/redoc",
        ]
    
    async def dispatch(self, request: Request, call_next):
        if any(request.url.path.startswith(path) for path in self.public_paths):
            return await call_next(request)
        
        processing_paths = {
            "/api/brain",
            "/api/zoe/chat",
            "/api/zoe/chat/stream",
            "/api/chat",
            "/api/healing-rooms",
            "/api/inside-our-ai",
            "/api/compliance",
            "/api/exterior-spaces",
            "/api/chatbot",
            "/api/general",
        }

        strict_credentials = (
            request.method == "POST"
            and request.url.path.rstrip("/") in processing_paths
        )

        if strict_credentials:
            authorization = request.headers.get("Authorization")
            credentials_supplied = (
                authorization is not None
                or "keycloak_token" in request.cookies
                or "access_token" in request.cookies
            )

            if authorization is not None:
                token = extract_token_from_header(request)
            else:
                token = extract_token_from_cookie(request)

            if credentials_supplied and (
                not isinstance(token, str)
                or not token.strip()
            ):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Authentication failed"},
                    headers={"WWW-Authenticate": "Bearer"},
                )
        else:
            token = (
                extract_token_from_header(request)
                or extract_token_from_cookie(request)
            )

        user_context = {}
        
        if token:
            result = await self.session_manager.validate_session(token)
            if result["valid"]:
                user_context = result["user_context"]
                # logger.debug(f"Auth success for {user_context.get('user_id')}")
            else:
                if strict_credentials:
                    logger.info("Authentication failed")
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Authentication failed"},
                        headers={"WWW-Authenticate": "Bearer"},
                    )

                logger.info(f"Auth invalid: {result.get('error')}")
        
        request.state.user_context = user_context
        request.state.authenticated = user_context.get("authenticated", False)
        request.state.user_id = user_context.get("user_id", "anonymous")
        request.state.token = token
        
        credential_scope = request_auth_token.set(token)
        client = request.client
        client_ip_scope = request_client_ip.set(
            client.host if client is not None else None
        )
        try:
            return await call_next(request)
        finally:
            request_client_ip.reset(client_ip_scope)
            request_auth_token.reset(credential_scope)


def get_user_context(request: Request) -> Dict[str, Any]:
    return getattr(request.state, "user_context", {})

def get_user_id(request: Request) -> str:
    return getattr(request.state, "user_id", "anonymous")

def is_authenticated(request: Request) -> bool:
    return getattr(request.state, "authenticated", False)
