"""Regression tests for cookie authentication and credential isolation."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request
from starlette.responses import StreamingResponse

from brain.guardrails.auth_context import (
    request_auth_token,
    request_client_ip,
)
from middleware.keycloak_auth import KeycloakAuthMiddleware


TOKEN_A = "synthetic-cookie-credential-a"
TOKEN_B = "synthetic-cookie-credential-b"

USERS = {
    TOKEN_A: "synthetic-user-a",
    TOKEN_B: "synthetic-user-b",
}


class FakeSessionManager:
    async def validate_session(self, token=None, user_context=None):
        if token not in USERS:
            return {
                "valid": False,
                "error": "Synthetic invalid credential",
            }

        return {
            "valid": True,
            "user_context": {
                "user_id": USERS[token],
                "session_id": USERS[token] + "-session",
                "authenticated": True,
                "is_authenticated": True,
                "roles": ["thinklife_user"],
                "permissions": [],
            },
        }


def build_app():
    app = FastAPI()

    app.add_middleware(
        KeycloakAuthMiddleware,
        session_manager=FakeSessionManager(),
    )

    @app.post("/api/zoe/chat")
    async def normal(request: Request):
        before = request_auth_token.get()

        await asyncio.sleep(0.01)

        after = request_auth_token.get()

        return {
            "scope_matches": (
                before == after == request.state.token
            ),
            "authenticated": request.state.authenticated,
            "user_id": request.state.user_id,
        }

    @app.post("/api/zoe/chat/stream")
    async def streaming(request: Request):
        async def generate():
            for _ in range(3):
                await asyncio.sleep(0.01)

                matches = (
                    request_auth_token.get()
                    == request.state.token
                )

                yield (
                    "PASS:" + request.state.user_id + "\n"
                    if matches else "FAIL\n"
                )

        return StreamingResponse(
            generate(),
            media_type="text/plain",
        )

    return app


def send_request(headers=None):
    async def run():
        assert request_auth_token.get() is None

        transport = httpx.ASGITransport(app=build_app())

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.post(
                "/api/zoe/chat",
                headers=headers or {},
            )

        assert request_auth_token.get() is None

        return response

    return asyncio.run(run())


def assert_rejected(response):
    assert response.status_code == 401
    assert response.json() == {
        "detail": "Authentication failed"
    }
    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "cookie_name",
    ["keycloak_token", "access_token"],
)
def test_valid_cookie_authentication(cookie_name):
    response = send_request({
        "Cookie": f"{cookie_name}={TOKEN_A}",
    })

    assert response.status_code == 200
    assert response.json() == {
        "scope_matches": True,
        "authenticated": True,
        "user_id": USERS[TOKEN_A],
    }
    assert TOKEN_A not in response.text


@pytest.mark.parametrize(
    "cookie_name",
    ["keycloak_token", "access_token"],
)
@pytest.mark.parametrize(
    "cookie_value",
    ["invalid-synthetic-cookie", ""],
)
def test_invalid_cookie_rejected(cookie_name, cookie_value):
    response = send_request({
        "Cookie": f"{cookie_name}={cookie_value}",
    })

    assert_rejected(response)


def test_valid_header_takes_precedence_over_cookie():
    response = send_request({
        "Authorization": f"Bearer {TOKEN_A}",
        "Cookie": f"keycloak_token={TOKEN_B}",
    })

    assert response.status_code == 200
    assert response.json() == {
        "scope_matches": True,
        "authenticated": True,
        "user_id": USERS[TOKEN_A],
    }


@pytest.mark.parametrize(
    "authorization",
    [
        "Bearer invalid-synthetic-header",
        "Basic malformed",
        "",
    ],
)
def test_invalid_header_cannot_fall_back_to_valid_cookie(
    authorization,
):
    response = send_request({
        "Authorization": authorization,
        "Cookie": f"keycloak_token={TOKEN_A}",
    })

    assert_rejected(response)


@pytest.mark.parametrize(
    "streaming",
    [False, True],
    ids=["normal", "streaming"],
)
def test_concurrent_request_credential_isolation(streaming):
    async def run():
        assert request_auth_token.get() is None

        transport = httpx.ASGITransport(app=build_app())

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:

            async def make_request(index):
                mode = index % 3

                if mode == 0:
                    headers = {
                        "Authorization": f"Bearer {TOKEN_A}"
                    }
                    expected_user = USERS[TOKEN_A]
                elif mode == 1:
                    headers = {
                        "Cookie": f"access_token={TOKEN_B}"
                    }
                    expected_user = USERS[TOKEN_B]
                else:
                    headers = {}
                    expected_user = "anonymous"

                path = (
                    "/api/zoe/chat/stream"
                    if streaming else "/api/zoe/chat"
                )

                response = await client.post(
                    path,
                    headers=headers,
                )

                assert response.status_code == 200

                if streaming:
                    assert response.text.splitlines() == [
                        f"PASS:{expected_user}"
                    ] * 3
                else:
                    assert response.json() == {
                        "scope_matches": True,
                        "authenticated": mode != 2,
                        "user_id": expected_user,
                    }

                assert TOKEN_A not in response.text
                assert TOKEN_B not in response.text
                assert request_auth_token.get() is None

            await asyncio.wait_for(
                asyncio.gather(
                    *(make_request(i) for i in range(15))
                ),
                timeout=10,
            )

        assert request_auth_token.get() is None

    asyncio.run(run())


@pytest.mark.parametrize(
    "raise_error",
    [False, True],
    ids=["success", "exception"],
)
def test_middleware_restores_previous_credential_scope(
    raise_error,
):
    async def run():
        middleware = KeycloakAuthMiddleware(
            app=FastAPI(),
            session_manager=FakeSessionManager(),
        )

        request = Request({
            "type": "http",
            "method": "POST",
            "path": "/api/zoe/chat",
            "headers": [
                (
                    b"authorization",
                    f"Bearer {TOKEN_A}".encode(),
                ),
            ],
        })

        async def call_next(current_request):
            assert request_auth_token.get() == TOKEN_A
            assert current_request.state.token == TOKEN_A

            if raise_error:
                raise RuntimeError("Synthetic downstream failure")

            return SimpleNamespace(status_code=200)

        previous = request_auth_token.set(TOKEN_B)

        try:
            if raise_error:
                with pytest.raises(
                    RuntimeError,
                    match="Synthetic downstream failure",
                ):
                    await middleware.dispatch(request, call_next)
            else:
                response = await middleware.dispatch(
                    request, call_next
                )
                assert response.status_code == 200

            assert request_auth_token.get() == TOKEN_B

        finally:
            request_auth_token.reset(previous)

        assert request_auth_token.get() is None

    asyncio.run(run())


@pytest.mark.parametrize(
    "streaming",
    [False, True],
    ids=["normal", "streaming"],
)
def test_concurrent_client_ip_isolation(streaming):
    app = FastAPI()

    app.add_middleware(
        KeycloakAuthMiddleware,
        session_manager=FakeSessionManager(),
    )

    @app.post("/api/zoe/chat")
    async def normal(request: Request):
        before = request_client_ip.get()
        await asyncio.sleep(0.01)
        after = request_client_ip.get()

        return {
            "before": before,
            "after": after,
            "user_id": request.state.user_id,
            "credential_matches": (
                request_auth_token.get() == request.state.token
            ),
        }

    @app.post("/api/zoe/chat/stream")
    async def stream(request: Request):
        async def generate():
            for _ in range(3):
                await asyncio.sleep(0.01)

                matches = (
                    request_auth_token.get() == request.state.token
                )

                yield (
                    f"{request_client_ip.get()}|"
                    f"{request.state.user_id}|"
                    f"{matches}\n"
                )

        return StreamingResponse(
            generate(),
            media_type="text/plain",
        )

    async def run():
        assert request_client_ip.get() is None
        assert request_auth_token.get() is None

        async def make_request(index):
            expected_ip = f"192.0.2.{index + 1}"

            headers = {
                "X-Forwarded-For": f"198.51.100.{index + 1}",
                "X-Real-IP": f"203.0.113.{index + 1}",
            }

            mode = index % 3

            if mode == 0:
                headers["Authorization"] = f"Bearer {TOKEN_A}"
                expected_user = USERS[TOKEN_A]
            elif mode == 1:
                headers["Cookie"] = f"access_token={TOKEN_B}"
                expected_user = USERS[TOKEN_B]
            else:
                expected_user = "anonymous"

            transport = httpx.ASGITransport(
                app=app,
                client=(expected_ip, 12345),
            )

            path = (
                "/api/zoe/chat/stream"
                if streaming else "/api/zoe/chat"
            )

            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.post(
                    path,
                    headers=headers,
                )

            assert response.status_code == 200

            if streaming:
                assert response.text.splitlines() == [
                    f"{expected_ip}|{expected_user}|True"
                ] * 3
            else:
                assert response.json() == {
                    "before": expected_ip,
                    "after": expected_ip,
                    "user_id": expected_user,
                    "credential_matches": True,
                }

            assert TOKEN_A not in response.text
            assert TOKEN_B not in response.text
            assert request_client_ip.get() is None
            assert request_auth_token.get() is None

        await asyncio.wait_for(
            asyncio.gather(
                *(make_request(i) for i in range(15))
            ),
            timeout=10,
        )

        assert request_client_ip.get() is None
        assert request_auth_token.get() is None

    asyncio.run(run())


@pytest.mark.parametrize(
    "raise_error",
    [False, True],
    ids=["success", "exception"],
)
@pytest.mark.parametrize(
    "client_address",
    [("192.0.2.10", 12345), None],
    ids=["known-ip", "missing-ip"],
)
def test_middleware_restores_previous_ip_scope(
    raise_error, client_address
):
    async def run():
        middleware = KeycloakAuthMiddleware(
            app=FastAPI(),
            session_manager=FakeSessionManager(),
        )

        request = Request({
            "type": "http",
            "method": "POST",
            "path": "/api/zoe/chat",
            "client": client_address,
            "headers": [
                (
                    b"authorization",
                    f"Bearer {TOKEN_A}".encode(),
                ),
                (b"x-forwarded-for", b"198.51.100.10"),
                (b"x-real-ip", b"203.0.113.10"),
            ],
        })

        expected_ip = (
            client_address[0]
            if client_address is not None else None
        )

        async def call_next(current_request):
            assert request_client_ip.get() == expected_ip
            assert request_auth_token.get() == TOKEN_A
            assert current_request.state.token == TOKEN_A

            if raise_error:
                raise RuntimeError("Synthetic downstream failure")

            return SimpleNamespace(status_code=200)

        previous_token = request_auth_token.set(TOKEN_B)
        previous_ip = request_client_ip.set("192.0.2.99")

        try:
            if raise_error:
                with pytest.raises(
                    RuntimeError,
                    match="Synthetic downstream failure",
                ):
                    await middleware.dispatch(request, call_next)
            else:
                response = await middleware.dispatch(
                    request, call_next
                )

                assert response.status_code == 200

            assert request_client_ip.get() == "192.0.2.99"
            assert request_auth_token.get() == TOKEN_B

        finally:
            request_client_ip.reset(previous_ip)
            request_auth_token.reset(previous_token)

        assert request_client_ip.get() is None
        assert request_auth_token.get() is None

    asyncio.run(run())
