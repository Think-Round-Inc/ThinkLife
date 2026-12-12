"""Regression tests for request-scoped authentication credentials."""

from dataclasses import asdict, fields
import json

import pytest
from fastapi.testclient import TestClient

import main
import brain.providers as providers_pkg

from brain.guardrails.session_manager import SessionManager
from brain.guardrails.security_manager import SecurityManager
from brain.guardrails.auth_context import request_auth_token
from brain.specs.core_specs import UserContext
from brain.cortex.workflow_engine import WorkflowEngine


TEST_TOKEN = "synthetic-regression-auth-credential"
TEST_USER = "jwt-regression-user"


class FakeProvider:
    name = "openai"

    async def initialize(self):
        return True

    async def close(self):
        pass

    async def health_check(self):
        return {"healthy": True}

    async def generate_response(self, messages, **kwargs):
        return {
            "success": True,
            "content": "Here is a helpful response.",
            "metadata": {},
        }

    async def stream_response(self, messages, **kwargs):
        for chunk in ["Here is", " a helpful", " response."]:
            yield chunk


@pytest.fixture
def auth_environment(monkeypatch):
    validation_calls = []
    recorded_states = []

    async def validate_session(self, token=None, user_context=None):
        if token == TEST_TOKEN:
            return {
                "valid": True,
                "user_context": {
                    "user_id": TEST_USER,
                    "session_id": "jwt-regression-session",
                    "authenticated": True,
                    "is_authenticated": True,
                    "roles": ["thinklife_user"],
                    "permissions": [],
                },
            }

        return {
            "valid": False,
            "error": "Synthetic invalid credential",
        }

    original_validate = SecurityManager.validate_user

    async def observe_validation(self, user_context, token=None):
        input_snapshot = repr(user_context)

        result = await original_validate(
            self, user_context, token=token
        )

        validation_calls.append({
            "token": token,
            "scope": request_auth_token.get(),
            "input": input_snapshot,
            "result": result,
        })

        return result

    original_record = WorkflowEngine._record_execution

    async def observe_record(self, execution_id, final_state):
        await original_record(self, execution_id, final_state)

        recorded_states.append({
            "execution_id": execution_id,
            "state": repr(self.executions[execution_id]),
        })

    monkeypatch.setattr(
        SessionManager, "validate_session", validate_session
    )

    monkeypatch.setattr(
        SecurityManager, "validate_user", observe_validation
    )

    monkeypatch.setattr(
        WorkflowEngine, "_record_execution", observe_record
    )

    monkeypatch.setattr(
        providers_pkg,
        "create_provider",
        lambda t, c: FakeProvider(),
    )

    return validation_calls, recorded_states


def test_user_context_excludes_raw_credentials():
    context = UserContext(
        user_id=TEST_USER,
        session_id="jwt-regression-session",
        is_authenticated=True,
        roles=["thinklife_user"],
    )

    credential_fields = {"token", "access_token", "keycloak_token"}

    assert credential_fields.isdisjoint(
        field.name for field in fields(UserContext)
    )

    assert credential_fields.isdisjoint(asdict(context))


@pytest.mark.parametrize(
    "path",
    ["/api/brain", "/api/zoe/chat"],
)
def test_authenticated_normal_execution(auth_environment, path):
    calls, records = auth_environment

    body = {
        "message": "Hello",
        "session_id": "jwt-regression-normal",
        "user_context": {
            "user_id": "spoofed-user",
            "roles": ["spoofed-admin"],
            "token": "untrusted-client-token",
        },
    }

    if path == "/api/brain":
        body["application"] = "general"

    with TestClient(main.app) as client:
        response = client.post(
            path,
            json=body,
            headers={
                "Authorization": f"Bearer {TEST_TOKEN}"
            },
        )

    assert response.status_code == 200
    assert response.json()["success"] is True

    assert calls
    assert records

    for call in calls:
        assert call["token"] == TEST_TOKEN
        assert call["scope"] == TEST_TOKEN
        assert TEST_TOKEN not in call["input"]
        assert "untrusted-client-token" not in call["input"]

        assert call["result"]["valid"] is True

        trusted = call["result"]["user_context"]

        assert trusted["user_id"] == TEST_USER
        assert trusted["roles"] == ["thinklife_user"]

    for record in records:
        assert TEST_TOKEN not in record["state"]
        assert "untrusted-client-token" not in record["state"]

    assert TEST_TOKEN not in response.text


def test_authenticated_streaming_execution(auth_environment):
    calls, records = auth_environment

    with TestClient(main.app) as client:
        response = client.post(
            "/api/zoe/chat/stream",
            json={
                "message": "Hello",
                "session_id": "jwt-regression-stream",
            },
            headers={
                "Authorization": f"Bearer {TEST_TOKEN}"
            },
        )

    assert response.status_code == 200

    frames = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]

    assert any(frame["type"] == "chunk" for frame in frames)
    assert any(frame["type"] == "done" for frame in frames)
    assert not any(frame["type"] == "error" for frame in frames)

    assert calls
    assert records

    for call in calls:
        assert call["token"] == TEST_TOKEN
        assert call["scope"] == TEST_TOKEN
        assert TEST_TOKEN not in call["input"]
        assert call["result"]["valid"] is True

    for record in records:
        assert TEST_TOKEN not in record["state"]

    assert TEST_TOKEN not in response.text


def test_anonymous_execution_ignores_spoofed_roles(auth_environment):
    calls, records = auth_environment

    with TestClient(main.app) as client:
        response = client.post(
            "/api/brain",
            json={
                "application": "general",
                "message": "Hello",
                "session_id": "jwt-regression-anonymous",
                "user_context": {
                    "authenticated": True,
                    "is_authenticated": True,
                    "user_id": "spoofed-user",
                    "roles": ["thinklife_user"],
                    "token": TEST_TOKEN,
                },
            },
        )

    assert response.status_code == 200
    assert response.json()["success"] is True

    assert calls
    assert records

    for call in calls:
        assert call["token"] is None
        assert call["scope"] is None
        assert TEST_TOKEN not in call["input"]
        assert call["result"]["valid"] is True

        trusted = call["result"]["user_context"]

        assert trusted["user_id"] == "anonymous"
        assert trusted["roles"] == []
        assert trusted["is_authenticated"] is False

    for record in records:
        assert TEST_TOKEN not in record["state"]


@pytest.mark.parametrize(
    "path",
    [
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
    ],
)
@pytest.mark.parametrize(
    "authorization",
    [
        "Bearer invalid-synthetic-token",
        "Basic malformed",
        "",
    ],
)
def test_invalid_credentials_rejected_before_execution(
    auth_environment, path, authorization
):
    calls, records = auth_environment

    body = {
        "message": "Hello",
        "application": "general",
    }

    with TestClient(main.app) as client:
        response = client.post(
            path,
            json=body,
            headers={"Authorization": authorization},
        )

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Authentication failed"
    }
    assert response.headers["WWW-Authenticate"] == "Bearer"

    assert not calls
    assert not records
