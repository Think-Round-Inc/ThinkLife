"""Endpoint regression tests for anonymous IP rate limits."""

import json

import pytest
from fastapi.testclient import TestClient

import main
import brain.providers as providers_pkg

from brain.guardrails.security_manager import SecurityManager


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
def rate_environment(monkeypatch):
    decisions = []
    original_check = SecurityManager.check_rate_limit

    def observe_check(self, user_id, user_context=None):
        original_config = self.config

        test_config = dict(original_config)
        test_config["rate_limiting"] = {
            **original_config.get("rate_limiting", {}),
            "enabled": True,
            "max_requests_per_minute": 2,
            "max_requests_per_hour": 1000,
        }

        self.config = test_config

        try:
            allowed = original_check(
                self, user_id, user_context
            )
        finally:
            self.config = original_config

        decisions.append({
            "manager": self,
            "user_id": user_id,
            "session_id": (user_context or {}).get("session_id"),
            "allowed": allowed,
        })

        return allowed

    monkeypatch.setattr(
        SecurityManager,
        "check_rate_limit",
        observe_check,
    )

    monkeypatch.setattr(
        providers_pkg,
        "create_provider",
        lambda t, c: FakeProvider(),
    )

    return decisions


def send_request(client, path, session_id):
    return client.post(
        path,
        json={
            "message": "Hello",
            "session_id": session_id,
        },
    )


def assert_success(response, path):
    assert response.status_code == 200

    if path == "/api/zoe/chat/stream":
        frames = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]

        assert any(
            frame["type"] == "chunk" for frame in frames
        )
        assert any(
            frame["type"] == "done" for frame in frames
        )
        assert not any(
            frame["type"] == "error" for frame in frames
        )
    else:
        assert response.json()["success"] is True


def assert_denied(response, path):
    if path == "/api/zoe/chat/stream":
        assert response.status_code == 200

        frames = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]

        assert any(
            frame["type"] == "error" for frame in frames
        )
        assert not any(
            frame["type"] == "chunk" for frame in frames
        )
    else:
        assert response.status_code in {200, 429}

        if response.status_code == 200:
            assert response.json()["success"] is False


@pytest.mark.parametrize(
    "path",
    [
        "/api/zoe/chat",
        "/api/zoe/chat/stream",
    ],
)
def test_anonymous_ips_have_independent_endpoint_quotas(
    rate_environment, path
):
    decisions = rate_environment

    with TestClient(main.app, client=("192.0.2.10", 50000)) as client:
        for _ in range(2):
            response = send_request(
                client, path, "rate-session-a"
            )
            assert_success(response, path)

        denied = send_request(
            client, path, "rate-session-a"
        )
        assert_denied(denied, path)

        rotated = send_request(
            client, path, "rate-session-b"
        )
        assert_denied(rotated, path)

        other_client = TestClient(
            main.app, client=("192.0.2.20", 50000)
        )
        try:
            independent = send_request(
                other_client, path, "rate-session-b"
            )
            assert_success(independent, path)

            same_session = send_request(
                other_client, path, "rate-session-a"
            )
            assert_success(same_session, path)

            exhausted = send_request(
                other_client, path, "rate-session-c"
            )
            assert_denied(exhausted, path)
        finally:
            other_client.close()

    assert len(decisions) == 7

    assert [
        item["allowed"] for item in decisions
    ] == [True, True, False, False, True, True, False]

    assert [
        item["session_id"] for item in decisions
    ] == [
        "rate-session-a",
        "rate-session-a",
        "rate-session-a",
        "rate-session-b",
        "rate-session-b",
        "rate-session-a",
        "rate-session-c",
    ]

    assert all(
        item["user_id"] == "anonymous"
        for item in decisions
    )


@pytest.mark.parametrize(
    "first_path,second_path",
    [
        ("/api/zoe/chat", "/api/zoe/chat/stream"),
        ("/api/zoe/chat/stream", "/api/zoe/chat"),
    ],
)
def test_normal_and_streaming_share_ip_quota(
    rate_environment, first_path, second_path
):
    decisions = rate_environment

    with TestClient(main.app, client=("192.0.2.10", 50000)) as client:
        first = send_request(
            client, first_path, "shared-rate-session"
        )
        assert_success(first, first_path)

        second = send_request(
            client, second_path, "shared-rate-session"
        )
        assert_success(second, second_path)

        denied = send_request(
            client, second_path, "shared-rate-session"
        )
        assert_denied(denied, second_path)

        rotated = send_request(
            client, first_path, "independent-rate-session"
        )
        assert_denied(rotated, first_path)

        other_client = TestClient(
            main.app, client=("192.0.2.20", 50000)
        )
        try:
            independent = send_request(
                other_client, first_path, "independent-rate-session"
            )
            assert_success(independent, first_path)

            same_session = send_request(
                other_client, second_path, "shared-rate-session"
            )
            assert_success(same_session, second_path)

            exhausted = send_request(
                other_client, first_path, "another-rate-session"
            )
            assert_denied(exhausted, first_path)
        finally:
            other_client.close()

    assert len(decisions) == 7

    assert [
        item["allowed"] for item in decisions
    ] == [True, True, False, False, True, True, False]

    assert all(
        item["manager"] is decisions[0]["manager"]
        for item in decisions
    )

    assert all(
        item["user_id"] == "anonymous"
        for item in decisions
    )

    assert [
        item["session_id"] for item in decisions
    ] == [
        "shared-rate-session",
        "shared-rate-session",
        "shared-rate-session",
        "independent-rate-session",
        "independent-rate-session",
        "shared-rate-session",
        "another-rate-session",
    ]
