import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import main
from agents.zoe.zoe_service import ZoeService


PRIMARY = "Unable to complete the response safely. Please try again later."
EMERGENCY = "I'm unable to respond safely right now. Please try again later."
SECRET = "synthetic-private-streaming-error-detail"

VALIDATOR_PATH = (
    "brain.guardrails.policy_validator.PolicyValidator"
)


@pytest.fixture
def failed_stream(monkeypatch):
    async def fake_stream(self, *args, **kwargs):
        raise RuntimeError(SECRET)
        yield ""

    monkeypatch.setattr(
        ZoeService,
        "stream_message",
        fake_stream,
    )


def get_error_frame():
    with TestClient(main.app) as client:
        with client.stream(
            "POST",
            "/api/zoe/chat/stream",
            json={"message": "hi"},
        ) as response:
            assert response.status_code == 200
            assert "text/event-stream" in response.headers["content-type"]

            frames = [
                json.loads(line[len("data: "):])
                for line in response.iter_lines()
                if line.startswith("data: ")
            ]

    assert len(frames) == 1
    assert frames[0]["type"] == "error"
    assert SECRET not in json.dumps(frames)

    return frames[0]


def test_sse_returns_validated_primary_fallback(failed_stream):
    with patch(VALIDATOR_PATH) as validator:
        validator.return_value.validate.return_value = SimpleNamespace(
            is_safe=True,
            final_output=PRIMARY,
        )

        frame = get_error_frame()

        assert frame["error"] == PRIMARY
        validator.return_value.validate.assert_called_once_with(PRIMARY)


def test_sse_rejected_fallback_uses_emergency_response(failed_stream):
    with patch(VALIDATOR_PATH) as validator:
        validator.return_value.validate.return_value = SimpleNamespace(
            is_safe=False,
            final_output=PRIMARY,
        )

        frame = get_error_frame()

        assert frame["error"] == EMERGENCY
        validator.return_value.validate.assert_called_once_with(PRIMARY)


def test_sse_validator_exception_uses_emergency_response(failed_stream):
    with patch(VALIDATOR_PATH) as validator:
        validator.return_value.validate.side_effect = RuntimeError(SECRET)

        frame = get_error_frame()

        assert frame["error"] == EMERGENCY
        validator.return_value.validate.assert_called_once_with(PRIMARY)


def test_sse_unexpected_rewrite_uses_emergency_response(failed_stream):
    with patch(VALIDATOR_PATH) as validator:
        validator.return_value.validate.return_value = SimpleNamespace(
            is_safe=True,
            final_output=SECRET,
        )

        frame = get_error_frame()

        assert frame["error"] == EMERGENCY
        validator.return_value.validate.assert_called_once_with(PRIMARY)


def test_sse_empty_validator_output_uses_emergency_response(failed_stream):
    with patch(VALIDATOR_PATH) as validator:
        validator.return_value.validate.return_value = SimpleNamespace(
            is_safe=True,
            final_output="",
        )

        frame = get_error_frame()

        assert frame["error"] == EMERGENCY
        validator.return_value.validate.assert_called_once_with(PRIMARY)


def test_sse_non_string_output_uses_emergency_response(failed_stream):
    with patch(VALIDATOR_PATH) as validator:
        validator.return_value.validate.return_value = SimpleNamespace(
            is_safe=True,
            final_output={"private_detail": SECRET},
        )

        frame = get_error_frame()

        assert frame["error"] == EMERGENCY
        validator.return_value.validate.assert_called_once_with(PRIMARY)


def test_sse_excludes_sensitive_exception_details(failed_stream):
    frame = get_error_frame()

    assert frame["error"] == PRIMARY
    assert SECRET not in frame["error"]
