"""Regression tests for Epic 2 API request validation."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from main import APIBrainRequest, ChatMessageRequest


@pytest.fixture(
    params=[APIBrainRequest, ChatMessageRequest],
    ids=["brain_request", "chat_request"],
)
def request_model(request):
    return request.param


def make_payload(model, extra=None):
    payload = {"message": "Hello, how are you?"}

    if model is APIBrainRequest:
        payload["application"] = "chatbot"

    payload.update(deepcopy(extra or {}))

    return payload


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"user_context": {}, "metadata": {}},
        {"metadata": None},
        {"user_context": {"ace_score": 0}},
        {"user_context": {"ace_score": 3.5}},
        {"user_context": {"ace_score": 4}},
        {"user_context": {"ace_score": 10}},
        {
            "user_context": {
                "avatar_mode": True,
                "test_tts": False,
            }
        },
        {"user_context": {"session_id": "test-session"}},
        {"user_context": {"session_id": None}},
        {
            "user_context": {
                "preferences": {
                    "language": "en",
                    "enabled": True,
                },
                "custom_field": ["example", 1, None],
            }
        },
        {
            "metadata": {
                "source": "test",
                "details": {
                    "enabled": True,
                    "values": [1, 2.5, None, "example"],
                },
            }
        },
        {
            "user_context": {
                "roles": ["admin"],
                "permissions": ["restricted_tool"],
                "authenticated": True,
                "is_authenticated": True,
                "user_id": "synthetic-user",
                "token": "synthetic-token",
            }
        },
        {"session_id": "existing-session"},
    ],
    ids=[
        "default_request",
        "empty_context_metadata",
        "null_metadata",
        "zero_ace",
        "fractional_ace",
        "restriction_boundary",
        "upper_ace_boundary",
        "boolean_tts_flags",
        "nested_session",
        "null_nested_session",
        "extensible_context",
        "nested_metadata",
        "auth_attributes_for_sanitization",
        "top_level_session",
    ],
)
def test_valid_request_contract_preserved(request_model, extra):
    payload = make_payload(request_model, extra)
    original = deepcopy(payload)

    result = request_model.model_validate(payload)

    assert isinstance(result.user_context, dict)
    assert result.message == original["message"]

    if "user_context" in extra:
        assert result.user_context == extra["user_context"]

    if "metadata" in extra:
        assert result.metadata == extra["metadata"]

    if "session_id" in extra:
        assert result.session_id == extra["session_id"]

    assert payload == original


@pytest.mark.parametrize(
    "extra",
    [
        {"message": "   "},
        {"message": ""},
        {"message": "a" * 10001},
        {"user_context": []},
        {"user_context": None},
        {"metadata": []},
        {"metadata": "invalid"},
        {"user_context": {"ace_score": "4"}},
        {"user_context": {"ace_score": True}},
        {"user_context": {"ace_score": None}},
        {"user_context": {"ace_score": -1}},
        {"user_context": {"ace_score": 11}},
        {"user_context": {"ace_score": float("nan")}},
        {"user_context": {"ace_score": float("inf")}},
        {"user_context": {"avatar_mode": "false"}},
        {"user_context": {"avatar_mode": 1}},
        {"user_context": {"test_tts": "true"}},
        {"user_context": {"test_tts": 0}},
        {"user_context": {"session_id": []}},
        {"user_context": {"session_id": 123}},
        {"metadata": {"nested": [float("inf")]}},
        {"user_context": {"custom": {"value": float("nan")}}},
        {"metadata": {"value": object()}},
        {"user_context": {"value": object()}},
    ],
    ids=[
        "blank_message",
        "empty_message",
        "oversized_message",
        "invalid_context_container",
        "null_context",
        "invalid_metadata_container",
        "string_metadata",
        "string_ace",
        "boolean_ace",
        "null_ace",
        "negative_ace",
        "oversized_ace",
        "nan_ace",
        "infinite_ace",
        "string_avatar_mode",
        "numeric_avatar_mode",
        "string_tts_flag",
        "numeric_tts_flag",
        "list_session",
        "numeric_session",
        "nonfinite_metadata",
        "nonfinite_context",
        "nonjson_metadata",
        "nonjson_context",
    ],
)
def test_invalid_request_rejected(request_model, extra):
    with pytest.raises(ValidationError):
        request_model.model_validate(
            make_payload(request_model, extra)
        )


def test_default_context_isolation(request_model):
    first = request_model.model_validate(
        make_payload(request_model)
    )

    second = request_model.model_validate(
        make_payload(request_model)
    )

    first.user_context["synthetic"] = True

    assert "synthetic" not in second.user_context


def test_request_json_schema_generation(request_model):
    schema = request_model.model_json_schema()

    assert "user_context" in schema["properties"]
    assert "metadata" in schema["properties"]
