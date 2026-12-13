"""Regression tests for request validation error privacy."""

import asyncio
import json
from unittest.mock import Mock

import pytest
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient

import main
from fastapi import Request
from main import app, safe_request_validation_error


SECRET = "SYNTHETIC_PRIVATE_VALUE_12345"


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/zoe/chat",
        "/api/zoe/chat/stream",
        "/api/chat",
        "/api/brain",
        "/api/healing-rooms",
    ],
)
@pytest.mark.parametrize(
    "invalid_fields",
    [
        {
            "user_context": {
                "ace_score": SECRET,
                "private_value": SECRET,
            }
        },
        {"metadata": [SECRET]},
        {"user_context": [SECRET]},
    ],
    ids=[
        "invalid_context_field",
        "invalid_metadata_container",
        "invalid_context_container",
    ],
)
def test_invalid_request_does_not_expose_input(
    endpoint, invalid_fields, monkeypatch
):
    payload = {
        "message": "Hello",
        "application": "chatbot",
        **invalid_fields,
    }

    mock_brain = Mock(spec=main.CortexFlow)
    mock_zoe = Mock(spec=main.ZoeService)

    monkeypatch.setattr(main, "brain_instance", mock_brain)
    monkeypatch.setattr(main, "zoe_service_instance", mock_zoe)

    with_client = TestClient(app)

    try:
        response = with_client.post(
            endpoint,
            json=payload,
        )
    finally:
        with_client.close()

    assert response.status_code == 422
    assert not mock_brain.mock_calls
    assert not mock_zoe.mock_calls
    assert SECRET not in response.text

    body = response.json()

    assert isinstance(body["detail"], list)
    assert body["detail"]

    for error in body["detail"]:
        assert set(error) == {"type", "loc", "msg"}


def test_handler_removes_unsafe_error_details():
    exc = RequestValidationError(
        [
            {
                "type": "value_error",
                "loc": (
                    "body",
                    "metadata",
                    SECRET,
                ),
                "msg": f"Invalid value: {SECRET}",
                "input": SECRET,
                "ctx": {"error": ValueError(SECRET)},
            }
        ]
    )

    request = Request({
        "type": "http",
        "method": "POST",
        "path": "/api/chat",
        "headers": [],
    })

    response = asyncio.run(
        safe_request_validation_error(request, exc)
    )

    assert response.status_code == 422

    body = json.loads(response.body)

    assert SECRET not in response.body.decode()

    assert body["detail"] == [
        {
            "type": "value_error",
            "loc": [
                "body",
                "metadata",
                "[redacted]",
            ],
            "msg": "Invalid field value",
        }
    ]


def test_handler_preserves_safe_error_information():
    exc = RequestValidationError(
        [
            {
                "type": "missing",
                "loc": ("body", "message"),
                "msg": "Field required",
                "input": {"metadata": SECRET},
            }
        ]
    )

    request = Request({
        "type": "http",
        "method": "POST",
        "path": "/api/chat",
        "headers": [],
    })

    response = asyncio.run(
        safe_request_validation_error(request, exc)
    )

    assert response.status_code == 422

    body = json.loads(response.body)

    assert body["detail"] == [
        {
            "type": "missing",
            "loc": ["body", "message"],
            "msg": "Field required",
        }
    ]

    assert SECRET not in response.body.decode()
