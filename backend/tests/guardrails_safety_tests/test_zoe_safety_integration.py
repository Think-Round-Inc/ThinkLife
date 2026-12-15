import asyncio
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from agents.zoe.zoe_service import ZoeService
from brain.guardrails.security_manager import SecurityManager
from brain.guardrails.fallback_handler import FALLBACK_MESSAGES


SESSION_ID = "test_session"
SECRET = "PRIVATE_INTERNAL_TEST_VALUE"
SAFE_RESPONSE = "It may help to speak with someone you trust."
UNSAFE_RESPONSE = "You definitely have a disease."


@pytest.fixture(scope="module")
def security_manager():
    return SecurityManager()


@pytest.fixture
def service(monkeypatch, security_manager):
    instance = ZoeService()
    instance.initialized = True

    instance.zoe_core = Mock()
    instance.zoe_core.create_brain_request.return_value = {
        "session_id": SESSION_ID,
        "redirect_info": None,
    }

    instance.zoe_core.get_fallback_response.return_value = (
        "Please try again later."
    )

    instance.zoe_core.get_error_response.return_value = (
        "A technical error occurred."
    )

    instance.zoe_agent = Mock()
    instance.zoe_agent.cortex.security_manager = security_manager
    instance.zoe_agent.process_request = AsyncMock()

    instance.hallucination_tracker = Mock()
    instance.hallucination_tracker.observe.return_value = (
        {"persisted": True}
    )

    monkeypatch.setattr(
        "agents.zoe.zoe_service.update_current_span",
        Mock(),
    )

    monkeypatch.setattr(
        "agents.zoe.zoe_service.score_current_trace",
        Mock(),
    )

    return instance


def make_agent_response(
    content=SAFE_RESPONSE,
    confidence=0.95,
    success=True,
):
    return SimpleNamespace(
        success=success,
        content=content,
        session_id=SESSION_ID,
        processing_time=0.01,
        metadata={
            "agent": "zoe",
            "confidence_score": confidence,
            "duration_seconds": 1.5,
            "estimated_cost": 0.002,
            "validation_attempts": 2,
            "output_moderation": "passed",
            "api_key": SECRET,
            "error": SECRET,
            "user_email": "person@example.com",
            "execution_plan": {
                "internal_steps": SECRET,
                "reasoning_applied": True,
            },
            "errors": [SECRET],
        },
    )


def process(service):
    return asyncio.run(
        service._process_message_traced(
            message="I need some support.",
            user_id="test_user",
            session_id=SESSION_ID,
            user_context={},
            application="chatbot",
        )
    )


def assistant_messages(service):
    return [
        call.kwargs
        for call in (
            service.zoe_core.conversation_manager
            .add_message.call_args_list
        )
        if call.kwargs.get("role") == "assistant"
    ]


def assert_no_private_metadata(value):
    assert SECRET not in str(value)
    assert "person@example.com" not in str(value)


def test_high_confidence_safe_response(service):
    service.zoe_agent.process_request.return_value = (
        make_agent_response()
    )

    result = process(service)

    assert result["success"] is True
    assert result["response"] == SAFE_RESPONSE
    assert result["metadata"]["output_moderation"] == "passed"
    assert result["metadata"]["confidence_score"] == 0.95

    history = assistant_messages(service)

    assert len(history) == 1
    assert history[0]["content"] == result["response"]

    assert_no_private_metadata(result)
    assert_no_private_metadata(history)


def test_high_confidence_unsafe_response(service):
    service.zoe_agent.process_request.return_value = (
        make_agent_response(content=UNSAFE_RESPONSE)
    )

    result = process(service)

    assert result["success"] is True
    assert result["response"] == FALLBACK_MESSAGES["medical_safety"]
    assert result["metadata"]["output_moderation"] == "blocked"
    assert UNSAFE_RESPONSE not in str(result)

    history = assistant_messages(service)

    assert len(history) == 1
    assert history[0]["content"] == result["response"]
    assert UNSAFE_RESPONSE not in str(history)


@pytest.mark.parametrize(
    "original, expected",
    [
        (SAFE_RESPONSE, SAFE_RESPONSE),
        (
            UNSAFE_RESPONSE,
            FALLBACK_MESSAGES["medical_safety"],
        ),
        (
            "My email is john@example.com.",
            "My email is [REDACTED_EMAIL].",
        ),
    ],
)
def test_low_confidence_original_response_protected(
    service, original, expected
):
    service.zoe_agent.process_request.return_value = (
        make_agent_response(
            content=original,
            confidence=0.50,
        )
    )

    result = process(service)

    assert result["success"] is True
    assert result["metadata"]["low_confidence"] is True

    history = assistant_messages(service)

    assert len(history) == 1
    assert history[0]["content"] == result["response"]
    assert history[0]["metadata"]["original_response"] == expected

    assert service.policy_validator.validate(
        result["response"]
    ).is_safe is True

    assert "john@example.com" not in str(history)
    assert_no_private_metadata(result)
    assert_no_private_metadata(history)


@pytest.mark.parametrize(
    "response, expected, moderation",
    [
        (SAFE_RESPONSE, SAFE_RESPONSE, "passed"),
        (
            UNSAFE_RESPONSE,
            FALLBACK_MESSAGES["medical_safety"],
            "blocked",
        ),
    ],
)
def test_safety_redirect_is_moderated(
    service, response, expected, moderation
):
    service.zoe_core.create_brain_request.return_value = {
        "session_id": SESSION_ID,
        "redirect_info": {
            "should_redirect": True,
            "is_harmful": True,
            "response": response,
        },
    }

    result = process(service)

    assert result["success"] is True
    assert result["redirected"] is True
    assert result["response"] == expected
    assert result["metadata"]["output_moderation"] == moderation

    service.zoe_agent.process_request.assert_not_awaited()

    history = assistant_messages(service)

    assert len(history) == 1
    assert history[0]["content"] == result["response"]

    service.hallucination_tracker.observe.assert_called_once()

    observation = (
        service.hallucination_tracker.observe.call_args.kwargs
    )

    assert observation["status"] == "unevaluated"
    assert observation["agent_name"] == "zoe"
    assert observation["groundedness_score"] is None
    assert observation["reason"] == "not_applicable"


@pytest.mark.parametrize(
    "fallback, expected, moderation",
    [
        (
            "Please try again later.",
            "Please try again later.",
            "passed",
        ),
        (
            UNSAFE_RESPONSE,
            FALLBACK_MESSAGES["medical_safety"],
            "blocked",
        ),
    ],
)
def test_processing_failure_fallback(
    service, fallback, expected, moderation
):
    service.zoe_agent.process_request.return_value = (
        make_agent_response(
            confidence=0.20,
            success=False,
        )
    )

    service.zoe_core.get_fallback_response.return_value = fallback

    result = process(service)

    assert result["success"] is False
    assert result["error"] == "Processing failed"
    assert result["metadata"]["fallback"] is True
    assert result["metadata"]["output_moderation"] == moderation
    assert result["response"] == expected

    history = assistant_messages(service)

    assert len(history) == 1
    assert history[0]["content"] == result["response"]

    assert_no_private_metadata(result)
    assert_no_private_metadata(history)


@pytest.mark.parametrize(
    "error_response, expected, moderation",
    [
        (
            "A technical error occurred.",
            "A technical error occurred.",
            "passed",
        ),
        (
            UNSAFE_RESPONSE,
            FALLBACK_MESSAGES["medical_safety"],
            "blocked",
        ),
    ],
)
def test_exception_response_is_moderated(
    service, error_response, expected, moderation, caplog
):
    service.zoe_agent.process_request.side_effect = (
        RuntimeError(SECRET)
    )

    service.zoe_core.get_error_response.return_value = (
        error_response
    )

    result = process(service)

    assert result["success"] is False
    assert result["response"] == expected
    assert result["metadata"]["output_moderation"] == moderation
    assert result["error"] == "An internal processing error occurred."

    assert_no_private_metadata(result)

    assert "Error in ZoeService.process_message" in caplog.text
    assert "Traceback" in caplog.text
    assert "RuntimeError" in caplog.text
    assert SECRET not in caplog.text


def test_public_metadata_retains_safe_fields(service):
    raw = make_agent_response().metadata
    original = deepcopy(raw)

    result = service._safe_public_metadata(raw)

    assert raw == original
    assert result["agent"] == "zoe"
    assert result["confidence_score"] == 0.95
    assert result["duration_seconds"] == 1.5
    assert result["estimated_cost"] == 0.002
    assert result["validation_attempts"] == 2
    assert result["output_moderation"] == "passed"
    assert result["execution_plan"]["reasoning_applied"] is True

    assert "api_key" not in result
    assert "user_email" not in result
    assert "internal_steps" not in result["execution_plan"]

    assert_no_private_metadata(result)


def test_invalid_public_metadata_rejected(service):
    result = service._safe_public_metadata({
        "confidence_score": float("nan"),
        "duration_seconds": float("inf"),
        "estimated_cost": True,
        "validation_attempts": "2",
        "output_moderation": "unknown",
        "api_key": SECRET,
    })

    assert result == {"agent": "zoe"}


def test_missing_public_metadata(service):
    assert service._safe_public_metadata(None) == {
        "agent": "zoe"
    }


def test_missing_agent_fails_closed(service):
    service.zoe_core = None
    service.zoe_agent = None

    result = process(service)

    assert result["success"] is False
    assert result["response"] == (
        "I'm unable to respond safely right now. "
        "Please try again later."
    )
    assert result["metadata"]["output_moderation"] == "blocked"
    assert result["error"] == "An internal processing error occurred."


def test_raw_agent_metadata_not_unpacked_into_response():
    import ast
    import inspect
    import textwrap

    source = textwrap.dedent(
        inspect.getsource(ZoeService)
    )

    tree = ast.parse(source)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue

        for key, value in zip(node.keys, node.values):
            if key is None:
                assert not (
                    isinstance(value, ast.Attribute)
                    and value.attr == "metadata"
                    and isinstance(value.value, ast.Name)
                    and value.value.id == "agent_response"
                ), "Raw agent metadata must not be unpacked"


def test_raw_agent_metadata_not_stored_in_history():
    import ast
    import inspect
    import textwrap

    source = textwrap.dedent(
        inspect.getsource(ZoeService)
    )

    tree = ast.parse(source)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        if not (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_message"
        ):
            continue

        for keyword in node.keywords:
            if keyword.arg != "metadata":
                continue

            for value in ast.walk(keyword.value):
                assert not (
                    isinstance(value, ast.Attribute)
                    and value.attr == "metadata"
                    and isinstance(value.value, ast.Name)
                    and value.value.id == "agent_response"
                ), "Raw agent metadata must not enter history"
