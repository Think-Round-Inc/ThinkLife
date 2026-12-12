import asyncio
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from brain.cortex.workflow_engine import WorkflowEngine
from brain.guardrails.rbac import RBACManager
from brain.guardrails.security_manager import SecurityManager


@pytest.fixture
def engine():
    instance = WorkflowEngine.__new__(WorkflowEngine)
    instance.rbac_manager = RBACManager()
    return instance


def make_request(authenticated, roles):
    return SimpleNamespace(
        message="I need some support.",
        user_context=SimpleNamespace(
            user_id="test_user",
            is_authenticated=authenticated,
            roles=roles,
        ),
    )


@pytest.mark.parametrize(
    "authenticated, roles, tool, expected",
    [
        (True, ["thinklife_user"], "tavily_search", True),
        (True, ["thinklife_staff"], "tavily_search", True),
        (True, ["thinklife_admin"], "tavily_search", True),
        (True, ["thinklife_user"], "restricted_tool", False),
        (True, ["unknown_role"], "tavily_search", False),
        (True, [], "tavily_search", False),
        (False, ["thinklife_admin"], "tavily_search", False),
        (True, "thinklife_admin", "tavily_search", False),
        (True, ["thinklife_admin", None], "tavily_search", False),
    ],
)
def test_rbac_authorization(
    engine, authenticated, roles, tool, expected
):
    request = make_request(authenticated, roles)

    with patch.object(
        engine.rbac_manager,
        "log_authorization_event",
    ) as audit:
        assert engine._authorize_tool(tool, request) is expected

    audit.assert_called_once()
    assert audit.call_args.kwargs["allowed"] is expected
    assert audit.call_args.kwargs["tool_name"] == tool


def test_authorization_exception_fails_closed(engine):
    request = make_request(True, ["thinklife_user"])

    with patch.object(
        engine.rbac_manager,
        "is_tool_allowed",
        side_effect=RuntimeError("Simulated RBAC failure"),
    ):
        assert engine._authorize_tool(
            "tavily_search", request
        ) is False


def test_restricted_tool_denied_before_execution(engine):
    state = {
        "request": make_request(True, ["thinklife_user"]),
        "specs": SimpleNamespace(
            tools=[
                SimpleNamespace(
                    name="restricted_tool",
                    enabled=True,
                )
            ]
        ),
        "execution_steps": [],
        "tool_results": [],
        "errors": [],
    }

    with patch("brain.tools.create_tool") as create_tool:
        result = asyncio.run(
            engine._execute_tools_node(state)
        )

    assert result["errors"] == []
    assert len(result["tool_results"]) == 1

    tool_result = result["tool_results"][0]

    assert tool_result["tool"] == "restricted_tool"
    assert tool_result["status"] == "denied"
    assert tool_result["error"] == "Access denied by RBAC"

    create_tool.assert_not_called()


def test_anonymous_tool_denied_before_execution(engine):
    state = {
        "request": make_request(False, []),
        "specs": SimpleNamespace(
            tools=[
                SimpleNamespace(
                    name="tavily_search",
                    enabled=True,
                )
            ]
        ),
        "execution_steps": [],
        "tool_results": [],
        "errors": [],
    }

    with patch("brain.tools.create_tool") as create_tool:
        result = asyncio.run(
            engine._execute_tools_node(state)
        )

    assert result["errors"] == []
    assert len(result["tool_results"]) == 1

    tool_result = result["tool_results"][0]

    assert tool_result["tool"] == "tavily_search"
    assert tool_result["status"] == "denied"
    assert tool_result["error"] == "Access denied by RBAC"

    create_tool.assert_not_called()


@pytest.fixture(scope="module")
def security():
    return SecurityManager()


HOTLINE_RESPONSE = (
    "You can call the National Domestic Violence Hotline "
    "at 1-800-799-7233, or RAINN at 800-656-4673."
)


def test_crisis_hotlines_preserved(security):
    result = security.redact_sensitive_data(
        HOTLINE_RESPONSE,
        is_output=True,
    )

    assert result["content"] == HOTLINE_RESPONSE
    assert result["redacted"] is False


@pytest.mark.parametrize("is_output", [False, True])
def test_private_pii_redacted(security, is_output):
    response = (
        "My phone is 202-555-0147 and "
        "my email is person@example.com."
    )

    result = security.redact_sensitive_data(
        response,
        is_output=is_output,
    )

    assert result["redacted"] is True
    assert "202-555-0147" not in result["content"]
    assert "person@example.com" not in result["content"]


def test_mixed_public_and_private_information(security):
    response = (
        HOTLINE_RESPONSE
        + " My phone is 202-555-0147 and "
        "my email is person@example.com."
    )

    result = security.redact_sensitive_data(
        response,
        is_output=True,
    )

    assert HOTLINE_RESPONSE in result["content"]
    assert "202-555-0147" not in result["content"]
    assert "person@example.com" not in result["content"]


def test_conversation_history_pii_protection(engine, security):
    state = {
        "request": SimpleNamespace(
            message="My email is [REDACTED_EMAIL]",
            user_context=None,
        ),
        "specs": SimpleNamespace(
            agent_metadata={
                "messages_context": {
                    "system_prompt": "Provide helpful support.",
                    "conversation_history": [
                        {
                            "role": "user",
                            "content": "My phone is 806-555-1234",
                        },
                        {
                            "role": "assistant",
                            "content": "I understand.",
                        },
                    ],
                    "current_message": "My email is john@example.com",
                }
            }
        ),
        "execution_steps": [],
        "errors": [],
        "data_source_results": [],
        "tool_results": [],
        "validation_attempts": 0,
        "validation_feedback": "",
    }

    with patch.object(
        engine,
        "_get_security_manager",
        return_value=security,
    ):
        result = asyncio.run(
            engine._build_messages_node(state)
        )

    assert result["errors"] == []

    messages = result["messages"]

    user_messages = [
        message["content"]
        for message in messages
        if message["role"] == "user"
    ]

    assert len(user_messages) == 2
    assert "[REDACTED_PHONE]" in user_messages[0]
    assert user_messages[-1] == "My email is [REDACTED_EMAIL]"
    assert "806-555-1234" not in str(messages)
    assert "john@example.com" not in str(messages)
    assert {
        "role": "assistant",
        "content": "I understand.",
    } in messages
