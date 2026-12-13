import asyncio
import inspect

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from brain.cortex.cortex import CortexFlow
from brain.cortex.workflow_engine import WorkflowEngine
from brain.guardrails.security_manager import SecurityManager
from plugins.zoe_agent import ZoeAgent


@pytest.fixture
def security():
    return SecurityManager()


def make_request(message):
    return SimpleNamespace(
        message=message,
        user_context=SimpleNamespace(
            user_id="anonymous",
            session_id="retrieval-privacy-test",
            user_profile=None,
        ),
    )


def make_agent():
    return SimpleNamespace(
        zoe_core=SimpleNamespace(
            prepare_context=Mock(return_value={}),
            get_conversation_history=Mock(return_value=[]),
            build_system_prompt_versioned=Mock(
                return_value=("Test system prompt", "test")
            ),
        )
    )


async def execute_retrieval(specs, request):
    vector_source = SimpleNamespace(
        query=AsyncMock(
            return_value=[
                {"content": "Synthetic retrieval result"}
            ]
        )
    )

    registry = SimpleNamespace(
        check_data_source_available=Mock(
            return_value=True
        )
    )

    @asynccontextmanager
    async def fake_managed_source(source, config):
        yield vector_source

    state = {
        "request": request,
        "specs": specs,
        "execution_steps": [],
        "data_source_results": [],
        "errors": [],
    }

    engine = SimpleNamespace()

    async def query_one(ds_spec, current_state):
        return await WorkflowEngine._query_one_data_source(
            engine,
            ds_spec,
            current_state,
        )

    engine._query_one_data_source = query_one

    retrieval_node = inspect.unwrap(
        WorkflowEngine._query_data_sources_node
    )

    with (
        patch(
            "brain.data_sources.get_data_source_registry",
            return_value=registry,
        ),
        patch(
            "brain.data_sources.create_vector_data_source",
            return_value=vector_source,
        ) as factory,
        patch(
            "brain.cortex.workflow_engine.managed_data_source",
            new=fake_managed_source,
        ),
        patch(
            "brain.cortex.workflow_engine.update_current_span"
        ) as span,
    ):
        result = await retrieval_node(engine, state)

    assert not result["errors"]

    vector_source.query.assert_awaited_once()
    span.assert_called_once()
    factory.assert_called_once()

    assert result["data_source_results"][0]["count"] == 1

    return {
        "query": vector_source.query.await_args.kwargs["query"],
        "trace": span.call_args.kwargs["input"],
        "limit": vector_source.query.await_args.kwargs["k"],
        "config": factory.call_args.args[0].config,
        "result": result["data_source_results"],
    }


@pytest.mark.parametrize(
    "message, private_values, preserved_text",
    [
        pytest.param(
            "I need emotional support. "
            "My email is privacy-test@example.com.",
            ["privacy-test@example.com"],
            "I need emotional support.",
            id="private-email",
        ),
        pytest.param(
            "I need support. "
            "My phone number is 202-555-0147.",
            ["202-555-0147", "555-0147"],
            "I need support.",
            id="private-phone",
        ),
        pytest.param(
            "I need emotional support. "
            "My email is privacy-test@example.com. "
            "My phone number is 202-555-0147.",
            [
                "privacy-test@example.com",
                "202-555-0147",
                "555-0147",
            ],
            "I need emotional support.",
            id="multiple-private-identifiers",
        ),
        pytest.param(
            "I feel overwhelmed and need emotional support.",
            [],
            "I feel overwhelmed and need emotional support.",
            id="ordinary-supportive-message",
        ),
        pytest.param(
            "I need support. My phone number is 800-656-4673.",
            ["800-656-4673"],
            "I need support.",
            id="strict-input-public-phone",
        ),
    ],
)
def test_zoe_retrieval_uses_redacted_message(
    security,
    message,
    private_values,
    preserved_text,
):
    async def scenario():
        request = make_request(message)

        with patch.object(
            security,
            "redact_sensitive_data",
            wraps=security.redact_sensitive_data,
        ) as redact:
            specs = await ZoeAgent.create_execution_specs(
                make_agent(),
                request,
            )

            assert len(specs.data_sources) == 1

            ds = specs.data_sources[0]

            assert ds.query is None
            assert ds.enabled is True
            assert ds.limit == 5
            assert ds.config["collection_name"] == "zoe_knowledge"
            assert ds.config["db_path"]

            cortex = SimpleNamespace(
                security_manager=security
            )

            CortexFlow._apply_input_guardrails(
                cortex,
                request,
            )

            result = await execute_retrieval(
                specs,
                request,
            )

            redact.assert_called_once()

        assert result["query"] == request.message
        assert result["trace"] == request.message

        assert preserved_text in result["query"]
        assert preserved_text in result["trace"]

        for value in private_values:
            assert value not in result["query"]
            assert value not in result["trace"]

        if private_values:
            assert "[REDACTED_" in result["query"]
        else:
            assert result["query"] == message

        assert result["limit"] == 5
        assert result["config"] == ds.config

    asyncio.run(scenario())


def test_custom_retrieval_query_compatibility(security):
    async def scenario():
        request = make_request(
            "I need emotional support."
        )

        specs = await ZoeAgent.create_execution_specs(
            make_agent(),
            request,
        )

        custom_query = "Healthy coping strategies"

        specs.data_sources[0].query = custom_query

        CortexFlow._apply_input_guardrails(
            SimpleNamespace(security_manager=security),
            request,
        )

        result = await execute_retrieval(
            specs,
            request,
        )

        assert result["query"] == custom_query
        assert result["trace"] == custom_query
        assert result["limit"] == 5

    asyncio.run(scenario())


def test_retrieval_preparation_fails_closed(security):
    async def scenario():
        request = make_request(
            "My email is privacy-test@example.com."
        )

        specs = await ZoeAgent.create_execution_specs(
            make_agent(),
            request,
        )

        assert specs.data_sources[0].query is None

        with patch.object(
            security,
            "redact_sensitive_data",
            side_effect=RuntimeError(
                "Synthetic redaction failure"
            ),
        ) as redact:
            with pytest.raises(
                RuntimeError,
                match="Synthetic redaction failure",
            ):
                CortexFlow._apply_input_guardrails(
                    SimpleNamespace(
                        security_manager=security
                    ),
                    request,
                )

            redact.assert_called_once()

    asyncio.run(scenario())
