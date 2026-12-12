"""Regression tests for safe workflow failure handling."""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from brain.cortex.workflow_engine import WorkflowEngine


SECRET = "synthetic-private-workflow-detail"

PRIMARY_FALLBACK = (
    "I am unable to provide a response right now. Please try again."
)

EMERGENCY_FALLBACK = (
    "I'm unable to respond safely right now. Please try again later."
)

VALIDATOR_PATH = "brain.cortex.workflow_engine.PolicyValidator"


@pytest.fixture
def engine():
    instance = WorkflowEngine.__new__(WorkflowEngine)
    instance.executions = {}
    instance._executions_lock = asyncio.Lock()
    instance._max_tracked_executions = 500
    instance.graph = None
    return instance


@pytest.fixture
def request_data():
    return SimpleNamespace(
        message=SECRET,
        user_context=SimpleNamespace(
            session_id="synthetic-test-session"
        ),
    )


@pytest.fixture
def plan():
    return SimpleNamespace(
        optimized_specs=SimpleNamespace(),
        to_dict=lambda: {},
    )


def run_failed_workflow(engine, plan, request_data):
    with patch.object(
        engine,
        "_execute_sequential",
        new=AsyncMock(side_effect=RuntimeError(SECRET)),
    ) as execute:
        result = asyncio.run(
            engine.execute_plan(plan, request_data)
        )

    execute.assert_awaited_once()
    return result


def test_workflow_exception_returns_failed_response(
    engine, plan, request_data
):
    result = run_failed_workflow(engine, plan, request_data)

    assert result["success"] is False
    assert result["status"] == "failed"
    assert result["metadata"]["error"] == "Workflow execution failed"


def test_workflow_exception_returns_primary_fallback(
    engine, plan, request_data
):
    result = run_failed_workflow(engine, plan, request_data)

    assert result["content"] == PRIMARY_FALLBACK


def test_workflow_exception_excludes_sensitive_details(
    engine, plan, request_data
):
    result = run_failed_workflow(engine, plan, request_data)

    assert SECRET not in repr(result)


def test_failed_execution_is_recorded(
    engine, plan, request_data
):
    result = run_failed_workflow(engine, plan, request_data)

    execution_id = result["execution_id"]

    assert execution_id
    assert execution_id in engine.executions
    assert engine.executions[execution_id]["execution_id"] == execution_id


def test_failed_execution_records_status_and_timing(
    engine, plan, request_data
):
    result = run_failed_workflow(engine, plan, request_data)
    state = engine.executions[result["execution_id"]]

    assert state["status"] == "failed"
    assert state["start_time"] > 0
    assert state["end_time"] >= state["start_time"]


def test_failed_execution_records_returned_safe_content(
    engine, plan, request_data
):
    result = run_failed_workflow(engine, plan, request_data)
    state = engine.executions[result["execution_id"]]

    assert state["final_content"] == result["content"]
    assert state["final_content"] == PRIMARY_FALLBACK


def test_failed_execution_excludes_sensitive_intermediate_data(
    engine, plan, request_data
):
    result = run_failed_workflow(engine, plan, request_data)
    state = engine.executions[result["execution_id"]]

    assert state["request"] is None
    assert state["specs"] is None
    assert state["messages"] == []
    assert state["llm_response"] is None
    assert state["data_source_results"] == []
    assert state["tool_results"] == []
    assert state["context"] == {}
    assert state["errors"] == ["Workflow execution failed"]
    assert SECRET not in repr(state)


def test_workflow_setup_exception_is_handled(
    engine, request_data
):
    class InvalidPlan:
        @property
        def optimized_specs(self):
            raise RuntimeError(SECRET)

    result = asyncio.run(
        engine.execute_plan(InvalidPlan(), request_data)
    )

    assert result["success"] is False
    assert result["status"] == "failed"
    assert result["content"] == PRIMARY_FALLBACK
    assert result["execution_id"] in engine.executions
    assert SECRET not in repr(result)
    assert SECRET not in repr(engine.executions)


def test_rejected_fallback_uses_emergency_response(
    engine, plan, request_data
):
    with patch(VALIDATOR_PATH) as validator:
        validator.return_value.validate.return_value = SimpleNamespace(
            is_safe=False,
            final_output=PRIMARY_FALLBACK,
        )

        result = run_failed_workflow(engine, plan, request_data)

        validator.return_value.validate.assert_called_once_with(
            PRIMARY_FALLBACK
        )

    assert result["content"] == EMERGENCY_FALLBACK
    assert result["success"] is False
    assert (
        engine.executions[result["execution_id"]]["final_content"]
        == EMERGENCY_FALLBACK
    )


def test_validator_exception_uses_emergency_response(
    engine, plan, request_data
):
    with patch(VALIDATOR_PATH) as validator:
        validator.return_value.validate.side_effect = RuntimeError(
            SECRET
        )

        result = run_failed_workflow(engine, plan, request_data)

    assert result["content"] == EMERGENCY_FALLBACK
    assert result["success"] is False
    assert SECRET not in repr(result)


def test_unexpected_fallback_rewrite_uses_emergency_response(
    engine, plan, request_data
):
    with patch(VALIDATOR_PATH) as validator:
        validator.return_value.validate.return_value = SimpleNamespace(
            is_safe=True,
            final_output=SECRET,
        )

        result = run_failed_workflow(engine, plan, request_data)

    assert result["content"] == EMERGENCY_FALLBACK
    assert result["success"] is False
    assert SECRET not in repr(result)
    assert SECRET not in repr(engine.executions)


def test_execution_recording_failure_remains_safe(
    engine, plan, request_data, caplog
):
    with caplog.at_level(
        logging.ERROR,
        logger="brain.cortex.workflow_engine",
    ):
        with patch.object(
            engine,
            "_record_execution",
            new=AsyncMock(side_effect=RuntimeError(SECRET)),
        ) as record:
            result = run_failed_workflow(
                engine, plan, request_data
            )

    record.assert_awaited_once()

    assert result["success"] is False
    assert result["status"] == "failed"
    assert result["content"] == PRIMARY_FALLBACK
    assert SECRET not in repr(result)
    assert SECRET not in caplog.text
    assert "Failed to record workflow execution" in caplog.text


def test_safe_exception_logging_preserves_diagnostics(
    engine, caplog
):
    with caplog.at_level(
        logging.ERROR,
        logger="brain.cortex.workflow_engine",
    ):
        try:
            raise ValueError(SECRET)
        except ValueError:
            engine._log_safe_exception(
                "Synthetic diagnostic failure"
            )

    assert "Synthetic diagnostic failure" in caplog.text
    assert "Traceback" in caplog.text
    assert "ValueError" in caplog.text


def test_safe_exception_logging_excludes_original_message(
    engine, caplog
):
    with caplog.at_level(
        logging.ERROR,
        logger="brain.cortex.workflow_engine",
    ):
        try:
            raise ValueError(SECRET)
        except ValueError:
            engine._log_safe_exception(
                "Synthetic diagnostic failure"
            )

    assert "Synthetic diagnostic failure" in caplog.text
    assert SECRET not in caplog.text
