"""
US 1.1 on top of US 5.1/5.2 (review of PR #89): one retry layer, the circuit
breaker sending calls to the fallback model, resumable timeouts, cleanup of
old checkpoints, the streaming path, and settings from config/settings.py.

Run with: pytest tests/test_workflow_shared_setup.py -v
"""

import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from conftest import run
from test_workflow_checkpoint import crash_once
from workflow_fakes import (
    FakeLLM, GOOD_ANSWER, err, install_fakes, make_plan, make_request, make_specs, ok,
)
from brain.cortex.workflow_checkpoint import prune_stale_checkpoints
from brain.cortex.workflow_engine import WorkflowEngine
from brain.cortex.workflow_profiles import resolve_workflow_profile
from brain.resilience.circuit_breaker import CircuitBreaker
from brain.resilience.provider_resilience import ResilientProvider
from brain.specs import ProviderSpec

FALLBACK = "gemini-1.5-flash"
FALLBACK_ANSWER = "Answer from the fallback model, complete and clear."


def wrap_in_resilient_provider(monkeypatch, llm, breakers=None):
    """create_provider as on staging: every provider wrapped in ResilientProvider."""
    import brain.providers as providers_mod
    breakers = breakers if breakers is not None else {}

    def create(provider_type, config):
        breaker = breakers.get(provider_type) or CircuitBreaker(f"test-{uuid.uuid4()}", failure_threshold=50,
                                                               recovery_timeout=60)
        return ResilientProvider(llm.factory(provider_type, config), circuit_breaker=breaker)

    monkeypatch.setattr(providers_mod, "create_provider", create)


def execute(engine, specs=None, request=None):
    return run(engine.execute_plan(make_plan(specs or make_specs()), request or make_request()))


# ---------------------------------------------------------------------------
# One place to retry
# ---------------------------------------------------------------------------

def test_resilient_provider_does_not_retry_under_the_workflow(workflow_env, monkeypatch):
    """A provider that keeps failing is called provider_retry_attempts times, not attempts x 3."""
    llm = FakeLLM(scripts={"gpt-4o-mini": [err("Error code: 503 - Service Unavailable")]})
    install_fakes(monkeypatch, llm)
    wrap_in_resilient_provider(monkeypatch, llm)

    result = execute(WorkflowEngine(checkpointer_kind="memory"))

    assert result["status"] == "escalated"
    assert len(llm.answer_calls()) == workflow_env.provider_retry_attempts


def test_transient_error_through_resilient_provider_is_retried_once_by_the_workflow(workflow_env, monkeypatch):
    llm = FakeLLM(scripts={"gpt-4o-mini": [err("Error code: 429 - Rate limit reached"), ok(GOOD_ANSWER)]})
    install_fakes(monkeypatch, llm)
    wrap_in_resilient_provider(monkeypatch, llm)

    result = execute(WorkflowEngine(checkpointer_kind="memory"))

    assert result["success"] is True
    assert result["content"] == GOOD_ANSWER
    assert len(llm.answer_calls()) == 2


def test_open_circuit_goes_straight_to_the_fallback_model(workflow_env, monkeypatch):
    monkeypatch.setenv("WORKFLOW_FALLBACK_PROVIDERS", f"gemini:{FALLBACK}")
    llm = FakeLLM(scripts={FALLBACK: [ok(FALLBACK_ANSWER)]})
    install_fakes(monkeypatch, llm)

    open_breaker = CircuitBreaker(f"test-open-{uuid.uuid4()}", failure_threshold=1, recovery_timeout=600)

    async def fails():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        run(open_breaker.call(fails))
    wrap_in_resilient_provider(monkeypatch, llm, breakers={"openai": open_breaker})

    result = execute(WorkflowEngine(checkpointer_kind="memory"))

    assert result["success"] is True
    assert result["metadata"]["provider_used"] == f"gemini:{FALLBACK}"
    assert [c["model"] for c in llm.answer_calls()] == [FALLBACK]  # primary never called
    assert result["metadata"]["failures"][0]["kind"] == "provider_unavailable"


def test_workflow_provider_calls_go_through_the_semaphore(workflow_env, monkeypatch):
    llm = FakeLLM(delay=0.05)
    install_fakes(monkeypatch, llm)
    engine = WorkflowEngine(checkpointer_kind="memory")

    async def go():
        engine.provider_semaphore = asyncio.Semaphore(1)
        in_flight = {"now": 0, "peak": 0}
        original = llm.factory

        def counting_factory(provider_type, config):
            provider = original(provider_type, config)
            inner = provider.generate_response

            async def generate_response(messages, **kwargs):
                in_flight["now"] += 1
                in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
                try:
                    return await inner(messages, **kwargs)
                finally:
                    in_flight["now"] -= 1

            provider.generate_response = generate_response
            return provider

        import brain.providers as providers_mod
        monkeypatch.setattr(providers_mod, "create_provider", counting_factory)
        results = await asyncio.gather(*(engine.execute_plan(make_plan(make_specs()), make_request()) for _ in range(4)))
        return results, in_flight["peak"]

    results, peak = run(go())
    assert all(r["success"] for r in results)
    assert peak == 1


# ---------------------------------------------------------------------------
# Timeouts and checkpoints
# ---------------------------------------------------------------------------

def test_run_cut_off_by_the_hard_time_cap_keeps_its_checkpoint_and_resumes(workflow_env, monkeypatch):
    workflow_env.provider_timeout_seconds = 0.1
    specs, request = make_specs(data_sources=True, timeout_seconds=0.1), make_request()
    engine = WorkflowEngine(checkpointer_kind="memory")

    install_fakes(monkeypatch, FakeLLM(), ds_delay=5.0)  # the data source hangs
    cut_off = execute(engine, specs, request)

    assert cut_off["status"] == "escalated"
    assert cut_off["metadata"]["escalation"]["reason"] == "timeout"
    assert cut_off["metadata"]["resumable"] is True
    summary = run(engine.get_execution(cut_off["execution_id"]))
    assert summary["resumable"] is True

    install_fakes(monkeypatch, FakeLLM())  # the data source is back
    resumed = run(engine.resume_execution(cut_off["execution_id"], make_plan(specs), request))
    assert resumed["success"] is True
    assert resumed["content"] == GOOD_ANSWER


def test_budget_spent_between_steps_is_not_resumable(workflow_env, monkeypatch):
    """Escalated by the graph itself (no hard cap): the run reached finalize, nothing to resume."""
    workflow_env.provider_timeout_seconds = 0.2
    install_fakes(monkeypatch, FakeLLM(delay=5.0))
    engine = WorkflowEngine(checkpointer_kind="memory")

    result = execute(engine, make_specs(timeout_seconds=0.3))

    assert result["status"] == "escalated"
    assert result["metadata"]["resumable"] is False


def test_old_checkpoints_of_failed_runs_are_pruned(workflow_env, monkeypatch):
    install_fakes(monkeypatch, FakeLLM())
    engine = WorkflowEngine(checkpointer_kind="memory")
    crash_once(engine, "_build_messages_node")
    specs, request = make_specs(), make_request()

    async def go():
        failed = await engine.execute_plan(make_plan(specs), request)
        not_yet = await prune_stale_checkpoints(engine.checkpointer, 24)
        later = datetime.now(timezone.utc) + timedelta(hours=25)
        pruned = await prune_stale_checkpoints(engine.checkpointer, 24, now=later)
        off = await prune_stale_checkpoints(engine.checkpointer, 0, now=later)
        return failed, not_yet, pruned, off

    failed, not_yet, pruned, off = run(go())
    assert failed["metadata"]["resumable"] is True
    assert (not_yet, pruned, off) == (0, 1, 0)
    with pytest.raises(KeyError):
        run(engine.resume_execution(failed["execution_id"], make_plan(specs), request))


def test_engine_prunes_old_sqlite_checkpoints_on_startup(workflow_env, monkeypatch, tmp_path):
    install_fakes(monkeypatch, FakeLLM())
    db = str(tmp_path / "checkpoints.sqlite3")
    specs, request = make_specs(), make_request()

    async def first_process():
        engine = WorkflowEngine(checkpointer_kind="sqlite", checkpoint_path=db)
        crash_once(engine, "_build_messages_node")
        failed = await engine.execute_plan(make_plan(specs), request)
        await engine.shutdown()
        return failed

    failed = run(first_process())
    assert failed["metadata"]["resumable"] is True

    monkeypatch.setenv("WORKFLOW_CHECKPOINT_MAX_AGE_HOURS", "0.000001")  # about 4 ms

    async def second_process():
        await asyncio.sleep(0.05)
        engine = WorkflowEngine(checkpointer_kind="sqlite", checkpoint_path=db)
        try:
            await engine.initialize()
            with pytest.raises(KeyError):
                await engine.resume_execution(failed["execution_id"], make_plan(specs), request)
        finally:
            await engine.shutdown()

    run(second_process())


# ---------------------------------------------------------------------------
# Streaming on the standard workflow
# ---------------------------------------------------------------------------

def stream(engine, specs, request=None):
    async def go():
        return [chunk async for chunk in engine.stream_execution(specs, request or make_request())]
    return run(go())


def test_stream_retries_a_transient_error_before_sending_anything(workflow_env, monkeypatch):
    llm = FakeLLM(scripts={"gpt-4o-mini": [err("Error code: 503 - Service Unavailable"), ok(GOOD_ANSWER)]})
    install_fakes(monkeypatch, llm)
    engine = WorkflowEngine(checkpointer_kind="memory")

    assert stream(engine, make_specs()) == [GOOD_ANSWER]
    assert len(llm.answer_calls()) == 2
    record = next(iter(engine.executions.values()))
    assert record["status"] == "completed"
    assert record["mode"] == "stream"


def test_stream_uses_the_fallback_model_when_the_main_one_is_down(workflow_env, monkeypatch):
    monkeypatch.setenv("WORKFLOW_FALLBACK_PROVIDERS", f"gemini:{FALLBACK}")
    llm = FakeLLM(scripts={"gpt-4o-mini": [err("Error code: 503 - overloaded")], FALLBACK: [ok(FALLBACK_ANSWER)]})
    install_fakes(monkeypatch, llm)
    engine = WorkflowEngine(checkpointer_kind="memory")

    assert stream(engine, make_specs()) == [FALLBACK_ANSWER]
    assert next(iter(engine.executions.values()))["provider_used"] == f"gemini:{FALLBACK}"


def test_stream_raises_when_no_provider_answers(workflow_env, monkeypatch):
    llm = FakeLLM(scripts={"gpt-4o-mini": [err("Error code: 401 - invalid api key")]})
    install_fakes(monkeypatch, llm)
    engine = WorkflowEngine(checkpointer_kind="memory")

    with pytest.raises(Exception, match="401"):
        stream(engine, make_specs())
    assert len(llm.answer_calls()) == 1  # not retried
    assert next(iter(engine.executions.values()))["status"] == "failed"


def test_stream_prompt_includes_retrieved_context(workflow_env, monkeypatch):
    llm = FakeLLM()
    install_fakes(monkeypatch, llm, vector_behaviour=[[{"content": "The program meets on Saturdays."}]])
    engine = WorkflowEngine(checkpointer_kind="memory")

    assert stream(engine, make_specs(data_sources=True)) == [GOOD_ANSWER]
    prompt = " ".join(m["content"] for m in llm.answer_calls()[0]["messages"])
    assert "Saturdays" in prompt


# ---------------------------------------------------------------------------
# Settings come from config/settings.py
# ---------------------------------------------------------------------------

def test_api_key_comes_from_settings(workflow_env, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-settings")
    llm = FakeLLM()
    install_fakes(monkeypatch, llm)
    execute(WorkflowEngine(checkpointer_kind="memory"))
    assert llm.configs and all(cfg.get("api_key") == "sk-from-settings" for cfg in llm.configs)


def test_confidence_threshold_and_judge_switch_come_from_settings(workflow_env, monkeypatch):
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.9")
    monkeypatch.setenv("WORKFLOW_LLM_VALIDATION", "false")
    profile = resolve_workflow_profile(make_specs())
    assert profile.confidence_threshold == 0.9
    assert profile.llm_validation is False


def test_agent_without_processing_spec_uses_max_validation_attempts(workflow_env, monkeypatch):
    monkeypatch.setenv("MAX_VALIDATION_ATTEMPTS", "4")
    specs = SimpleNamespace(provider=ProviderSpec(provider_type="openai", model="gpt-4o-mini"),
                            agent_metadata={}, processing=None, tools=[], data_sources=[])
    assert resolve_workflow_profile(specs).max_iterations == 4


def test_shared_provider_retry_settings_control_the_workflow_retries(workflow_env, monkeypatch):
    monkeypatch.setenv("PROVIDER_RETRY_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("PROVIDER_RETRY_BASE_DELAY_SECONDS", "0.01")
    profile = resolve_workflow_profile(make_specs())
    assert profile.provider_retry_attempts == 2
    assert profile.retry_initial_interval == 0.01

    llm = FakeLLM(scripts={"gpt-4o-mini": [err("Error code: 503 - Service Unavailable")]})
    install_fakes(monkeypatch, llm)
    wrap_in_resilient_provider(monkeypatch, llm)
    assert execute(WorkflowEngine(checkpointer_kind="memory"))["status"] == "escalated"
    assert len(llm.answer_calls()) == 2
