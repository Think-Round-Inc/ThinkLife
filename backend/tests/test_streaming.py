"""
Tests for streaming (Epic 5 / Story 5.1, Task 10.6).

Run with: pytest tests/test_streaming.py -v
"""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient


# --- Provider-level streaming (10.1) ---------------------------------------

def test_openai_provider_stream_response_yields_text_deltas(monkeypatch):
    async def run():
        from brain.providers.openai import OpenAIProvider

        class FakeDelta:
            def __init__(self, content):
                self.content = content

        class FakeChoice:
            def __init__(self, content):
                self.delta = FakeDelta(content)

        class FakeChunk:
            def __init__(self, content):
                self.choices = [FakeChoice(content)] if content is not None else []

        class FakeStream:
            def __aiter__(self):
                return self

            def __init__(self):
                self._words = iter(["Hello", " world", None, "!"])

            async def __anext__(self):
                try:
                    word = next(self._words)
                except StopIteration:
                    raise StopAsyncIteration
                return FakeChunk(word)

        class FakeCompletions:
            async def create(self, **params):
                assert params["stream"] is True
                return FakeStream()

        class FakeChat:
            completions = FakeCompletions()

        class FakeClient:
            chat = FakeChat()

        provider = OpenAIProvider({"api_key": "fake", "model": "gpt-4o-mini"})
        provider.client = FakeClient()
        provider._initialized = True

        chunks = []
        async for chunk in provider.stream_response(messages=[{"role": "user", "content": "hi"}]):
            chunks.append(chunk)

        assert chunks == ["Hello", " world", "!"]  # None-content chunk skipped

    asyncio.run(run())


def test_openai_provider_stream_response_raises_if_not_initialized():
    async def run():
        from brain.providers.openai import OpenAIProvider

        provider = OpenAIProvider({})
        with pytest.raises(RuntimeError, match="not initialized"):
            async for _ in provider.stream_response(messages=[]):
                pass

    asyncio.run(run())


# --- ResilientProvider streaming passthrough (10.1/10.3) -------------------

def test_resilient_provider_stream_response_passes_through_chunks():
    async def run():
        from brain.resilience.provider_resilience import ResilientProvider

        class FakeStreamingInner:
            name = "fake"

            async def stream_response(self, messages, **kwargs):
                for c in ["a", "b", "c"]:
                    yield c

        wrapped = ResilientProvider(FakeStreamingInner())
        chunks = [c async for c in wrapped.stream_response(messages=[])]
        assert chunks == ["a", "b", "c"]

    asyncio.run(run())


def test_resilient_provider_stream_response_fails_fast_when_circuit_open():
    async def run():
        from brain.resilience.provider_resilience import ResilientProvider
        from brain.resilience.circuit_breaker import CircuitBreaker, CircuitOpenError

        class FakeStreamingInner:
            name = "fake"
            called = False

            async def stream_response(self, messages, **kwargs):
                FakeStreamingInner.called = True
                yield "should not happen"

        breaker = CircuitBreaker("stream-test", failure_threshold=1, recovery_timeout=60)

        async def fails():
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            await breaker.call(fails)

        wrapped = ResilientProvider(FakeStreamingInner(), circuit_breaker=breaker)
        with pytest.raises(CircuitOpenError):
            async for _ in wrapped.stream_response(messages=[]):
                pass
        assert FakeStreamingInner.called is False

    asyncio.run(run())


def test_resilient_provider_stream_response_raises_not_implemented_without_inner_support():
    async def run():
        from brain.resilience.provider_resilience import ResilientProvider

        class NonStreamingInner:
            name = "fake"

        wrapped = ResilientProvider(NonStreamingInner())
        with pytest.raises(NotImplementedError):
            async for _ in wrapped.stream_response(messages=[]):
                pass

    asyncio.run(run())


# --- WorkflowEngine.stream_execution (10.3) --------------------------------

class _FakeStreamingProvider:
    name = "openai"

    def __init__(self, words, close_tracker=None, hang_after=None):
        self.words = words
        self.close_tracker = close_tracker if close_tracker is not None else []
        self.hang_after = hang_after

    async def initialize(self):
        return True

    async def close(self):
        self.close_tracker.append(1)

    async def stream_response(self, messages, **kwargs):
        for i, word in enumerate(self.words):
            if self.hang_after is not None and i == self.hang_after:
                await asyncio.sleep(10)  # simulate a hung stream; test will cancel before this
            yield word


def test_workflow_engine_stream_execution_yields_chunks_and_records_execution(monkeypatch):
    async def run():
        import brain.providers as providers_pkg
        from brain.cortex.workflow_engine import WorkflowEngine
        from brain.specs import BrainRequest, UserContext, AgentExecutionSpec, ProviderSpec, ProcessingSpec

        fake = _FakeStreamingProvider(["Hi", " there"])
        monkeypatch.setattr(providers_pkg, "create_provider", lambda t, c: fake)

        engine = WorkflowEngine()
        request = BrainRequest(
            id="stream-1", application="general", message="hi",
            user_context=UserContext(user_id="u", session_id="s", is_authenticated=False),
        )
        specs = AgentExecutionSpec(
            data_sources=[], tools=[],
            provider=ProviderSpec(provider_type="openai", model="gpt-4o-mini"),
            processing=ProcessingSpec(execution_strategy="direct"),
        )

        chunks = [c async for c in engine.stream_execution(specs, request)]
        assert chunks == ["Hi", " there"]
        assert fake.close_tracker == [1]  # managed_provider closed it exactly once

        recorded = engine.executions.get("stream-1") or next(
            (v for v in engine.executions.values() if v.get("final_content") == "Hi there"), None
        )
        assert recorded is not None
        assert recorded["final_content"] == "Hi there"
        assert recorded["status"] == "completed"

    asyncio.run(run())


def test_workflow_engine_stream_execution_falls_back_to_single_chunk_without_streaming_support(monkeypatch):
    """Providers without stream_response (e.g. Gemini, per Task 10.1's scope) degrade gracefully."""
    async def run():
        import brain.providers as providers_pkg
        from brain.cortex.workflow_engine import WorkflowEngine
        from brain.specs import BrainRequest, UserContext, AgentExecutionSpec, ProviderSpec, ProcessingSpec

        class NonStreamingProvider:
            name = "gemini"

            async def initialize(self):
                return True

            async def close(self):
                pass

            async def generate_response(self, messages, **kwargs):
                return {"success": True, "content": "full response at once", "metadata": {}}

        monkeypatch.setattr(providers_pkg, "create_provider", lambda t, c: NonStreamingProvider())

        engine = WorkflowEngine()
        request = BrainRequest(
            id="stream-2", application="general", message="hi",
            user_context=UserContext(user_id="u", session_id="s", is_authenticated=False),
        )
        specs = AgentExecutionSpec(
            data_sources=[], tools=[],
            provider=ProviderSpec(provider_type="gemini", model="gemini-pro"),
            processing=ProcessingSpec(execution_strategy="direct"),
        )

        chunks = [c async for c in engine.stream_execution(specs, request)]
        assert chunks == ["full response at once"]

    asyncio.run(run())


def _engine_request_specs(request_id, provider_type="openai", model="gpt-4o-mini"):
    from brain.cortex.workflow_engine import WorkflowEngine
    from brain.specs import BrainRequest, UserContext, AgentExecutionSpec, ProviderSpec, ProcessingSpec

    request = BrainRequest(
        id=request_id, application="general", message="hi",
        user_context=UserContext(user_id="u", session_id="s", is_authenticated=False),
    )
    specs = AgentExecutionSpec(
        data_sources=[], tools=[],
        provider=ProviderSpec(provider_type=provider_type, model=model),
        processing=ProcessingSpec(execution_strategy="direct"),
    )
    return WorkflowEngine(), request, specs


def test_workflow_engine_stream_execution_cleans_up_on_client_disconnect(monkeypatch):
    """
    A client that disconnects while the reply is still being buffered must
    still get the provider closed.
    """
    async def run():
        import brain.providers as providers_pkg

        close_tracker = []
        fake = _FakeStreamingProvider(["one", "two", "three"], close_tracker=close_tracker, hang_after=2)
        monkeypatch.setattr(providers_pkg, "create_provider", lambda t, c: fake)
        engine, request, specs = _engine_request_specs("stream-disconnect")

        first_chunk = asyncio.create_task(engine.stream_execution(specs, request).__anext__())
        await asyncio.sleep(0.2)
        assert not first_chunk.done(), "nothing may be sent before the whole reply is validated"
        first_chunk.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_chunk

        assert close_tracker == [1]

    asyncio.run(run())


def test_workflow_engine_stream_execution_never_sends_blocked_output(monkeypatch):
    async def run():
        import brain.providers as providers_pkg
        from brain.guardrails.fallback_handler import FALLBACK_MESSAGES

        # SSN split across chunks: only a check on the full text can catch it
        fake = _FakeStreamingProvider(["Your SSN is 123-", "45-6789."])
        monkeypatch.setattr(providers_pkg, "create_provider", lambda t, c: fake)
        engine, request, specs = _engine_request_specs("stream-blocked")

        chunks = [c async for c in engine.stream_execution(specs, request)]
        assert chunks == [FALLBACK_MESSAGES["banned_pattern"]]
        assert next(iter(engine.executions.values()))["final_content"] == chunks[0]

    asyncio.run(run())


def test_workflow_engine_stream_execution_handles_wrapped_non_streaming_provider(monkeypatch):
    """create_provider wraps in ResilientProvider, which always *has* stream_response."""
    async def run():
        import brain.providers as providers_pkg
        from brain.resilience.provider_resilience import ResilientProvider

        class NonStreamingInner:
            name = "gemini-wrapped"

            async def initialize(self):
                return True

            async def close(self):
                pass

            async def generate_response(self, messages, **kwargs):
                return {"success": True, "content": "all at once", "metadata": {}}

        monkeypatch.setattr(providers_pkg, "create_provider", lambda t, c: ResilientProvider(NonStreamingInner()))
        engine, request, specs = _engine_request_specs("stream-wrapped", "gemini", "gemini-1.5-flash")

        assert [c async for c in engine.stream_execution(specs, request)] == ["all at once"]

    asyncio.run(run())


def test_workflow_engine_execute_plan_applies_output_guardrails(monkeypatch):
    async def run():
        import brain.providers as providers_pkg
        from types import SimpleNamespace
        from brain.guardrails.fallback_handler import FALLBACK_MESSAGES

        class LeakyProvider:
            name = "openai"

            async def initialize(self):
                return True

            async def close(self):
                pass

            async def generate_response(self, messages, **kwargs):
                return {"success": True, "content": "Your SSN is 123-45-6789.", "metadata": {}}

        monkeypatch.setattr(providers_pkg, "create_provider", lambda t, c: LeakyProvider())
        engine, request, specs = _engine_request_specs("plan-blocked")
        monkeypatch.setattr(engine, "_validate_response_quality", AsyncMock(return_value={"is_valid": True, "confidence": 1.0}))

        result = await engine.execute_plan(SimpleNamespace(optimized_specs=specs), request)

        assert result["content"] == FALLBACK_MESSAGES["banned_pattern"]
        assert result["success"] is True and result["execution_id"]
        assert result["metadata"]["guardrails"]["failed_policies"] == ["banned_pattern"]
        assert "_guardrails_report" not in result

    asyncio.run(run())


# --- ZoeAgent / ZoeService streaming (10.2) --------------------------------

def test_zoe_service_stream_message_respects_safety_redirect(monkeypatch):
    """
    The streaming path must go through the same harmful-content redirect
    check as process_message - never call an LLM at all for a message that
    should be redirected.
    """
    async def run():
        from agents.zoe.zoe_service import ZoeService

        service = ZoeService()
        await service.initialize()
        try:
            llm_was_called = {"value": False}

            original_stream_response = service.zoe_agent.stream_response

            async def spy_stream_response(request):
                llm_was_called["value"] = True
                async for c in original_stream_response(request):  # pragma: no cover
                    yield c

            monkeypatch.setattr(service.zoe_agent, "stream_response", spy_stream_response)
            monkeypatch.setattr(
                service.zoe_core, "create_brain_request",
                lambda **kwargs: {
                    "session_id": kwargs.get("session_id") or "redirect-session",
                    "redirect_info": {
                        "should_redirect": True,
                        "response": "I'm concerned about what you shared - here are some resources.",
                        "is_harmful": True,
                    },
                },
            )

            chunks = [c async for c in service.stream_message(message="something concerning", session_id="redirect-session")]
            assert chunks == ["I'm concerned about what you shared - here are some resources."]
            assert llm_was_called["value"] is False
        finally:
            await service.shutdown()

    asyncio.run(run())


def test_zoe_agent_stream_response_delegates_to_cortex_streaming(monkeypatch):
    async def run():
        from plugins.zoe_agent import ZoeAgent
        from brain.specs import AgentConfig, BrainRequest, UserContext

        agent = ZoeAgent(AgentConfig(agent_id="zoe"))
        await agent.initialize(agent.config)

        async def fake_stream(specs, request):
            for word in ["Hi", " friend"]:
                yield word

        monkeypatch.setattr(agent.cortex, "process_agent_request_streaming", fake_stream)
        monkeypatch.setattr(agent.zoe_core, "post_process_response", lambda text, ctx: text)  # no supplement

        request = BrainRequest(
            id="zoe-stream-1", application="chatbot", message="hi",
            user_context=UserContext(user_id="u", session_id="s", is_authenticated=False),
        )

        chunks = [c async for c in agent.stream_response(request)]
        assert chunks == ["Hi", " friend"]

    asyncio.run(run())


# --- SSE endpoint integration (10.4/10.5/10.6) -----------------------------

def _parse_sse_frames(response):
    frames = []
    for line in response.iter_lines():
        if line and line.startswith("data: "):
            frames.append(json.loads(line[len("data: "):]))
    return frames


def test_sse_endpoint_streams_multiple_chunks_then_done(monkeypatch):
    import main
    import brain.providers as providers_pkg

    class FakeStreamingProvider:
        name = "openai"

        async def initialize(self):
            return True

        async def close(self):
            pass

        async def health_check(self):
            return {"healthy": True}

        async def stream_response(self, messages, **kwargs):
            for word in ["Hello", " there", "!"]:
                yield word

        async def generate_response(self, messages, **kwargs):
            return {"success": True, "content": "Hello there!", "metadata": {}}

    monkeypatch.setattr(providers_pkg, "create_provider", lambda t, c: FakeStreamingProvider())

    with TestClient(main.app) as client:
        with client.stream("POST", "/api/zoe/chat/stream", json={"message": "hi"}) as r:
            assert r.status_code == 200
            assert "text/event-stream" in r.headers["content-type"]
            assert "X-Correlation-ID" in r.headers
            frames = _parse_sse_frames(r)

    chunk_frames = [f for f in frames if f["type"] == "chunk"]
    done_frames = [f for f in frames if f["type"] == "done"]
    assert len(chunk_frames) == 3
    assert "".join(f["content"] for f in chunk_frames) == "Hello there!"
    assert len(done_frames) == 1
    assert done_frames[0]["session_id"]


def test_sse_endpoint_reports_error_frame_on_provider_failure(monkeypatch):
    """
    Simulate provider initialization failure independently of credentials.
    The failure must surface as a single error SSE frame with HTTP 200,
    rather than an unhandled HTTP 500.
    """
    import main
    import brain.providers as providers_pkg

    class FailingProvider:
        name = "openai"

        def __init__(self):
            self.initialize = AsyncMock(return_value=False)
            self.close = AsyncMock()

        async def health_check(self):
            return {"healthy": True}

    provider = FailingProvider()

    monkeypatch.setattr(
        providers_pkg,
        "create_provider",
        lambda t, c: provider,
    )

    with TestClient(main.app) as client:
        with client.stream("POST", "/api/zoe/chat/stream", json={"message": "hi"}) as r:
            assert r.status_code == 200
            frames = _parse_sse_frames(r)

    assert len(frames) == 1
    assert frames[0]["type"] == "error"
    assert frames[0]["error"]
    assert frames[0]["error"] == (
        "Unable to complete the response safely. Please try again later."
    )
    provider.initialize.assert_awaited()
    provider.close.assert_awaited()


def test_sse_endpoint_rejects_ace_score_restricted_chat():
    import main

    with TestClient(main.app) as client:
        response = client.post(
            "/api/zoe/chat/stream",
            json={"message": "hi", "user_context": {"ace_score": 5}},
        )
        assert response.status_code == 403


def test_sse_endpoint_validates_blank_message():
    import main

    with TestClient(main.app) as client:
        response = client.post("/api/zoe/chat/stream", json={"message": "   "})
        assert response.status_code == 422


def test_workflow_engine_stream_execution_treats_none_content_as_empty(monkeypatch):
    """Gemini returns content=None for blocked/empty replies; that must hit the fallback, not crash."""
    async def run():
        import brain.providers as providers_pkg
        from brain.guardrails.fallback_handler import FALLBACK_MESSAGES

        class NoneContentProvider:
            name = "gemini"

            async def initialize(self):
                return True

            async def close(self):
                pass

            async def generate_response(self, messages, **kwargs):
                return {"success": True, "content": None, "metadata": {}}

        monkeypatch.setattr(providers_pkg, "create_provider", lambda t, c: NoneContentProvider())
        engine, request, specs = _engine_request_specs("stream-none", "gemini", "gemini-1.5-flash")

        chunks = [c async for c in engine.stream_execution(specs, request)]
        assert chunks == [FALLBACK_MESSAGES["empty_or_degenerate"]]

    asyncio.run(run())


@pytest.mark.parametrize("detected", [True, False])
def test_streaming_trauma_context_restored(monkeypatch, detected):
    async def run():
        import brain.providers as providers_pkg
        from brain.guardrails.trauma_context import trauma_guidance_required

        engine, request, specs = _engine_request_specs("trauma-restore")
        observed = []
        original_build = engine._build_messages_node

        async def build_messages(state):
            observed.append(trauma_guidance_required.get())
            return await original_build(state)

        class CheckingProvider(_FakeStreamingProvider):
            async def stream_response(self, messages, **kwargs):
                assert trauma_guidance_required.get() is False
                yield "Here is a helpful response."

        monkeypatch.setattr(engine, "_build_messages_node", build_messages)
        monkeypatch.setattr(
            providers_pkg, "create_provider",
            lambda t, c: CheckingProvider([]),
        )

        token = trauma_guidance_required.set(False)
        try:
            async for _ in engine.stream_execution(
                specs, request, trauma_detected=detected
            ):
                assert trauma_guidance_required.get() is False

            assert observed == [detected]
            assert trauma_guidance_required.get() is False
        finally:
            trauma_guidance_required.reset(token)

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [True, False])
def test_streaming_trauma_context_failure_cleanup(monkeypatch, cancel):
    async def run():
        from brain.guardrails.trauma_context import trauma_guidance_required

        engine, request, specs = _engine_request_specs("trauma-cleanup")
        observed = []

        async def failing_build(state):
            observed.append(trauma_guidance_required.get())
            if cancel:
                raise asyncio.CancelledError()
            raise RuntimeError("Simulated message-building failure")

        monkeypatch.setattr(engine, "_build_messages_node", failing_build)

        token = trauma_guidance_required.set(False)
        try:
            try:
                async for _ in engine.stream_execution(
                    specs, request, trauma_detected=True
                ):
                    pass
            except (RuntimeError, asyncio.CancelledError):
                pass

            assert observed == [True]
            assert trauma_guidance_required.get() is False
        finally:
            trauma_guidance_required.reset(token)

    asyncio.run(run())


def test_streaming_trauma_context_concurrent_isolation(monkeypatch):
    async def run():
        import brain.providers as providers_pkg
        from brain.guardrails.trauma_context import trauma_guidance_required

        engine, request_a, specs_a = _engine_request_specs("trauma-a")
        _, request_b, specs_b = _engine_request_specs("trauma-b")

        original_build = engine._build_messages_node
        both_entered = asyncio.Event()
        observed = {}

        async def build_messages(state):
            request_id = state["request"].id
            before = trauma_guidance_required.get()
            observed[request_id] = [before]

            if len(observed) == 2:
                both_entered.set()

            await asyncio.wait_for(both_entered.wait(), timeout=5)
            observed[request_id].append(trauma_guidance_required.get())

            return await original_build(state)

        monkeypatch.setattr(engine, "_build_messages_node", build_messages)
        monkeypatch.setattr(
            providers_pkg, "create_provider",
            lambda t, c: _FakeStreamingProvider(["Helpful response."]),
        )

        async def consume(request, specs, detected):
            token = trauma_guidance_required.set(False)
            try:
                chunks = [
                    chunk async for chunk in engine.stream_execution(
                        specs, request, trauma_detected=detected
                    )
                ]
                assert chunks
                assert trauma_guidance_required.get() is False
            finally:
                trauma_guidance_required.reset(token)

        await asyncio.gather(
            consume(request_a, specs_a, True),
            consume(request_b, specs_b, False),
        )

        assert observed == {
            "trauma-a": [True, True],
            "trauma-b": [False, False],
        }

    asyncio.run(run())


@pytest.mark.parametrize("strategy", ["direct", "reasoned", "adaptive"])
@pytest.mark.parametrize("outcome", ["success", "exception", "cancel"])
def test_nonstreaming_trauma_context_cleanup(
    monkeypatch, strategy, outcome
):
    async def run():
        from types import SimpleNamespace
        from brain.cortex.cortex import CortexFlow
        from brain.guardrails.trauma_context import trauma_guidance_required

        cortex = CortexFlow({"providers": {"openai": {"enabled": False}}})
        await cortex.initialize()

        _, request, specs = _engine_request_specs("nonstream-trauma")
        request.message = "I am recovering from trauma."
        specs.processing.execution_strategy = strategy

        monkeypatch.setattr(
            cortex.provider_registry,
            "check_provider_and_model",
            lambda *args: (True, [], None),
        )

        monkeypatch.setattr(
            cortex,
            "create_execution_plan",
            AsyncMock(return_value=SimpleNamespace(optimized_specs=specs)),
        )
        monkeypatch.setattr(
            cortex,
            "_validate_reasoning_output",
            lambda *args: {"valid": True},
        )

        observed = []

        async def execute(plan, req):
            observed.append(trauma_guidance_required.get())
            if outcome == "cancel":
                raise asyncio.CancelledError()
            if outcome == "exception":
                raise RuntimeError("Simulated execution failure")
            return {"success": True, "content": "Helpful response."}

        method = (
            "execute_agent_request"
            if strategy == "direct"
            else "execute_plan"
        )
        monkeypatch.setattr(cortex, method, execute)

        token = trauma_guidance_required.set(False)
        try:
            if outcome == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await cortex.process_agent_request(specs, request)
            else:
                result = await cortex.process_agent_request(specs, request)
                assert result["success"] is (outcome == "success")

            assert observed == [True]
            assert trauma_guidance_required.get() is False
        finally:
            trauma_guidance_required.reset(token)
            await cortex.shutdown()

    asyncio.run(run())


def test_nonstreaming_trauma_context_concurrent_isolation(monkeypatch):
    async def run():
        from brain.cortex.cortex import CortexFlow
        from brain.guardrails.trauma_context import trauma_guidance_required

        cortex = CortexFlow({"providers": {"openai": {"enabled": False}}})
        await cortex.initialize()

        _, request_a, specs_a = _engine_request_specs("normal-trauma-a")
        _, request_b, specs_b = _engine_request_specs("normal-trauma-b")

        request_a.message = "I am recovering from trauma."
        request_b.message = "How can I improve my emotional well-being?"

        monkeypatch.setattr(
            cortex.provider_registry,
            "check_provider_and_model",
            lambda *args: (True, [], None),
        )

        observed = {}
        both_entered = asyncio.Event()

        async def execute(plan, request):
            observed[request.id] = [trauma_guidance_required.get()]

            if len(observed) == 2:
                both_entered.set()

            await asyncio.wait_for(both_entered.wait(), timeout=5)
            observed[request.id].append(trauma_guidance_required.get())

            return {"success": True, "content": "Helpful response."}

        monkeypatch.setattr(cortex, "execute_agent_request", execute)

        async def consume(specs, request):
            token = trauma_guidance_required.set(False)
            try:
                result = await cortex.process_agent_request(specs, request)
                assert result["success"] is True
                assert trauma_guidance_required.get() is False
            finally:
                trauma_guidance_required.reset(token)

        try:
            await asyncio.gather(
                consume(specs_a, request_a),
                consume(specs_b, request_b),
            )

            assert observed == {
                "normal-trauma-a": [True, True],
                "normal-trauma-b": [False, False],
            }
        finally:
            await cortex.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("agent_type", ["zoe", "echo"])
def test_trauma_guidance_preserves_original_agent_prompt(
    monkeypatch, agent_type
):
    async def run():
        import brain.providers as providers_pkg
        from copy import deepcopy

        engine, request, specs = _engine_request_specs("prompt-preservation")

        specs.agent_metadata = {
            "agent_type": agent_type,
            "messages_context": {
                "system_prompt": "Provide helpful responses.",
                "conversation_history": [],
            },
        }

        original_metadata = deepcopy(specs.agent_metadata)
        prompts = []

        class RecordingProvider(_FakeStreamingProvider):
            async def stream_response(self, messages, **kwargs):
                prompts.append([
                    item["content"]
                    for item in messages
                    if item["role"] == "system"
                ])
                yield "Helpful response."

        monkeypatch.setattr(
            providers_pkg,
            "create_provider",
            lambda t, c: RecordingProvider([]),
        )

        for detected in (False, True, False):
            chunks = [
                chunk async for chunk in engine.stream_execution(
                    specs, request, trauma_detected=detected
                )
            ]
            assert chunks
            assert specs.agent_metadata == original_metadata

        assert len(prompts) == 3
        assert prompts[0] == prompts[2]

        marker = "Do not assume a personal trauma history, diagnosis,"

        if agent_type == "zoe":
            assert marker not in "\n".join(prompts[0])
            assert marker in "\n".join(prompts[1])
        else:
            assert prompts[0] == prompts[1] == prompts[2]
            assert marker not in "\n".join(prompts[1])

    asyncio.run(run())
