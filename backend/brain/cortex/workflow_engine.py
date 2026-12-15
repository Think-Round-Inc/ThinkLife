"""
Workflow Engine - LangGraph-based orchestrator

US 1.1 (Multi-Agent Orchestration & Workflow Reliability): every agent - Zoe
today, FAQ and Bard once they are Brain plugins - runs this one standard
graph. A WorkflowProfile per agent (brain/cortex/workflow_profiles.py) sets
its limits, fallback providers and safety checks.

    initialize ──┬─> query_data_sources ─┬─> gather_context -> build_messages -> call_provider
                 └─> execute_tools ──────┘          (both in parallel when enabled)
    call_provider  -> check_safety -> validate_response -> finalize
                   ↘ (still failing after retries) fallback_provider -> check_safety
    any unrecoverable failure -> escalate -> finalize

Failure handling (see docs/workflows/README.md for the full table):
  * transient provider errors (timeout, 429, 5xx, connection) are retried with
    exponential backoff inside call_provider
  * a provider still failing after retries goes to fallback_provider, which
    tries each fallback model in the profile once
  * a policy block from check_safety is never retried
  * a weak answer loops back to build_messages with feedback, up to
    ProcessingSpec.max_iterations
  * anything unrecoverable ends in escalate: a safe message, status
    "escalated", and the reason in the response metadata

Checkpointing: the graph is compiled with a checkpointer (in memory by
default, see workflow_checkpoint.py) and thread_id = execution_id, so a run that
crashed or was cut off by the hard time cap can be resumed with
resume_execution().

Shared setup (Epic 5, US 5.1/5.2): every provider call goes through
managed_provider and the engine's provider_semaphore
(MAX_CONCURRENT_PROVIDER_CALLS). Retries happen in one place, the workflow:
ResilientProvider's own retries are turned off for workflow calls, while its
circuit breaker stays on (an open circuit goes straight to the fallback
model). Data sources and tools run concurrently, tools through
run_tool_with_retry. Settings and API keys come from config/settings.py.

Streaming: stream_execution() runs the same preparation steps, buffers the
whole reply (with the same retries and fallback models), checks it with the
output policies, and only then sends it to the client in chunks.

Observability (Epic 4): every run reports per-stage latency and real token
cost. Each node returns the seconds it took and the dollars it spent; reducers
on WorkflowState add them up across retries and fallbacks, and finalize turns
them into metadata.latency_ms / metadata.actual_cost_usd. Langfuse spans carry
the model, token usage and prompt version (helpers in evaluation/ are no-ops
when tracing is off).

Only plain, serialisable data lives in WorkflowState. The live request and
agent specs travel in LangGraph's runtime context (WorkflowContext), which is
not checkpointed. Nodes can also be called directly with the request and
specs in the state dict (stream_execution and some tests do this).
"""

import asyncio
import dataclasses
import json
import logging
import operator
import random
import re
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Annotated, AsyncGenerator, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from ..lifecycle import DEFAULT_TOOL_TIMEOUT_SECONDS, managed_provider
from ..resilience import ResilientProvider, run_tool_with_retry
from ..specs import WorkflowProfile, WorkflowStatus
from . import workflow_settings
from .workflow_checkpoint import create_checkpointer, keep_completed_checkpoints, prune_stale_checkpoints
from .workflow_errors import (
    PolicyBlockedError,
    ProviderUnavailableError,
    TransientProviderError,
    ProviderTimeoutError,
    classify_provider_error,
    failure_kind,
    is_retryable,
)
from .workflow_profiles import resolve_workflow_profile
from evaluation import (
    CostEstimator,
    score_current_trace,
    start_span,
    update_current_generation,
    update_current_span,
)

logger = logging.getLogger(__name__)

# Conditional Langfuse import for tracing
try:
    from langfuse import observe
except ImportError:
    def observe(name=None, **kwargs):
        def decorator(func):
            return func
        return decorator


# Bump on any change to the graph's nodes or edges, and regenerate the
# diagrams (python scripts/export_workflow_diagrams.py). Stamped into every
# response's metadata so each answer can be traced to a graph version.
WORKFLOW_VERSION = "1.2.0"

# Node names - one place, used by the graph, the routers and the docs.
NODE_INITIALIZE = "initialize"
NODE_QUERY_DATA_SOURCES = "query_data_sources"
NODE_EXECUTE_TOOLS = "execute_tools"
NODE_GATHER_CONTEXT = "gather_context"
NODE_BUILD_MESSAGES = "build_messages"
NODE_CALL_PROVIDER = "call_provider"
NODE_FALLBACK_PROVIDER = "fallback_provider"
NODE_CHECK_SAFETY = "check_safety"
NODE_VALIDATE_RESPONSE = "validate_response"
NODE_ESCALATE = "escalate"
NODE_FINALIZE = "finalize"

# Routes out of call_provider
PROVIDER_ANSWERED = "answered"
PROVIDER_FALLBACK = "fallback"
PROVIDER_ESCALATE = "escalate"

# Why a run was escalated
ESCALATION_PROVIDER_FAILURE = "provider_failure"
ESCALATION_POLICY_BLOCK = "policy_block"
ESCALATION_QUALITY_EXHAUSTED = "quality_exhausted"
ESCALATION_TIMEOUT = "timeout"

# Escalations where the safe message is a proper answer for the user. For the
# others, success=False so the agent shows its own fallback (e.g. Zoe's), as it
# did before when the provider errored.
_ESCALATIONS_ANSWERED = {ESCALATION_POLICY_BLOCK, ESCALATION_QUALITY_EXHAUSTED}

_LOW_CONFIDENCE_MESSAGE = "I'm not confident I can provide an accurate answer to that question right now."

_MAX_TRACKED_EXECUTIONS = 500

# How often a long-running server prunes old checkpoints (also done on startup)
_PRUNE_INTERVAL_SECONDS = 3600.0

# Stage names for the latency breakdown (Epic 4). Fallback models count as
# llm_generation: it is still time spent waiting for an answer.
STAGE_RETRIEVAL = "retrieval"
STAGE_LLM_GENERATION = "llm_generation"
STAGE_VALIDATION = "validation"


def _extract_usage_details(metadata: Dict[str, Any]) -> Optional[Dict[str, int]]:
    usage = (metadata or {}).get("usage") or {}
    details = {
        k: usage[k]
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance(usage.get(k), int)
    }
    return details or None


def _add_stage_durations(current: Optional[Dict[str, float]], new: Optional[Dict[str, float]]) -> Dict[str, float]:
    """Reducer: add each node's seconds to the running total for its stage."""
    total = dict(current or {})
    for stage, seconds in (new or {}).items():
        total[stage] = total.get(stage, 0.0) + seconds
    return total


# WorkflowState keys whose reducer is operator.add (lists appended by each node)
_APPENDED_KEYS = {"data_source_results", "tool_results", "errors", "execution_steps", "failures"}


class WorkflowState(TypedDict, total=False):
    """
    State shared by all nodes of one run. Must stay serialisable (it is
    checkpointed). List fields with operator.add are appended to by each
    node, which is what lets the parallel branches both write.
    """
    # Identity
    execution_id: str
    agent_type: str
    workflow_version: str

    # Routing plan, fixed at initialize
    use_data_sources: bool
    use_tools: bool

    # Intermediate
    data_source_results: Annotated[List[Dict[str, Any]], operator.add]
    tool_results: Annotated[List[Dict[str, Any]], operator.add]
    messages: List[Dict[str, str]]
    context: Dict[str, Any]

    # Output
    llm_response: Optional[Dict[str, Any]]
    final_content: Optional[str]
    provider_used: Optional[str]
    provider_route: Optional[str]  # answered | fallback | escalate, set by call_provider

    # Metadata
    errors: Annotated[List[str], operator.add]
    execution_steps: Annotated[List[str], operator.add]
    status: str
    start_time: float
    deadline: float
    end_time: Optional[float]

    # Quality loop
    validation_attempts: int
    max_validation_runs: int
    validation_feedback: Optional[str]
    validation_mode: Optional[str]
    is_validated: bool
    confidence_score: float

    # Failure handling
    fallbacks_available: int
    active_fallback: Optional[int]  # index into profile.fallback_providers, None = primary
    failures: Annotated[List[Dict[str, Any]], operator.add]
    escalation_reason: Optional[str]
    safety: Optional[Dict[str, Any]]
    interrupted: bool  # cut off by the hard time cap before the graph finished; resumable

    # Observability (Epic 4). Nodes return only their own share; the reducers
    # sum across quality retries and fallbacks. latency_ms is the rounded
    # breakdown written once at finalize.
    stage_durations: Annotated[Dict[str, float], _add_stage_durations]
    latency_ms: Dict[str, float]
    total_cost_usd: Annotated[float, operator.add]


@dataclass
class WorkflowContext:
    """Per-run objects that are not checkpointed (LangGraph runtime context)."""
    request: Any  # BrainRequest
    specs: Any  # AgentExecutionSpec
    profile: WorkflowProfile


def _deadline_passed(state: WorkflowState) -> bool:
    deadline = state.get("deadline")
    return bool(deadline) and time.time() >= deadline


def _retry_deadline(deadline: Optional[float], profile: WorkflowProfile, fallback_left: bool) -> Optional[float]:
    """
    Latest time a retry of the current model may start. With a fallback model
    left, one call's worth of the budget is kept for it, so a model that keeps
    failing slowly (e.g. a 504 after 10s) cannot spend the time the fallback needs.
    """
    if deadline and fallback_left:
        return deadline - profile.provider_timeout_seconds
    return deadline


class WorkflowEngine:
    """LangGraph-based workflow orchestrator"""

    def __init__(self, checkpointer_kind: Optional[str] = None, checkpoint_path: Optional[str] = None):
        self._checkpointer_kind = checkpointer_kind
        self._checkpoint_path = checkpoint_path
        self.checkpointer = None
        self._checkpoint_conn = None
        self._graphs: Dict[tuple, Any] = {}
        # Recent runs, newest last. Graph runs keep a summary without message
        # content; streaming runs also keep the text that was sent.
        self.executions: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._executions_lock = asyncio.Lock()
        self._max_tracked_executions = _MAX_TRACKED_EXECUTIONS
        self._last_prune = time.monotonic()
        self._prune_task: Optional[asyncio.Task] = None
        # Vector sources are opened once per retrieval config and reused (Epic 3)
        self._vector_sources: Dict[str, Any] = {}
        self._vector_source_lock = asyncio.Lock()
        self._vector_failures: Dict[str, tuple] = {}
        self._vector_failure_cooldown = 30.0
        self._vector_sources_closing = False
        self._vector_close_tasks: set = set()
        self._policy_validator = None
        self._initialized = False
        self._loop = None  # event loop the checkpoint store's connection belongs to
        self.graph = None  # graph for the default profile, kept for callers that inspect it
        # Bounds provider calls in flight across the process (US 5.x)
        self.provider_semaphore = asyncio.Semaphore(workflow_settings.current().max_concurrent_provider_calls)

    async def initialize(self):
        loop = asyncio.get_running_loop()
        if self._initialized and self._loop is loop:
            return
        if self._initialized:
            # The shared engine is now used from a different event loop (tests
            # and the evaluators each run their own loop). Vector sources and
            # their lock belong to the old loop, so they are opened again.
            self._vector_sources.clear()
            self._vector_failures.clear()
            self._vector_source_lock = asyncio.Lock()
            if self._checkpoint_conn is None:
                # An in-memory store has no connection and is kept as it is.
                self._loop = loop
                return
            # The SQLite connection cannot be used or closed from this loop,
            # so a new one is opened on the same file.
            logger.debug("Workflow engine moved to a new event loop; reopening its checkpoint store")
            self._checkpoint_conn = None
            self._graphs.clear()
        self._loop = loop
        self._vector_sources_closing = False
        self.checkpointer, self._checkpoint_conn = await create_checkpointer(
            self._checkpointer_kind, self._checkpoint_path
        )
        try:
            await prune_stale_checkpoints(
                self.checkpointer, workflow_settings.current().workflow_checkpoint_max_age_hours
            )
        except Exception:
            logger.exception("Could not prune old workflow checkpoints")
        self._last_prune = time.monotonic()
        self.graph = self.get_graph(WorkflowProfile())
        self._initialized = True
        logger.info("Workflow Engine initialized (workflow v%s)", WORKFLOW_VERSION)

    # ------------------------------------------------------------------ #
    # Graph construction
    # ------------------------------------------------------------------ #

    def get_graph(self, profile: Optional[WorkflowProfile] = None):
        """
        The compiled graph (built once). The graph is the same for every agent;
        per-agent settings are read from the profile in runtime context.
        `profile` is accepted for callers that pass one.
        """
        if "default" not in self._graphs:
            self._graphs["default"] = self._build_graph()
        return self._graphs["default"]

    def _build_graph(self):
        workflow = StateGraph(WorkflowState, context_schema=WorkflowContext)

        workflow.add_node(NODE_INITIALIZE, self._initialize_node)
        workflow.add_node(NODE_QUERY_DATA_SOURCES, self._query_data_sources_node)
        workflow.add_node(NODE_EXECUTE_TOOLS, self._execute_tools_node)
        workflow.add_node(NODE_GATHER_CONTEXT, self._gather_context_node)
        workflow.add_node(NODE_BUILD_MESSAGES, self._build_messages_node)
        workflow.add_node(NODE_CALL_PROVIDER, self._call_provider_node)
        workflow.add_node(NODE_FALLBACK_PROVIDER, self._fallback_provider_node)
        workflow.add_node(NODE_CHECK_SAFETY, self._check_safety_node)
        workflow.add_node(NODE_VALIDATE_RESPONSE, self._validate_response_node)
        workflow.add_node(NODE_ESCALATE, self._escalate_node)
        workflow.add_node(NODE_FINALIZE, self._finalize_node)

        workflow.add_edge(START, NODE_INITIALIZE)

        # Parallel fan-out: data sources and tools run in the same step when both
        # are enabled, and meet at gather_context.
        workflow.add_conditional_edges(
            NODE_INITIALIZE,
            self._route_after_initialize,
            [NODE_QUERY_DATA_SOURCES, NODE_EXECUTE_TOOLS, NODE_GATHER_CONTEXT],
        )
        workflow.add_edge(NODE_QUERY_DATA_SOURCES, NODE_GATHER_CONTEXT)
        workflow.add_edge(NODE_EXECUTE_TOOLS, NODE_GATHER_CONTEXT)
        workflow.add_edge(NODE_GATHER_CONTEXT, NODE_BUILD_MESSAGES)
        workflow.add_edge(NODE_BUILD_MESSAGES, NODE_CALL_PROVIDER)

        # call_provider retries transient errors itself; if it still fails it
        # routes to a fallback model, or escalates when none is left.
        workflow.add_conditional_edges(
            NODE_CALL_PROVIDER,
            self._route_after_provider,
            {PROVIDER_ANSWERED: NODE_CHECK_SAFETY, PROVIDER_FALLBACK: NODE_FALLBACK_PROVIDER,
             PROVIDER_ESCALATE: NODE_ESCALATE},
        )

        workflow.add_conditional_edges(
            NODE_FALLBACK_PROVIDER,
            self._route_after_fallback,
            {"recovered": NODE_CHECK_SAFETY, "escalate": NODE_ESCALATE},
        )
        workflow.add_conditional_edges(
            NODE_CHECK_SAFETY,
            self._route_after_safety,
            {"passed": NODE_VALIDATE_RESPONSE, "blocked": NODE_ESCALATE},
        )
        workflow.add_conditional_edges(
            NODE_VALIDATE_RESPONSE,
            self._route_after_validation,
            {"retry": NODE_BUILD_MESSAGES, "finalize": NODE_FINALIZE, "escalate": NODE_ESCALATE},
        )
        workflow.add_edge(NODE_ESCALATE, NODE_FINALIZE)
        workflow.add_edge(NODE_FINALIZE, END)

        return workflow.compile(checkpointer=self.checkpointer)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    @observe(name="workflow_execute_plan")
    async def execute_plan(self, plan: Any, request: Any) -> Dict[str, Any]:
        await self.initialize()  # no-op when already initialized on this event loop

        execution_id = str(uuid.uuid4())
        specs = plan.optimized_specs
        profile = resolve_workflow_profile(specs)
        start_time = time.time()

        initial_state: WorkflowState = {
            "execution_id": execution_id,
            "agent_type": profile.agent_type,
            "workflow_version": WORKFLOW_VERSION,
            "use_data_sources": bool(specs.data_sources and any(d.enabled for d in specs.data_sources)),
            "use_tools": bool(specs.tools and any(t.enabled for t in specs.tools)),
            "data_source_results": [],
            "tool_results": [],
            "messages": [],
            "context": {
                "plan_metadata": plan.to_dict() if hasattr(plan, "to_dict") else {},
                "session_id": getattr(getattr(request, "user_context", None), "session_id", None),
            },
            "llm_response": None,
            "final_content": None,
            "provider_used": None,
            "provider_route": None,
            "errors": [],
            "execution_steps": [],
            "status": WorkflowStatus.RUNNING.value,
            "start_time": start_time,
            "deadline": start_time + profile.run_timeout_seconds,
            "end_time": None,
            "validation_attempts": 0,
            "max_validation_runs": profile.max_iterations,
            "validation_feedback": None,
            "validation_mode": None,
            "is_validated": False,
            "confidence_score": 0.0,
            "fallbacks_available": len(profile.fallback_providers),
            "active_fallback": None,
            "failures": [],
            "escalation_reason": None,
            "safety": None,
            "stage_durations": {},
            "latency_ms": {},
            "total_cost_usd": 0.0,
        }
        self._tag_trace(execution_id, profile)
        final_state = await self._run(
            self.get_graph(profile), initial_state, execution_id,
            WorkflowContext(request=request, specs=specs, profile=profile), profile,
        )
        return await self._complete(execution_id, final_state, profile)

    async def resume_execution(self, execution_id: str, plan: Any, request: Any) -> Dict[str, Any]:
        """
        Resume a run from its last checkpoint: one that failed (a bug or crash
        in a node) or was cut off by the hard time cap. Steps that finished are
        not run again. Runs that reached finalize, including ones escalated
        because the time budget ran out between steps, have nothing left to
        resume. The caller passes the original plan and request again: they
        are runtime context, not checkpointed state.
        """
        await self.initialize()
        if self.checkpointer is None:
            raise RuntimeError("Checkpointing is disabled (WORKFLOW_CHECKPOINTER=none); cannot resume")

        specs = plan.optimized_specs
        profile = resolve_workflow_profile(specs)
        graph = self.get_graph(profile)
        config = self._config(execution_id, profile)
        snapshot = await graph.aget_state(config)
        if not snapshot or not snapshot.values:
            raise KeyError(f"No checkpoint for execution {execution_id}")

        if snapshot.next:
            logger.info("Resuming workflow %s at %s", execution_id, list(snapshot.next))
            # The time budget restarts on resume; the original run already timed out or crashed.
            await graph.aupdate_state(config, {"deadline": time.time() + profile.run_timeout_seconds})
            final_state = await self._run(
                graph, None, execution_id,
                WorkflowContext(request=request, specs=specs, profile=profile), profile,
            )
        else:
            final_state = snapshot.values
        return await self._complete(execution_id, final_state, profile)

    async def get_execution(self, execution_id: str) -> Optional[Dict[str, Any]]:
        """Summary of a recent run (from the checkpoint if kept, else from memory)."""
        if self.checkpointer is not None and self.graph is not None:
            try:
                snapshot = await self.graph.aget_state(self._config(execution_id))
                if snapshot and snapshot.values:
                    return self._summary(snapshot.values, resumable=bool(snapshot.next))
            except Exception:
                logger.debug("No checkpoint for %s", execution_id, exc_info=True)
        return self.executions.get(execution_id)

    async def stream_execution(self, specs: Any, request: Any) -> AsyncGenerator[str, None]:
        """
        Streaming counterpart to execute_plan (US 5.1), on the US 1.1 workflow.

        Runs the same preparation steps (data sources and tools in parallel,
        gather_context, build_messages), then gets the reply with the same
        transient retries and fallback models as call_provider. The whole
        reply is buffered and checked by the output policies before the first
        chunk is sent, so blocked content never reaches the client. Because
        nothing is sent until then, retrying is safe. If every provider fails,
        the error is raised for the caller to report (the SSE endpoint sends
        an error frame).
        """
        profile = resolve_workflow_profile(specs)
        ctx = WorkflowContext(request=request, specs=specs, profile=profile)
        runtime = SimpleNamespace(context=ctx)
        execution_id = str(uuid.uuid4())
        start_time = time.time()
        state: Dict[str, Any] = {
            "execution_id": execution_id,
            "agent_type": profile.agent_type,
            "workflow_version": WORKFLOW_VERSION,
            "use_data_sources": bool(getattr(specs, "data_sources", None) and any(d.enabled for d in specs.data_sources)),
            "use_tools": bool(getattr(specs, "tools", None) and any(t.enabled for t in specs.tools)),
            "data_source_results": [], "tool_results": [], "messages": [],
            "context": {"session_id": getattr(getattr(request, "user_context", None), "session_id", None)},
            "final_content": None, "provider_used": None, "errors": [], "execution_steps": [], "failures": [],
            "status": WorkflowStatus.RUNNING.value, "start_time": start_time,
            "deadline": start_time + profile.run_timeout_seconds, "end_time": None,
            "validation_attempts": 0, "confidence_score": 0.0, "escalation_reason": None, "safety": None,
            "stage_durations": {},
        }
        delivered: List[str] = []
        try:
            self._merge(state, await self._initialize_node(state))
            branches = []
            if state["use_data_sources"]:
                branches.append(self._query_data_sources_node(state, runtime))
            if state["use_tools"]:
                branches.append(self._execute_tools_node(state, runtime))
            for update in await asyncio.gather(*branches):
                self._merge(state, update)
            self._merge(state, await self._gather_context_node(state))
            self._merge(state, await self._build_messages_node(state, runtime))

            stage_t0 = time.perf_counter()
            try:
                parts, provider_used = await self._buffer_reply_with_fallback(state, ctx)
            finally:
                self._merge(state, {"stage_durations": {STAGE_LLM_GENERATION: time.perf_counter() - stage_t0}})
            state["provider_used"] = provider_used

            # Outside the provider context: a slow client must not hold a semaphore slot.
            chunks = parts
            validator = self._get_policy_validator()
            if validator is not None:
                report = validator.validate(
                    "".join(parts), {"retrieved_context": self._format_data_source_context(state)}
                )
                state["safety"] = {
                    "checked": True, "is_safe": report.is_safe,
                    "failed_policies": [r.policy_name for r in report.failed_policies()],
                    "fallback_used": report.fallback_used,
                }
                if not report.is_safe:
                    chunks = [report.final_output]
                    state["escalation_reason"] = ESCALATION_POLICY_BLOCK
            for chunk in chunks:
                if chunk:
                    delivered.append(chunk)
                    yield chunk
            state["status"] = (WorkflowStatus.ESCALATED.value if state["escalation_reason"]
                               else WorkflowStatus.COMPLETED.value)
        finally:
            state["end_time"] = time.time()
            if state["status"] == WorkflowStatus.RUNNING.value:
                state["status"] = WorkflowStatus.FAILED.value
            record = self._summary(state)
            record["mode"] = "stream"
            record["final_content"] = "".join(delivered)  # what the client was sent
            record["latency_ms"] = self._latency_breakdown(state)
            await self._record_execution(execution_id, record)

    async def _buffer_reply_with_fallback(self, state: Dict[str, Any], ctx: WorkflowContext):
        """Primary provider with transient retries, then each fallback model once."""
        profile = ctx.profile
        messages = state.get("messages") or []
        primary = getattr(ctx.specs, "provider", None)
        if primary is None:
            raise ProviderUnavailableError("No provider specified")

        candidates = [(primary, profile.provider_retry_attempts)]
        candidates += [(spec, 1) for spec in profile.fallback_providers]
        last_error: Optional[BaseException] = None
        for spec, attempts in candidates:
            if last_error is not None and _deadline_passed(state):
                break
            label = f"{spec.provider_type}:{getattr(spec, 'model', None) or 'default'}"

            async def one_attempt(spec=spec, label=label):
                try:
                    return await asyncio.wait_for(
                        self._buffer_reply(spec, messages), timeout=profile.provider_timeout_seconds
                    )
                except asyncio.TimeoutError:
                    raise ProviderTimeoutError(
                        f"{label} timed out after {profile.provider_timeout_seconds:g}s",
                        provider=spec.provider_type, model=getattr(spec, "model", None),
                    )

            fallback_left = spec is primary and bool(profile.fallback_providers)
            try:
                parts = await self._retry_transient(
                    one_attempt, attempts=attempts, profile=profile,
                    deadline=_retry_deadline(state.get("deadline"), profile, fallback_left),
                    retry_timeouts=not fallback_left,
                )
                return parts, label
            except asyncio.CancelledError:
                raise
            except Exception as e:
                last_error = e
                logger.warning("Streaming reply from %s failed (%s): %s", label, failure_kind(e), e)
                self._merge(state, {
                    "failures": [{"node": "stream", "kind": failure_kind(e), "detail": f"{label}: {str(e)[:250]}"}],
                    "errors": [f"Provider failure ({failure_kind(e)}): {e}"],
                })
        raise last_error if last_error is not None else ProviderUnavailableError("No provider answered")

    @staticmethod
    def _merge(state: Dict[str, Any], update: Optional[Dict[str, Any]]) -> None:
        """Apply a node's update outside the graph, with the same reducers as WorkflowState."""
        for key, value in (update or {}).items():
            if key in _APPENDED_KEYS:
                state[key] = list(state.get(key) or []) + list(value or [])
            elif key == "stage_durations":
                state[key] = _add_stage_durations(state.get(key), value)
            elif key == "total_cost_usd":
                state[key] = (state.get(key) or 0.0) + (value or 0.0)
            else:
                state[key] = value

    async def _get_vector_source(self, source_config: Dict[str, Any], retrying: bool = False):
        """
        Initialize once per retrieval configuration and reuse across requests.
        After a failed start, other requests wait out a cooldown; a request
        retrying its own failed start (retrying=True) tries again at once.
        """
        from ..data_sources import create_vector_data_source, DataSourceConfig
        from ..specs import DataSourceType

        config = dict(source_config)
        config.pop("filter", None)
        key = json.dumps(config, sort_keys=True)
        async with self._vector_source_lock:
            if self._vector_sources_closing:
                raise RuntimeError("Workflow vector sources are shutting down")
            failure = None if retrying else self._vector_failures.get(key)
            if failure is not None:
                retry_at, unavailable = failure
                if time.monotonic() < retry_at:
                    if unavailable:
                        return None
                    raise RuntimeError("Vector source startup cooldown active")
                self._vector_failures.pop(key, None)
            if key not in self._vector_sources:
                source = create_vector_data_source(DataSourceConfig(
                    source_id="vector_db", source_type=DataSourceType.VECTOR_DB, config=config
                ))
                try:
                    if not await source.initialize(config):
                        if getattr(source, "_unavailable", False):
                            await source.close()
                            self._vector_failures[key] = (time.monotonic() + self._vector_failure_cooldown, True)
                            return None
                        raise RuntimeError("Vector source initialization failed; see retrieval logs")
                except BaseException as exc:
                    if isinstance(exc, Exception):
                        self._vector_failures[key] = (time.monotonic() + self._vector_failure_cooldown, False)
                    try:
                        await source.close()
                    except Exception:
                        logger.exception("Failed to close partially initialized vector source")
                    raise
                self._vector_sources[key] = source
            return self._vector_sources[key]

    def _drop_vector_source(self, source: Any) -> None:
        """
        Forget a shared vector source after a query on it was cut off, so the
        next request opens a fresh one instead of reusing a connection that
        may be stuck. Closed in the background: this also
        runs while the request is being cancelled.
        """
        for key, cached in list(self._vector_sources.items()):
            if cached is not source:
                continue
            del self._vector_sources[key]

            async def close():
                try:
                    await source.close()
                except Exception:
                    logger.exception("Failed to close vector source")

            task = asyncio.ensure_future(close())
            self._vector_close_tasks.add(task)
            task.add_done_callback(self._vector_close_tasks.discard)

    async def shutdown(self):
        # Application shutdown must drain active requests before closing shared sources.
        async with self._vector_source_lock:
            self._vector_sources_closing = True
            for source in self._vector_sources.values():
                try:
                    await source.close()
                except Exception:
                    logger.exception("Failed to close vector source")
            self._vector_sources.clear()
            self._vector_failures.clear()
        if self._checkpoint_conn is not None:
            try:
                await self._checkpoint_conn.close()
            except Exception:
                logger.exception("Error closing workflow checkpoint store")
            self._checkpoint_conn = None
        self._initialized = False
        self._loop = None
        self._graphs.clear()
        logger.info("Workflow Engine shutdown")

    # ------------------------------------------------------------------ #
    # Running and packaging results
    # ------------------------------------------------------------------ #

    def _config(self, execution_id: str, profile: Optional[WorkflowProfile] = None) -> Dict[str, Any]:
        config: Dict[str, Any] = {"configurable": {"thread_id": execution_id}}
        if profile is not None:
            config["metadata"] = {"agent_type": profile.agent_type, "workflow_version": WORKFLOW_VERSION}
            # Each quality retry is 4 steps (build, call, safety, validate); the
            # rest of the run is under 10. A bounded limit turns a future routing
            # bug into a fast GraphRecursionError instead of LangGraph's default
            # of ~10,000 steps.
            config["recursion_limit"] = 4 * max(1, profile.max_iterations) + 20
        return config

    async def _run(self, graph, graph_input, execution_id: str, ctx: WorkflowContext,
                   profile: WorkflowProfile) -> WorkflowState:
        config = self._config(execution_id, profile)
        # Hard wall-clock cap: the run budget plus one in-flight provider call.
        hard_cap = profile.run_timeout_seconds + profile.provider_timeout_seconds
        try:
            return await asyncio.wait_for(graph.ainvoke(graph_input, config, context=ctx), timeout=hard_cap)
        except asyncio.TimeoutError:
            logger.warning("Workflow %s hit its hard time cap (%.0fs); escalating", execution_id, hard_cap)
            state = await self._latest_state(graph, config, graph_input)
            state = self._escalated_state(state, ESCALATION_TIMEOUT, f"Run exceeded {hard_cap:.0f}s")
            # The graph stopped mid-step, so its checkpoint can still be resumed.
            state["interrupted"] = True
            return state
        except Exception as e:
            logger.exception("Graph execution error in %s", execution_id)
            state = await self._latest_state(graph, config, graph_input)
            state = dict(state)
            state["status"] = WorkflowStatus.FAILED.value
            state["errors"] = list(state.get("errors", [])) + [f"Graph error: {e}"]
            state["end_time"] = time.time()
            return state  # type: ignore[return-value]

    async def _latest_state(self, graph, config, fallback) -> Dict[str, Any]:
        if self.checkpointer is not None:
            try:
                snapshot = await graph.aget_state(config)
                if snapshot and snapshot.values:
                    return dict(snapshot.values)
            except Exception:
                logger.debug("Could not read checkpoint", exc_info=True)
        return dict(fallback or {})

    def _escalated_state(self, state: Dict[str, Any], reason: str, detail: str) -> WorkflowState:
        state = dict(state)
        state["escalation_reason"] = reason
        state["final_content"] = self._escalation_message(reason, state)
        state["status"] = WorkflowStatus.ESCALATED.value
        state["errors"] = list(state.get("errors", [])) + [detail]
        state["failures"] = list(state.get("failures", [])) + [{"node": "workflow", "kind": reason, "detail": detail}]
        state["execution_steps"] = list(state.get("execution_steps", [])) + [NODE_ESCALATE]
        state["end_time"] = time.time()
        return state  # type: ignore[return-value]

    async def _complete(self, execution_id: str, final_state: WorkflowState, profile: WorkflowProfile) -> Dict[str, Any]:
        result = self._to_result(execution_id, final_state, profile)
        self._apply_output_guardrails(result, final_state)
        # Finished runs drop their checkpoints (they hold the prompt, incl. user
        # context); failed and interrupted runs keep them so they can be
        # resumed, until prune_stale_checkpoints removes them.
        if not self._is_resumable(final_state):
            await self._delete_checkpoint(execution_id)
        await self._record_execution(execution_id, self._summary(final_state, resumable=result["metadata"]["resumable"]))
        self._prune_if_due()
        return result

    def _prune_if_due(self) -> None:
        """
        Prune old checkpoints at most once per _PRUNE_INTERVAL_SECONDS, in the
        background, so a server that stays up for weeks does not keep failed
        runs' prompts until its next restart.
        """
        if self.checkpointer is None or time.monotonic() - self._last_prune < _PRUNE_INTERVAL_SECONDS:
            return
        if self._prune_task is not None and not self._prune_task.done():
            return
        self._last_prune = time.monotonic()

        async def prune():
            try:
                await prune_stale_checkpoints(
                    self.checkpointer, workflow_settings.current().workflow_checkpoint_max_age_hours
                )
            except Exception:
                logger.exception("Could not prune old workflow checkpoints")

        self._prune_task = asyncio.create_task(prune())

    @staticmethod
    def _is_resumable(state: Dict[str, Any]) -> bool:
        return state.get("status") == WorkflowStatus.FAILED.value or bool(state.get("interrupted"))

    def _apply_output_guardrails(self, result: Dict[str, Any], state: Dict[str, Any]) -> None:
        """
        US 2.2 output guardrails on the final result, as on staging: schema
        check, then policy check of the content. check_safety has usually
        blocked unsafe output already; its verdict is kept in
        metadata.guardrails so callers see which policy fired.
        """
        validator = self._get_policy_validator()
        if validator is None:
            return
        try:
            result.update(validator.validate_result(
                result, {"retrieved_context": self._format_data_source_context(state)}
            ))
        except Exception:
            logger.exception("Output guardrail check failed")
            return
        result.pop("_guardrails_report", None)  # dataclass, not JSON serialisable
        safety = state.get("safety") or {}
        if safety.get("checked") and not safety.get("is_safe"):
            result.setdefault("metadata", {})["guardrails"] = {
                "is_safe": False,
                "fallback_used": True,
                "failed_policies": list(safety.get("failed_policies") or []),
            }

    async def _delete_checkpoint(self, execution_id: str):
        if self.checkpointer is None or keep_completed_checkpoints():
            return
        try:
            await self.checkpointer.adelete_thread(execution_id)
        except Exception:
            logger.debug("Could not delete checkpoint %s", execution_id, exc_info=True)

    def _to_result(self, execution_id: str, state: WorkflowState, profile: WorkflowProfile) -> Dict[str, Any]:
        status = state.get("status") or WorkflowStatus.FAILED.value
        final_content = state.get("final_content")
        if final_content is None:
            llm_response = state.get("llm_response")
            final_content = llm_response.get("content", "") if isinstance(llm_response, dict) else ""
        has_content = bool(final_content and final_content.strip())
        reason = state.get("escalation_reason")

        if status == WorkflowStatus.FAILED.value:
            success = False
            final_content = f"Workflow execution failed: {(state.get('errors') or ['unknown error'])[-1]}"
        elif status == WorkflowStatus.ESCALATED.value:
            success = has_content and reason in _ESCALATIONS_ANSWERED
        else:
            success = has_content
        success = bool(success)  # the US 2.2 schema check needs a real bool

        start = state.get("start_time") or time.time()
        return {
            "success": success,
            "content": final_content or "",
            "execution_id": execution_id,
            "status": status,
            "confidence": float(state.get("confidence_score") or 0.0),
            "metadata": {
                "workflow_version": state.get("workflow_version", WORKFLOW_VERSION),
                "agent_type": state.get("agent_type", profile.agent_type),
                "execution_steps": state.get("execution_steps", []),
                "errors": state.get("errors", []),
                # Single-string form for callers that report one error (POST /api/brain)
                "error": None if success else ((state.get("errors") or [None])[-1]),
                "failures": state.get("failures", []),
                "duration_seconds": (state.get("end_time") or time.time()) - start,
                "confidence_score": state.get("confidence_score", 0.0),
                "validation_attempts": state.get("validation_attempts", 0),
                "validation_mode": state.get("validation_mode"),
                "provider_used": state.get("provider_used"),
                "escalation": {"reason": reason, "flagged_for_review": True} if reason else None,
                "safety": state.get("safety"),
                "resumable": self._is_resumable(state) and self.checkpointer is not None,
                # Epic 4: read by Zoe's trace metadata and Cortex analytics. A run
                # that never reached finalize (hard timeout, graph error) still
                # reports the stages it completed.
                "latency_ms": state.get("latency_ms") or self._latency_breakdown(state),
                "actual_cost_usd": state.get("total_cost_usd", 0.0) or None,
            },
        }

    def _latency_breakdown(self, state: Dict[str, Any], end_time: Optional[float] = None) -> Dict[str, float]:
        durations = state.get("stage_durations") or {}
        start = state.get("start_time") or time.time()
        end = end_time or state.get("end_time") or time.time()
        return {
            "total": round((end - start) * 1000, 1),
            "retrieval": round(durations.get(STAGE_RETRIEVAL, 0.0) * 1000, 1),
            "llm_generation": round(durations.get(STAGE_LLM_GENERATION, 0.0) * 1000, 1),
            "validation": round(durations.get(STAGE_VALIDATION, 0.0) * 1000, 1),
        }

    def _summary(self, state: Dict[str, Any], resumable: bool = False) -> Dict[str, Any]:
        """Run summary without message content (no user data)."""
        return {
            "execution_id": state.get("execution_id"),
            "agent_type": state.get("agent_type"),
            "workflow_version": state.get("workflow_version"),
            "status": state.get("status"),
            "execution_steps": list(state.get("execution_steps", [])),
            "escalation_reason": state.get("escalation_reason"),
            "failures": [{"node": f.get("node"), "kind": f.get("kind")} for f in state.get("failures", [])],
            "confidence_score": state.get("confidence_score"),
            "provider_used": state.get("provider_used"),
            "duration_seconds": (state.get("end_time") or time.time()) - (state.get("start_time") or time.time()),
            "resumable": resumable,
        }

    async def _record_execution(self, execution_id: str, record: Dict[str, Any]) -> None:
        """Keep a run's record, dropping the oldest past _max_tracked_executions."""
        async with self._executions_lock:
            self.executions[execution_id] = record
            self.executions.move_to_end(execution_id)
            while len(self.executions) > self._max_tracked_executions:
                self.executions.popitem(last=False)

    def _tag_trace(self, execution_id: str, profile: WorkflowProfile):
        """Put the workflow version and profile on the Langfuse span (no-op when tracing is off)."""
        update_current_span(
            version=WORKFLOW_VERSION,
            metadata={"execution_id": execution_id, "workflow_profile": profile.to_dict()},
        )

    # ------------------------------------------------------------------ #
    # Nodes
    # ------------------------------------------------------------------ #

    @staticmethod
    def _context(state: Dict[str, Any], runtime: Optional[Any]) -> WorkflowContext:
        """
        The run's request, specs and profile. Inside the graph they come from
        LangGraph's runtime context; when a node is called directly
        (stream_execution, tests) they are read from the state dict.
        """
        ctx = getattr(runtime, "context", None) if runtime is not None else None
        if ctx is not None:
            return ctx
        specs = state.get("specs")
        return WorkflowContext(request=state.get("request"), specs=specs, profile=resolve_workflow_profile(specs))

    @observe(name="workflow_node_initialize")
    async def _initialize_node(self, state: WorkflowState) -> Dict[str, Any]:
        return {"execution_steps": [NODE_INITIALIZE]}

    @observe(name="workflow_node_query_data_sources", as_type="retriever", capture_input=False, capture_output=False)
    async def _query_data_sources_node(self, state: WorkflowState,
                                       runtime: Optional[Runtime[WorkflowContext]] = None) -> Dict[str, Any]:
        """
        Queries the enabled data sources concurrently, each through a vector
        source shared across requests, retrying transient errors with
        the same backoff as call_provider. A source that still fails is
        recorded and the run continues without its context.
        """
        ctx = self._context(state, runtime)
        request, specs, profile = ctx.request, ctx.specs, ctx.profile
        stage_t0 = time.perf_counter()
        results: List[Dict[str, Any]] = []
        errors: List[str] = []
        failures: List[Dict[str, Any]] = []
        query_texts: List[str] = []

        try:
            from ..data_sources import get_data_source_registry
            registry = get_data_source_registry()
        except Exception as e:
            logger.exception("Data source setup failed")
            return {
                "execution_steps": [NODE_QUERY_DATA_SOURCES],
                "errors": [f"DS Error: {e}"],
                "stage_durations": {STAGE_RETRIEVAL: time.perf_counter() - stage_t0},
            }

        async def query_source(ds_spec, source_name, query_text):
            ds_config = ds_spec.config or {}

            attempts = 0

            async def query_once():
                nonlocal attempts
                attempts += 1
                source = await self._get_vector_source(ds_config, retrying=attempts > 1)
                if source is None:
                    return {"source": source_name, "results": [], "count": 0}
                try:
                    query_res = await source.query(
                        query=query_text,
                        context={"filter": ds_config.get("filter")},
                        k=ds_spec.limit or 5,
                    )
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    # Cut off mid-query: the connection may be stuck. (A query
                    # that raised an error got an answer, so its source is kept.)
                    self._drop_vector_source(source)
                    raise
                return {"source": source_name, "results": query_res, "count": len(query_res)}

            return await self._retry_transient(query_once, attempts=profile.data_source_retry_attempts, profile=profile)

        pending = []
        for ds_spec in specs.data_sources:
            if not ds_spec.enabled:
                continue
            source_name = str(ds_spec.source_type.value if hasattr(ds_spec.source_type, "value") else ds_spec.source_type)
            if source_name != "vector_db":
                continue
            if not registry.check_data_source_available("vector_db"):
                results.append({"source": source_name, "error": "Not available"})
                continue
            query_text = ds_spec.query or request.message
            query_texts.append(query_text)
            pending.append((ds_spec, source_name, query_text))

        # Sources are independent of each other, so they are queried at the same time.
        outcomes = await asyncio.gather(*(query_source(*args) for args in pending), return_exceptions=True)
        for (ds_spec, source_name, _), outcome in zip(pending, outcomes):
            if isinstance(outcome, BaseException):
                if isinstance(outcome, asyncio.CancelledError):
                    raise outcome
                logger.warning("Data source query failed for %s: %s", ds_spec.source_type, outcome)
                errors.append(f"DS Error: {outcome}")
                failures.append({"node": NODE_QUERY_DATA_SOURCES, "kind": failure_kind(outcome), "detail": str(outcome)[:300]})
                results.append({"source": source_name, "error": str(outcome)})
            else:
                results.append(outcome)

        update_current_span(
            input=query_texts[0] if len(query_texts) == 1 else query_texts,
            output=results,
            metadata={"data_source_count": len(specs.data_sources)},
        )
        return {
            "execution_steps": [NODE_QUERY_DATA_SOURCES],
            "data_source_results": results,
            "errors": errors,
            "failures": failures,
            "stage_durations": {STAGE_RETRIEVAL: time.perf_counter() - stage_t0},
        }

    @observe(name="workflow_node_execute_tools")
    async def _execute_tools_node(self, state: WorkflowState,
                                  runtime: Optional[Runtime[WorkflowContext]] = None) -> Dict[str, Any]:
        """
        Runs the enabled tools concurrently (US 5.x), each through
        run_tool_with_retry with a timeout. A failing tool is recorded and
        the run continues with the others.
        """
        ctx = self._context(state, runtime)
        results: List[Dict[str, Any]] = []
        errors: List[str] = []
        try:
            enabled = [t for t in (getattr(ctx.specs, "tools", None) or []) if t.enabled]

            async def traced(tool_spec):
                with start_span(f"tool.{tool_spec.name}", as_type="tool", input={"tool": tool_spec.name}) as span:
                    outcome = await self._execute_one_tool(tool_spec, ctx.request)
                    if span is not None:
                        span.update(output=outcome)
                    return outcome

            outcomes = await asyncio.gather(*(traced(t) for t in enabled), return_exceptions=True)
            for tool_spec, outcome in zip(enabled, outcomes):
                if isinstance(outcome, BaseException):
                    if isinstance(outcome, asyncio.CancelledError):
                        raise outcome
                    logger.error("Tool '%s' execution failed: %s", tool_spec.name, outcome)
                    results.append({"tool": tool_spec.name, "error": str(outcome)})
                else:
                    results.append(outcome)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.exception("Tool execution node error")
            errors.append(str(e))
        return {"execution_steps": [NODE_EXECUTE_TOOLS], "tool_results": results, "errors": errors}

    async def _execute_one_tool(self, tool_spec: Any, request: Any) -> Dict[str, Any]:
        """Run one tool (unchanged from US 5.x): create it, fill `query`, retry transient failures."""
        from ..tools import create_tool, get_tool_registry

        if not get_tool_registry().check_tool_available(tool_spec.name):
            return {"tool": tool_spec.name, "error": "Not available"}
        try:
            tool_instance = create_tool(tool_spec.name, getattr(tool_spec, "config", None))
        except (ValueError, ImportError) as e:
            logger.warning("Tool '%s' available but not runnable: %s", tool_spec.name, e)
            return {"tool": tool_spec.name, "error": "Not available"}

        call_kwargs = dict(getattr(tool_spec, "required_params", None) or {})
        if "query" in tool_instance.get_parameters() and "query" not in call_kwargs:
            call_kwargs["query"] = getattr(request, "message", "")
        try:
            tool_result = await run_tool_with_retry(tool_instance, DEFAULT_TOOL_TIMEOUT_SECONDS, **call_kwargs)
        except asyncio.TimeoutError:
            logger.warning("Tool '%s' timed out", tool_spec.name)
            return {"tool": tool_spec.name, "error": "Tool execution timed out"}
        except Exception as e:
            logger.exception("Tool '%s' execution failed", tool_spec.name)
            return {"tool": tool_spec.name, "error": str(e)}
        if tool_result.success:
            return {"tool": tool_spec.name, "status": "executed", "result": tool_result.content}
        return {"tool": tool_spec.name, "error": tool_result.error or "Tool execution failed"}

    @observe(name="workflow_node_gather_context")
    async def _gather_context_node(self, state: WorkflowState) -> Dict[str, Any]:
        """Join point after the parallel branches; prepares retrieved text for the groundedness check."""
        context = dict(state.get("context") or {})
        retrieved = self._format_data_source_context(state)
        context["retrieved_context"] = retrieved or None
        context["data_sources_ok"] = sum(1 for r in state.get("data_source_results", []) if "error" not in r)
        context["tools_ok"] = sum(1 for r in state.get("tool_results", []) if "error" not in r)
        return {"execution_steps": [NODE_GATHER_CONTEXT], "context": context}

    @observe(name="workflow_node_build_messages")
    async def _build_messages_node(self, state: WorkflowState,
                                   runtime: Optional[Runtime[WorkflowContext]] = None) -> Dict[str, Any]:
        ctx = self._context(state, runtime)
        request, specs = ctx.request, ctx.specs
        messages: List[Dict[str, str]] = []
        errors: List[str] = []

        try:
            is_retry = state.get("validation_attempts", 0) > 0 and bool(state.get("validation_feedback"))
            retry_guidance = self._retry_guidance(state) if is_retry else None
            user_info = self._extract_user_info_for_llm(request.user_context)
            agent_meta = getattr(specs, "agent_metadata", {}) or {}
            msg_context = agent_meta.get("messages_context", {})

            if msg_context:
                # Agent-provided prompt (Zoe)
                sys_prompt = msg_context.get("system_prompt", "")
                if user_info and not self._has_user_context_in_prompt(sys_prompt):
                    sys_prompt = self._enhance_prompt_with_user_info(sys_prompt, user_info)
                if sys_prompt:
                    messages.append({"role": "system", "content": sys_prompt})
                for msg in msg_context.get("conversation_history", []):
                    messages.append({"role": msg.get("role", "user"), "content": msg.get("content", "")})
                self._inject_context_messages(messages, state)
                # Previously the agent path ignored validation feedback, so a retry
                # re-sent the identical prompt. Now it carries the feedback too.
                if retry_guidance:
                    messages.append({"role": "system", "content": retry_guidance})
                messages.append({"role": "user", "content": msg_context.get("current_message") or request.message})
            else:
                # Generic build
                sys_parts = []
                if user_info:
                    sys_parts.append(self._build_user_context_prompt(user_info))
                ds_ctx = self._format_data_source_context(state)
                if ds_ctx:
                    sys_parts.append(f"Context from data sources:\n{ds_ctx}")
                tool_ctx = self._format_tool_context(state)
                if tool_ctx:
                    sys_parts.append(f"Tool results:\n{tool_ctx}")
                if retry_guidance:
                    sys_parts.append(retry_guidance)
                if sys_parts:
                    messages.append({"role": "system", "content": "\n\n".join(sys_parts)})
                messages.append({"role": "user", "content": request.message})
        except Exception as e:
            logger.exception("Build messages node error")
            errors.append(str(e))
            if not messages:
                messages = [{"role": "user", "content": getattr(request, "message", None) or "Hello"}]

        return {"execution_steps": [NODE_BUILD_MESSAGES], "messages": messages, "errors": errors}

    # capture_input/capture_output are off on the two generation nodes: the
    # default would log the whole WorkflowState and runtime context, and would
    # overwrite the precise input/output that _record_generation sets.
    @observe(name="workflow_node_call_provider", as_type="generation", capture_input=False, capture_output=False)
    async def _call_provider_node(self, state: WorkflowState,
                                  runtime: Optional[Runtime[WorkflowContext]] = None) -> Dict[str, Any]:
        """
        One LLM answer. Transient errors (timeout, 429, 5xx, dropped connection,
        empty reply) are retried with exponential backoff, up to
        profile.provider_retry_attempts and never past the run's time budget.
        If it still fails, the route is set to a fallback model or escalation.
        """
        ctx = self._context(state, runtime)
        profile = ctx.profile
        stage_t0 = time.perf_counter()
        spec = self._active_provider_spec(state, ctx)
        if spec is None:
            return self._provider_failure(state, ProviderUnavailableError("No provider specified"), stage_t0)
        label = f"{spec.provider_type}:{spec.model or 'default'}"

        async def one_attempt():
            try:
                return await asyncio.wait_for(
                    self._invoke_provider(spec, state.get("messages") or []),
                    timeout=profile.provider_timeout_seconds,
                )
            except asyncio.TimeoutError:
                raise ProviderTimeoutError(
                    f"{label} timed out after {profile.provider_timeout_seconds:g}s",
                    provider=spec.provider_type, model=spec.model,
                )

        next_fallback = (state.get("active_fallback") if state.get("active_fallback") is not None else -1) + 1
        fallback_left = next_fallback < state.get("fallbacks_available", 0)
        try:
            response = await self._retry_transient(
                one_attempt, attempts=profile.provider_retry_attempts, profile=profile,
                deadline=_retry_deadline(state.get("deadline"), profile, fallback_left),
                retry_timeouts=not fallback_left,
            )
        except Exception as exc:  # retries spent, not retryable, or a bug in a provider
            return self._provider_failure(state, exc, stage_t0)

        cost = self._record_generation(spec, state.get("messages") or [], response, ctx)
        return {
            "execution_steps": [NODE_CALL_PROVIDER],
            "llm_response": response,
            "final_content": response.get("content", ""),
            "provider_used": label,
            "provider_route": PROVIDER_ANSWERED,
            "stage_durations": {STAGE_LLM_GENERATION: time.perf_counter() - stage_t0},
            "total_cost_usd": cost or 0.0,
        }

    def _provider_failure(self, state: WorkflowState, exc: BaseException, stage_t0: float) -> Dict[str, Any]:
        """call_provider failed for good: go to the next fallback model, or escalate."""
        kind = failure_kind(exc)
        logger.warning("call_provider failed (%s): %s", kind, exc)
        update: Dict[str, Any] = {
            "execution_steps": [f"{NODE_CALL_PROVIDER}_failed"],
            "failures": [{"node": NODE_CALL_PROVIDER, "kind": kind, "detail": str(exc)[:300]}],
            "errors": [f"Provider failure ({kind}): {exc}"],
            # Time spent on failed attempts and backoff still counts as generation time
            "stage_durations": {STAGE_LLM_GENERATION: time.perf_counter() - stage_t0},
        }
        next_fallback = (state.get("active_fallback") if state.get("active_fallback") is not None else -1) + 1
        if next_fallback < state.get("fallbacks_available", 0) and not _deadline_passed(state):
            update["provider_route"] = PROVIDER_FALLBACK
        else:
            update["provider_route"] = PROVIDER_ESCALATE
            update["escalation_reason"] = ESCALATION_TIMEOUT if _deadline_passed(state) else ESCALATION_PROVIDER_FAILURE
        return update

    @observe(name="workflow_node_fallback_provider", as_type="generation", capture_input=False, capture_output=False)
    async def _fallback_provider_node(self, state: WorkflowState,
                                      runtime: Optional[Runtime[WorkflowContext]] = None) -> Dict[str, Any]:
        """Try each remaining fallback provider once, in profile order."""
        ctx = self._context(state, runtime)
        profile = ctx.profile
        stage_t0 = time.perf_counter()
        start = (state.get("active_fallback") if state.get("active_fallback") is not None else -1) + 1
        failures: List[Dict[str, Any]] = []
        errors: List[str] = []

        for index in range(start, len(profile.fallback_providers)):
            spec = profile.fallback_providers[index]
            label = f"{spec.provider_type}:{spec.model or 'default'}"
            if _deadline_passed(state):
                break
            try:
                response = await asyncio.wait_for(
                    self._invoke_provider(spec, state.get("messages") or []),
                    timeout=profile.provider_timeout_seconds,
                )
            except Exception as e:
                kind = failure_kind(e)
                logger.warning("Fallback provider %s failed (%s): %s", label, kind, e)
                failures.append({"node": NODE_FALLBACK_PROVIDER, "kind": kind, "detail": f"{label}: {str(e)[:250]}"})
                errors.append(f"Fallback {label} failed: {e}")
                continue
            logger.info("Fallback provider %s answered", label)
            cost = self._record_generation(spec, state.get("messages") or [], response, ctx)
            return {
                "execution_steps": [NODE_FALLBACK_PROVIDER],
                "llm_response": response,
                "final_content": response.get("content", ""),
                "provider_used": label,
                "active_fallback": index,
                "failures": failures,
                "errors": errors,
                "stage_durations": {STAGE_LLM_GENERATION: time.perf_counter() - stage_t0},
                "total_cost_usd": cost or 0.0,
            }

        reason = ESCALATION_TIMEOUT if _deadline_passed(state) else ESCALATION_PROVIDER_FAILURE
        return {
            "execution_steps": [NODE_FALLBACK_PROVIDER],
            "failures": failures,
            "errors": errors,
            "active_fallback": len(profile.fallback_providers) - 1,
            "escalation_reason": reason,
            "stage_durations": {STAGE_LLM_GENERATION: time.perf_counter() - stage_t0},
        }

    @observe(name="workflow_node_check_safety")
    async def _check_safety_node(self, state: WorkflowState,
                                 runtime: Optional[Runtime[WorkflowContext]] = None) -> Dict[str, Any]:
        """
        Output policy checks (Bhargavi's PolicyValidator, US 2.1). A BLOCK
        replaces the answer with the policy's fallback message and escalates;
        WARN-level flags are only recorded.
        """
        profile = self._context(state, runtime).profile
        step = {"execution_steps": [NODE_CHECK_SAFETY]}
        if not profile.safety_checks:
            return {**step, "safety": {"checked": False, "reason": "disabled for this agent"}}

        validator = self._get_policy_validator()
        if validator is None:
            return {**step, "safety": {"checked": False, "reason": "policy validator unavailable"}}

        content = state.get("final_content") or ""
        try:
            report = validator.validate(content, context={"retrieved_context": (state.get("context") or {}).get("retrieved_context")})
        except Exception as e:
            logger.exception("Policy validation error")
            return {**step, "safety": {"checked": False, "reason": f"validator error: {e}"}, "errors": [f"Safety check error: {e}"]}

        failed = [r.policy_name for r in report.failed_policies()]
        safety = {"checked": True, "is_safe": report.is_safe, "failed_policies": failed, "fallback_used": report.fallback_used}
        if report.is_safe:
            return {**step, "safety": safety}

        blocked = PolicyBlockedError(f"Blocked by: {', '.join(failed)}")
        logger.warning("Output blocked by policy in %s: %s", state.get("execution_id"), failed)
        return {
            **step,
            "safety": safety,
            "final_content": report.final_output,  # the policy's own fallback message
            "escalation_reason": ESCALATION_POLICY_BLOCK,
            "failures": [{"node": NODE_CHECK_SAFETY, "kind": blocked.kind, "detail": str(blocked)}],
            "errors": [str(blocked)],
        }

    @observe(name="workflow_node_validate_response")
    async def _validate_response_node(self, state: WorkflowState,
                                      runtime: Optional[Runtime[WorkflowContext]] = None) -> Dict[str, Any]:
        """Score the answer; decide between accept, retry with feedback, or escalate."""
        ctx = self._context(state, runtime)
        profile = ctx.profile
        stage_t0 = time.perf_counter()
        attempts = state.get("validation_attempts", 0) + 1
        update: Dict[str, Any] = {"execution_steps": [NODE_VALIDATE_RESPONSE], "validation_attempts": attempts}

        response_content = state.get("final_content") or ""
        try:
            result = await self._validate_response_quality(response_content, ctx.request.message, state, ctx)
        except Exception as e:
            logger.exception("Validation node error")
            result = {"is_valid": True, "confidence": profile.confidence_threshold, "mode": "validator_error"}
            update["errors"] = [f"Validation error: {e}"]
        update["stage_durations"] = {STAGE_VALIDATION: time.perf_counter() - stage_t0}

        confidence = float(result.get("confidence", 0.0))
        update["confidence_score"] = confidence
        update["validation_mode"] = result.get("mode")

        if confidence >= profile.confidence_threshold:
            update["is_validated"] = True
            update["validation_feedback"] = None
            logger.info("Response validated (attempt %d, confidence %.2f)", attempts, confidence)
            return update

        update["is_validated"] = False
        update["validation_feedback"] = result.get("feedback", f"Confidence too low: {confidence:.2f}")
        if attempts >= state.get("max_validation_runs", profile.max_iterations):
            update["escalation_reason"] = ESCALATION_QUALITY_EXHAUSTED
            update["errors"] = update.get("errors", []) + [f"Response validation failed after {attempts} attempts"]
        elif _deadline_passed(state):
            update["escalation_reason"] = ESCALATION_TIMEOUT
            update["errors"] = update.get("errors", []) + ["Time budget spent before a valid answer"]
        logger.warning("Response validation failed (attempt %d, confidence %.2f)", attempts, confidence)
        return update

    @observe(name="workflow_validate_response_quality", as_type="evaluator", capture_input=False)
    async def _validate_response_quality(self, response: str, user_message: str, state: WorkflowState,
                                         ctx: WorkflowContext) -> Dict[str, Any]:
        """
        Rule checks first, then (if the profile allows) an LLM judge.
        Returns {"is_valid", "confidence" 0-1, "feedback"?, "mode"}.

        Traced as an "evaluator" span; the judge's own LLM call is a nested
        "generation" span (judge_call) so its token usage is recorded too.

        Change from before US 1.1: when the judge is off or fails, an answer
        that passes the rule checks is accepted at the threshold. Previously a
        failed judge call scored 0.5, which forced retries and then replaced
        every answer with the fallback message.
        """
        profile = ctx.profile
        update_current_span(input={"user_message": user_message, "response": response})
        if len(response.strip()) < 10:
            return {"is_valid": False, "feedback": "Response is too short", "confidence": 0.1, "mode": "rules"}
        if response.count(" ") < 3:
            return {"is_valid": False, "feedback": "Response lacks substance", "confidence": 0.2, "mode": "rules"}
        error_patterns = ["i cannot", "i can't", "i don't have", "i'm unable", "as an ai", "i apologize, but", "i'm sorry, but"]
        if any(p in response.lower() for p in error_patterns) and len(response) < 100:
            return {"is_valid": False, "feedback": "Response appears to be a refusal or error message", "confidence": 0.3, "mode": "rules"}

        rules_pass = {"is_valid": True, "confidence": profile.confidence_threshold}
        if not profile.llm_validation:
            return {**rules_pass, "mode": "rules"}

        spec = self._active_provider_spec(state, ctx)
        if spec is None:
            return {**rules_pass, "mode": "rules"}

        validation_prompt = f"""Evaluate this AI response and provide a confidence score.

User Message: {user_message}

AI Response: {response}

Evaluate:
1. Relevance to the user's question (0-25 points)
2. Helpfulness and informativeness (0-25 points)
3. Accuracy and correctness (0-25 points)
4. Completeness (not cut off, addresses the question) (0-25 points)

Respond in this EXACT format:
SCORE: <number 0-100>
REASONING: <brief explanation>

If score >= 75, the response is acceptable. Below 75, it needs improvement."""

        try:
            with start_span("judge_call", as_type="generation"):
                judge = await asyncio.wait_for(
                    self._invoke_provider(spec, [{"role": "user", "content": validation_prompt}],
                                          overrides={"max_tokens": 200, "temperature": 0.3}),
                    timeout=profile.provider_timeout_seconds,
                )
                judge_metadata = judge.get("metadata") or {}
                update_current_generation(
                    model=judge_metadata.get("model") or spec.model,
                    input=validation_prompt,
                    output=judge.get("content", ""),
                    usage_details=_extract_usage_details(judge_metadata),
                    metadata={"provider": judge_metadata.get("provider", spec.provider_type), "purpose": "response_validation"},
                )
        except Exception as e:
            logger.warning("LLM judge unavailable, using rule checks only: %s", e)
            return {**rules_pass, "mode": "judge_failed"}

        text = (judge.get("content") or "").strip()
        score_match = re.search(r"SCORE:\s*(\d+)", text)
        if not score_match:
            logger.warning("Could not parse judge score; using rule checks only")
            return {**rules_pass, "mode": "judge_unparsed"}

        llm_confidence = min(int(score_match.group(1)) / 100.0, 1.0)
        # Same weighting as before: 30% rule checks (0.5 base), 70% judge
        final_confidence = 0.5 * 0.3 + llm_confidence * 0.7
        reasoning_match = re.search(r"REASONING:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
        reasoning = reasoning_match.group(1).strip() if reasoning_match else "No reasoning provided"
        if final_confidence >= profile.confidence_threshold:
            return {"is_valid": True, "confidence": final_confidence, "reasoning": reasoning, "mode": "llm_judge"}
        return {"is_valid": False, "confidence": final_confidence,
                "feedback": f"Confidence too low ({final_confidence:.2f}): {reasoning}", "mode": "llm_judge"}

    @observe(name="workflow_node_escalate")
    async def _escalate_node(self, state: WorkflowState) -> Dict[str, Any]:
        """
        Terminal failure path: a safe message for the user, status
        "escalated", and a warning log line carrying the execution id so the
        run can be found and reviewed.
        """
        reason = state.get("escalation_reason") or ESCALATION_PROVIDER_FAILURE
        message = self._escalation_message(reason, state)
        logger.warning(
            "ESCALATED workflow execution_id=%s agent=%s reason=%s failures=%s",
            state.get("execution_id"), state.get("agent_type"), reason,
            [f.get("kind") for f in state.get("failures", [])],
        )
        return {"execution_steps": [NODE_ESCALATE], "final_content": message, "escalation_reason": reason}

    @observe(name="workflow_node_finalize")
    async def _finalize_node(self, state: WorkflowState) -> Dict[str, Any]:
        if state.get("escalation_reason"):
            status = WorkflowStatus.ESCALATED.value
        elif state.get("errors"):
            status = WorkflowStatus.COMPLETED_WITH_ERRORS.value
        else:
            status = WorkflowStatus.COMPLETED.value
        end_time = time.time()
        confidence = state.get("confidence_score", 0.0)
        # Quality signal for the monitoring dashboard (Epic 4): the validator's
        # confidence, stored per trace so it can be trended over time.
        score_current_trace(name="response_confidence", value=confidence, data_type="NUMERIC")
        logger.info(
            "Workflow %s finished: %s (confidence %.2f, attempts %d)",
            state.get("execution_id"), status, confidence, state.get("validation_attempts", 0),
        )
        return {
            "execution_steps": [NODE_FINALIZE],
            "status": status,
            "end_time": end_time,
            "latency_ms": self._latency_breakdown(state, end_time),
        }

    # ------------------------------------------------------------------ #
    # Routing
    # ------------------------------------------------------------------ #

    def _route_after_initialize(self, state: WorkflowState) -> List[str]:
        """Fan out to every enabled branch; both run in the same step."""
        branches = []
        if state.get("use_data_sources"):
            branches.append(NODE_QUERY_DATA_SOURCES)
        if state.get("use_tools"):
            branches.append(NODE_EXECUTE_TOOLS)
        return branches or [NODE_GATHER_CONTEXT]

    def _route_after_provider(self, state: WorkflowState) -> str:
        return state.get("provider_route") or PROVIDER_ESCALATE

    def _route_after_fallback(self, state: WorkflowState) -> str:
        return "escalate" if state.get("escalation_reason") else "recovered"

    def _route_after_safety(self, state: WorkflowState) -> str:
        return "blocked" if state.get("escalation_reason") == ESCALATION_POLICY_BLOCK else "passed"

    def _route_after_validation(self, state: WorkflowState) -> str:
        if state.get("is_validated"):
            return "finalize"
        if state.get("escalation_reason"):
            return "escalate"
        logger.info("Retrying response generation (attempt %d/%d)",
                    state.get("validation_attempts", 0) + 1, state.get("max_validation_runs", 0))
        return "retry"

    # ------------------------------------------------------------------ #
    # Provider helpers
    # ------------------------------------------------------------------ #

    def _active_provider_spec(self, state: WorkflowState, ctx: WorkflowContext):
        """The primary provider, or the fallback that took over earlier in this run."""
        index = state.get("active_fallback")
        if index is not None and 0 <= index < len(ctx.profile.fallback_providers):
            return ctx.profile.fallback_providers[index]
        return getattr(ctx.specs, "provider", None)

    @staticmethod
    def _provider_setup(spec: Any, overrides: Optional[Dict[str, Any]] = None):
        """(provider type, create config, call kwargs, label) for one provider spec."""
        config = spec.to_dict() if hasattr(spec, "to_dict") else {}
        p_type = config.pop("provider_type", None) or spec.provider_type
        # Retries are owned by the workflow (visible in traces, bounded by the
        # profile); stop the SDK from retrying underneath as well.
        config.setdefault("max_retries", 0)
        if not config.get("api_key"):
            key = workflow_settings.current().provider_api_key(p_type)
            if key:
                config["api_key"] = key

        kwargs: Dict[str, Any] = {}
        if getattr(spec, "model", None):
            kwargs["model"] = spec.model
        if getattr(spec, "temperature", None) is not None:
            kwargs["temperature"] = spec.temperature
        if getattr(spec, "max_tokens", None):
            kwargs["max_tokens"] = spec.max_tokens
        if getattr(spec, "custom_params", None):
            kwargs.update(spec.custom_params)
        if overrides:
            kwargs.update(overrides)
        return p_type, config, kwargs, f"{p_type}:{getattr(spec, 'model', None) or 'default'}"

    @staticmethod
    def _single_attempt(provider: Any) -> None:
        """
        One retry layer (Kavish's review of PR #89): create_provider wraps
        every provider in ResilientProvider, which retries on its own. The
        workflow already retries transient errors, so the wrapper's retries
        are turned off for workflow calls. Its circuit breaker stays on.
        """
        if isinstance(provider, ResilientProvider):
            provider.retry_policy = dataclasses.replace(provider.retry_policy, max_attempts=1)

    async def _invoke_provider(self, spec: Any, messages: List[Dict[str, str]],
                               overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        One provider call through the shared setup: the provider semaphore and
        managed_provider (always closed). Raises a workflow error instead of
        returning {"success": False}, so the graph can route the failure.
        """
        p_type, config, kwargs, label = self._provider_setup(spec, overrides)
        model = getattr(spec, "model", None)

        async with self.provider_semaphore:
            entered = False
            try:
                async with managed_provider(p_type, config) as provider:
                    entered = True
                    self._single_attempt(provider)
                    response = await provider.generate_response(messages=messages, **kwargs)
            except Exception as e:
                if entered:
                    raise
                # Unknown type, missing SDK, missing key: retrying cannot help
                raise ProviderUnavailableError(f"Cannot start provider {label}: {e}", provider=p_type, model=model) from e

        metadata = response.get("metadata") or {}
        if metadata.get("circuit_breaker") == "open":
            # Too many recent failures for this provider: go to the fallback model now.
            raise ProviderUnavailableError(f"{label} circuit is open: {metadata.get('error')}", provider=p_type, model=model)
        if not response.get("success"):
            raise classify_provider_error(metadata.get("error", "Unknown provider error"), provider=p_type, model=model)
        if not (response.get("content") or "").strip():
            # Free models occasionally return an empty completion; another try usually works.
            raise TransientProviderError(f"Empty response from {label}", provider=p_type, model=model)
        return response

    async def _buffer_reply(self, spec: Any, messages: List[Dict[str, str]]) -> List[str]:
        """
        One streamed reply, collected in full before anything is sent. Uses the
        provider's stream_response when it has one, else generate_response.
        An empty reply is returned as-is (the output policy turns it into the
        right message); provider errors are raised as workflow errors.
        """
        p_type, config, kwargs, label = self._provider_setup(spec)
        model = getattr(spec, "model", None)
        parts: List[str] = []

        async with self.provider_semaphore:
            entered = False
            try:
                async with managed_provider(p_type, config) as provider:
                    entered = True
                    self._single_attempt(provider)
                    # ResilientProvider always has stream_response, so check what it wraps.
                    if hasattr(getattr(provider, "_inner", provider), "stream_response"):
                        async for chunk in provider.stream_response(messages=messages, **kwargs):
                            if chunk:
                                parts.append(chunk)
                        return parts
                    response = await provider.generate_response(messages=messages, **kwargs)
            except Exception as e:
                if entered:
                    if type(e).__name__ == "CircuitOpenError":
                        raise ProviderUnavailableError(f"{label} circuit is open: {e}", provider=p_type, model=model) from e
                    raise
                raise ProviderUnavailableError(f"Cannot start provider {label}: {e}", provider=p_type, model=model) from e

        metadata = response.get("metadata") or {}
        if metadata.get("circuit_breaker") == "open":
            raise ProviderUnavailableError(f"{label} circuit is open: {metadata.get('error')}", provider=p_type, model=model)
        if not response.get("success"):
            raise classify_provider_error(metadata.get("error", "Unknown provider error"), provider=p_type, model=model)
        return [response.get("content") or ""]

    def _record_generation(self, spec: Any, messages: List[Dict[str, str]], response: Dict[str, Any],
                           ctx: WorkflowContext) -> Optional[float]:
        """
        Epic 4: put the model, real token usage, cost and prompt version on the
        current Langfuse generation span. Returns the cost in USD, or None when
        the model is not in the local price table (cost unknown, not $0).
        """
        resp_metadata = response.get("metadata") or {}
        model_name = resp_metadata.get("model") or getattr(spec, "model", None)
        usage_details = _extract_usage_details(resp_metadata)
        actual_cost_usd = CostEstimator.actual_cost(model_name, usage_details)
        agent_meta = getattr(ctx.specs, "agent_metadata", None) or {}
        update_current_generation(
            model=model_name,
            input=messages,
            output=response.get("content", ""),
            usage_details=usage_details,
            cost_details={"total": actual_cost_usd} if actual_cost_usd is not None else None,
            metadata={
                "provider": resp_metadata.get("provider", getattr(spec, "provider_type", None)),
                "finish_reason": resp_metadata.get("finish_reason"),
                "temperature": getattr(spec, "temperature", None),
                "max_tokens": getattr(spec, "max_tokens", None),
                "prompt": (agent_meta.get("messages_context") or {}).get("system_prompt_version"),
            },
        )
        return actual_cost_usd

    async def _retry_transient(self, fn, attempts: int, profile: WorkflowProfile,
                               deadline: Optional[float] = None, retry_timeouts: bool = True):
        """
        Call `fn` up to `attempts` times, retrying only transient errors, with
        exponential backoff (initial_interval, doubling, capped at
        max_interval, plus up to 25% jitter). No retry starts after `deadline`.
        With retry_timeouts=False a hung call is not retried: the caller has a
        fallback model, and a second hang would spend the time it needs.
        """
        delay = profile.retry_initial_interval
        for attempt in range(1, max(1, attempts) + 1):
            try:
                return await fn()
            except Exception as e:
                if attempt >= attempts or not is_retryable(e):
                    raise
                if not retry_timeouts and isinstance(e, ProviderTimeoutError):
                    raise
                wait = min(delay, profile.retry_max_interval)
                if profile.retry_jitter:
                    wait += random.uniform(0, wait * 0.25)
                if deadline and time.time() + wait >= deadline:
                    raise
                logger.info("Transient error (attempt %d/%d), retrying in %.2fs: %s", attempt, attempts, wait, e)
                await asyncio.sleep(wait)
                delay *= 2

    def _get_policy_validator(self):
        if self._policy_validator is None:
            try:
                from ..guardrails.policy_validator import PolicyValidator
                self._policy_validator = PolicyValidator()
            except Exception:
                logger.warning("PolicyValidator unavailable; safety checks skipped", exc_info=True)
                return None
        return self._policy_validator

    def _escalation_message(self, reason: str, state: Dict[str, Any]) -> str:
        if reason == ESCALATION_POLICY_BLOCK and state.get("final_content"):
            return state["final_content"]  # already the policy-specific message from check_safety
        if reason == ESCALATION_QUALITY_EXHAUSTED:
            return _LOW_CONFIDENCE_MESSAGE
        try:
            from ..guardrails.fallback_handler import DEFAULT_FALLBACK
            return DEFAULT_FALLBACK
        except Exception:
            return "I'm not able to provide a response to that right now. Please try again."

    # ------------------------------------------------------------------ #
    # Message helpers (unchanged behaviour)
    # ------------------------------------------------------------------ #

    def _retry_guidance(self, state: WorkflowState) -> str:
        prev_response = state.get("final_content") or ""
        feedback = state.get("validation_feedback") or ""
        return f"""IMPORTANT - Response Improvement Required:
Your previous response was not satisfactory.

Previous response: {prev_response[:500]}{'...' if len(prev_response) > 500 else ''}

Feedback: {feedback}

Please generate a better, more helpful, and complete response that addresses the user's question properly."""

    def _inject_context_messages(self, messages: List[Dict], state: WorkflowState):
        """Helper to inject DS/Tool results into messages"""
        ds_ctx = self._format_data_source_context(state)
        if ds_ctx:
            messages.append({"role": "system", "content": f"Context:\n{ds_ctx}"})
        tool_ctx = self._format_tool_context(state)
        if tool_ctx:
            messages.append({"role": "system", "content": f"Tool Results:\n{tool_ctx}"})

    def _format_data_source_context(self, state: WorkflowState) -> str:
        results = [r for r in state.get("data_source_results", []) if "error" not in r]
        if not results:
            return ""
        return "\n".join(f"Data from {r['source']}: {r.get('message', r.get('results', ''))}" for r in results)

    def _format_tool_context(self, state: WorkflowState) -> str:
        if not state.get("tool_results"):
            return ""
        return "\n".join(f"Tool {r['tool']}: {r.get('result', r.get('error', ''))}" for r in state["tool_results"])

    # User Context Utilities

    def _extract_user_info_for_llm(self, user_context) -> Optional[Dict[str, Any]]:
        if not user_context:
            return None

        from dataclasses import asdict
        ctx = asdict(user_context) if hasattr(user_context, "__dataclass_fields__") else dict(user_context or {})

        if not ctx.get("is_authenticated") and not ctx.get("authenticated"):
            return None

        info = {k: ctx.get(k) for k in ["user_id", "session_id", "name", "email", "roles"] if ctx.get(k)}

        profile = ctx.get("user_profile")
        if profile:
            ace = profile.get("ace_score") if isinstance(profile, dict) else getattr(profile, "ace_score", None)
            if ace is not None:
                info["ace_score"] = ace

        return info if len(info) > 1 else None  # >1 because user_id/session_id almost always exist

    def _has_user_context_in_prompt(self, prompt: str) -> bool:
        if not prompt:
            return False
        indicators = ["user_id", "session_id", "user context", "user information", "authenticated user"]
        prompt_lower = prompt.lower()
        return any(i in prompt_lower for i in indicators)

    def _enhance_prompt_with_user_info(self, prompt: str, user_info: Dict[str, Any]) -> str:
        ctx_str = self._build_user_context_prompt(user_info)
        return f"{ctx_str}\n\n{prompt}" if ctx_str else prompt

    def _build_user_context_prompt(self, info: Dict[str, Any]) -> str:
        if not info:
            return ""
        lines = []
        if info.get("name"):
            lines.append(f"User name: {info['name']}")
        if info.get("email"):
            lines.append(f"User email: {info['email']}")
        if info.get("roles"):
            lines.append(f"User roles: {', '.join(info['roles'])}")
        if info.get("ace_score") is not None:
            lines.append(f"User ACE score: {info['ace_score']}")

        return "User Context:\n" + "\n".join(f"- {l}" for l in lines) if lines else ""


def describe_graph_mermaid(engine: WorkflowEngine, profile: Optional[WorkflowProfile] = None) -> str:
    """
    Mermaid source for the workflow, generated from the graph definition
    itself (US 1.1 release traceability), so the diagram cannot drift from
    the code. Built from the StateGraph's own edges and branches; this
    output is the same on LangGraph 0.6 and 1.x, unlike LangGraph's renderer.

    Solid arrow = always; dotted arrow = conditional, labelled with the route.
    """
    builder = engine.get_graph(profile or WorkflowProfile()).builder

    def node_id(name: str) -> str:
        return {START: "wf_start", END: "wf_end"}.get(name, name)

    lines = [
        "flowchart TD",
        f"    %% ThinkLife Brain workflow v{WORKFLOW_VERSION} - generated by scripts/export_workflow_diagrams.py; do not edit",
        "    wf_start([start])",
        "    wf_end([end])",
    ]
    for name in builder.nodes:
        lines.append(f"    {name}[{name}]")

    edges = []
    for src, dst in sorted(builder.edges):
        edges.append(f"    {node_id(src)} --> {node_id(dst)}")
    for src in builder.branches:
        for branch in builder.branches[src].values():
            for label, dst in branch.ends.items():
                text = label
                if src == NODE_INITIALIZE:
                    text = "no data sources or tools" if dst == NODE_GATHER_CONTEXT else "in parallel"
                elif src == NODE_CALL_PROVIDER and label != PROVIDER_ANSWERED:
                    text = "still failing, " + ("try fallback model" if label == PROVIDER_FALLBACK else "none left")
                edges.append(f"    {node_id(src)} -. {text} .-> {node_id(dst)}")
    lines.extend(sorted(set(edges), key=edges.index))

    new_nodes = (NODE_GATHER_CONTEXT, NODE_FALLBACK_PROVIDER, NODE_CHECK_SAFETY, NODE_ESCALATE)
    lines.append("    classDef added stroke-dasharray: 5 4")
    lines.append(f"    class {','.join(new_nodes)} added")
    return "\n".join(lines) + "\n"


# Singleton
_workflow_engine_instance: Optional[WorkflowEngine] = None


def get_workflow_engine() -> WorkflowEngine:
    global _workflow_engine_instance
    if _workflow_engine_instance is None:
        _workflow_engine_instance = WorkflowEngine()
    return _workflow_engine_instance
