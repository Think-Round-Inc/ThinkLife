"""
Workflow Engine - LangGraph-based orchestrator
Executes agent requests using providers, tools, and data sources in a generalized state-based workflow
"""

import asyncio
import json
import logging
import time
import uuid
from typing import Dict, Any, AsyncGenerator, List, Optional, TypedDict
from functools import reduce

logger = logging.getLogger(__name__)

# Conditional Langfuse import for tracing
try:
    from langfuse import observe
except ImportError:
    def observe(name=None, **kwargs):
        def decorator(func):
            return func
        return decorator

from ..specs import WorkflowStatus
from ..lifecycle import managed_provider, DEFAULT_TOOL_TIMEOUT_SECONDS
from ..resilience import run_tool_with_retry
from config import settings
from ..guardrails.policy_validator import PolicyValidator
from ..guardrails.rbac import get_rbac_manager
from ..guardrails.security_manager import SecurityManager
from evaluation import start_span, update_current_span, update_current_generation, score_current_trace, CostEstimator
from brain.guardrails.trauma_context import trauma_guidance_required

def _extract_usage_details(metadata: Dict[str, Any]) -> Optional[Dict[str, int]]:
    usage = (metadata or {}).get("usage") or {}
    details = {
        k: usage[k]
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance(usage.get(k), int)
    }
    return details or None

class WorkflowState(TypedDict):
    """State for LangGraph workflow"""
    # Input
    execution_id: str
    request: Any  # BrainRequest
    specs: Any  # AgentExecutionSpec
    
    # Intermediate
    data_source_results: List[Dict[str, Any]]
    tool_results: List[Dict[str, Any]]
    messages: List[Dict[str, str]]
    context: Dict[str, Any]
    
    # Output
    llm_response: Optional[Dict[str, Any]]
    final_content: Optional[str]
    
    # Metadata
    errors: List[str]
    execution_steps: List[str]
    status: str
    start_time: float
    end_time: Optional[float]
    
    # Validation tracking
    validation_attempts: int
    max_validation_runs: int
    validation_feedback: Optional[str]
    is_validated: bool
    confidence_score: float

    # Per-stage timing: stage_durations accumulates seconds across retries as the
    # workflow runs; latency_ms is the final rounded-ms breakdown set in _finalize_node.
    stage_durations: Dict[str, float]
    latency_ms: Dict[str, float]

    # Real $ cost, summed across retries (see CostEstimator.actual_cost, evaluation/estimators/)
    total_cost_usd: float


class WorkflowEngine:
    """LangGraph-based workflow orchestrator"""
    
    def __init__(self, security_manager: Optional[SecurityManager] = None):
        self.executions: Dict[str, Dict[str, Any]] = {}
        self._initialized = False
        self.graph = None
        self.rbac_manager = get_rbac_manager()
        self.security_manager = security_manager

        self._executions_lock = asyncio.Lock()
        self._max_tracked_executions = 500
        self._vector_sources: Dict[str, Any] = {}
        self._vector_source_lock = asyncio.Lock()
        self._vector_failures: Dict[str, tuple] = {}
        self._vector_failure_cooldown = 30.0
        self._vector_sources_closing = False

        self.provider_semaphore = asyncio.Semaphore(settings.max_concurrent_provider_calls)
    
    async def initialize(self):
        self._vector_sources_closing = False
        self._initialized = True
        self._build_graph()
        logger.info("Workflow Engine initialized")

    async def _record_execution(self, execution_id: str, final_state: Dict[str, Any]) -> None:
        """
        Record a completed execution's final state, evicting the oldest
        entry once `_max_tracked_executions` is exceeded
        """
        async with self._executions_lock:
            self.executions[execution_id] = final_state
            while len(self.executions) > self._max_tracked_executions:
                oldest_key = next(iter(self.executions))
                del self.executions[oldest_key]
    
    def _build_graph(self):
        try:
            from langgraph.graph import StateGraph, END
            
            workflow = StateGraph(WorkflowState)
            
            # Add nodes (processing steps)
            workflow.add_node("initialize", self._initialize_node)
            workflow.add_node("query_data_sources", self._query_data_sources_node)
            workflow.add_node("execute_tools", self._execute_tools_node)
            workflow.add_node("build_messages", self._build_messages_node)
            workflow.add_node("call_provider", self._call_provider_node)
            workflow.add_node("validate_response", self._validate_response_node)
            workflow.add_node("finalize", self._finalize_node)
            
            # Set entry point
            workflow.set_entry_point("initialize")
            
            # Add conditional edges (routing logic)
            workflow.add_conditional_edges(
                "initialize",
                self._route_after_initialize,
                {
                    "data_sources": "query_data_sources",
                    "tools": "execute_tools",
                    "messages": "build_messages"
                }
            )
            
            workflow.add_conditional_edges(
                "query_data_sources",
                self._route_after_data_sources,
                {
                    "tools": "execute_tools",
                    "messages": "build_messages"
                }
            )
            
            workflow.add_edge("execute_tools", "build_messages")
            workflow.add_edge("build_messages", "call_provider")
            workflow.add_edge("call_provider", "validate_response")
            
            # Validation loop: retry if validation fails, else finalize
            workflow.add_conditional_edges(
                "validate_response",
                self._route_after_validation,
                {
                    "retry": "build_messages",  # Loop back to rebuild messages with feedback
                    "finalize": "finalize"
                }
            )
            
            workflow.add_edge("finalize", END)
            
            self.graph = workflow.compile()
            
        except ImportError:
            logger.warning("LangGraph not available, using fallback execution")
            self.graph = None
    
    def _get_security_manager(self) -> SecurityManager:
        """Reuse configured guardrails or initialize them on demand."""
        if self.security_manager is None:
            self.security_manager = SecurityManager()
        return self.security_manager

    async def _redact_output_content(self, content: str) -> str:
        """Redact private PII while preserving approved public resources."""
        if not isinstance(content, str):
            raise ValueError("Invalid output content")

        try:
            redaction = await asyncio.to_thread(
                self._get_security_manager().redact_sensitive_data,
                content,
                is_output=True,
            )
            safe_content = redaction["content"]

            if not isinstance(safe_content, str):
                raise ValueError("Invalid output redaction result")

            if content.strip() and not safe_content.strip():
                raise ValueError("Empty output redaction result")

            return safe_content

        except Exception:
            self._log_safe_exception("Output PII protection failed")
            raise RuntimeError("Output PII protection failed") from None

    def _authorize_tool(self, tool_name, request):
        """Enforce RBAC before a tool can be instantiated or executed."""
        try:
            user_context = request.user_context
            user_id = getattr(user_context, "user_id", "unknown")
            authenticated = getattr(
                user_context, "is_authenticated", False
            ) is True

            roles = getattr(user_context, "roles", [])

            if (
                not authenticated
                or not isinstance(roles, (list, tuple))
                or not all(
                    isinstance(role, str) and role.strip()
                    for role in roles
                )
            ):
                roles = []
            else:
                roles = list(roles)

            authorization = self.rbac_manager.is_tool_allowed(
                roles, tool_name
            )

            allowed = (
                authenticated
                and authorization.get("allowed") is True
            )

            reason = authorization.get(
                "reason", "Authorization denied"
            )

            if not authenticated:
                reason = "Authentication required"

            self.rbac_manager.log_authorization_event(
                user_id=user_id,
                roles=roles,
                tool_name=tool_name,
                allowed=allowed,
                reason=reason,
            )

            return allowed

        except Exception:
            self._log_safe_exception("Tool authorization failed; access denied")
            return False

    @observe(name="workflow_execute_plan")
    async def execute_plan(
        self,
        plan: Any,
        request: Any
    ) -> Dict[str, Any]:
        execution_id = str(uuid.uuid4())
        start_time = time.time()

        try:
            specs = plan.optimized_specs
            initial_state: WorkflowState = {
                "execution_id": execution_id,
                "request": request,
                "specs": specs,
                "data_source_results": [],
                "tool_results": [],
                "messages": [],
                "context": {
                    "plan_metadata": plan.to_dict() if hasattr(plan, 'to_dict') else {},
                    "session_id": getattr(request.user_context, 'session_id', None)
                },
                "llm_response": None,
                "final_content": None,
                "errors": [],
                "execution_steps": [],
                "status": "running",
                "start_time": start_time,
                "end_time": None,
                "validation_attempts": 0,
                "max_validation_runs": settings.max_validation_attempts,
                "validation_feedback": None,
                "is_validated": False,
                "confidence_score": 0.0,
                "stage_durations": {},
                "latency_ms": {},
                "total_cost_usd": 0.0
            }
            
            if self.graph:
                final_state = await self._execute_graph(initial_state)
            else:
                final_state = await self._execute_sequential(initial_state)
            

            
            # Determine outcome
            final_content = final_state.get("final_content")
            if final_content is None:
                llm_response = final_state.get("llm_response")
                if llm_response and isinstance(llm_response, dict):
                    final_content = llm_response.get("content", "")
                else:
                    final_content = "No response generated"
                    logger.warning(f"[{execution_id}] No final content produced")
            
            # Prevent internal failure details from becoming public content.
            if (
                final_state["status"] == "failed"
                or (
                    isinstance(final_content, str)
                    and final_content.startswith(("Error:", "Error calling provider:"))
                )
            ):
                final_content = "No response generated"

            # Success check logic
            llm_success = False
            if final_state.get("llm_response") and isinstance(final_state["llm_response"], dict):
                llm_success = final_state["llm_response"].get("success", False)
            
            has_valid_content = final_content and final_content != "No response generated" and not final_content.startswith("Error:")
            is_successful = (llm_success and has_valid_content) or (has_valid_content and final_state["status"] in ["completed", "completed_with_errors"])
            
            result = {
                "success": bool(is_successful),  # schema check needs a real bool
                "content": final_content or "",
                "execution_id": execution_id,
                "status": final_state["status"],
                "confidence": final_state.get("confidence_score", 0.0),
                "metadata": {
                    "execution_steps": final_state["execution_steps"],
                    "errors": [
                        "Workflow processing issue"
                        for _ in final_state["errors"]
                    ],
                    "duration_seconds": (final_state["end_time"] or time.time()) - final_state["start_time"],
                    "confidence_score": final_state.get("confidence_score", 0.0),
                    "validation_attempts": final_state.get("validation_attempts", 0),
                    "latency_ms": final_state.get("latency_ms", {}),
                    "actual_cost_usd": final_state.get("total_cost_usd", 0.0) or None
                }
            }

            # Output guardrails (US 2.2): schema + policy checks before anything leaves the engine.
            result.update(PolicyValidator().validate_result(
                result, {"retrieved_context": self._format_data_source_context(final_state)}
            ))
            result.pop("_guardrails_report", None)  # dataclass, not JSON serializable

            # Apply output PII protection after existing policy validation.
            validated_content = result["content"]
            safe_content = await self._redact_output_content(validated_content)

            if safe_content != validated_content:
                final_report = PolicyValidator().validate(
                    safe_content,
                    {"retrieved_context": self._format_data_source_context(final_state)},
                )

                if not final_report.is_safe:
                    raise RuntimeError("Redacted output failed final policy validation")

            result["content"] = safe_content

            # Record the protected response rather than the raw final content.
            final_state["final_content"] = safe_content
            await self._record_execution(execution_id, final_state)
            return result
            
        except Exception:
            self._log_safe_exception("Workflow execution failed for %s", execution_id)
            safe_content = self._validated_exception_fallback()

            failed_state: WorkflowState = {
                "execution_id": execution_id,
                "request": None,
                "specs": None,
                "data_source_results": [],
                "tool_results": [],
                "messages": [],
                "context": {},
                "llm_response": None,
                "final_content": safe_content,
                "errors": ["Workflow execution failed"],
                "execution_steps": [],
                "status": "failed",
                "start_time": start_time,
                "end_time": time.time(),
                "validation_attempts": 0,
                "max_validation_runs": settings.max_validation_attempts,
                "validation_feedback": None,
                "is_validated": False,
                "confidence_score": 0.0,
                "stage_durations": {},
                "latency_ms": {},
                "total_cost_usd": 0.0,
            }

            try:
                await self._record_execution(execution_id, failed_state)
            except Exception:
                self._log_safe_exception(
                    "Failed to record workflow execution %s",
                    execution_id,
                )

            return {
                "success": False,
                "content": safe_content,
                "execution_id": execution_id,
                "status": "failed",
                "metadata": {"error": "Workflow execution failed"}
            }

    @staticmethod
    def _log_safe_exception(message: str, *args: Any) -> None:
        """Log traceback frames without the original exception message."""
        import sys

        exc_type, _, traceback_obj = sys.exc_info()

        if exc_type is None:
            logger.error(message, *args)
            return

        safe_exception = RuntimeError(exc_type.__name__)
        logger.error(
            message,
            *args,
            exc_info=(RuntimeError, safe_exception, traceback_obj),
        )

    def _validated_exception_fallback(self) -> str:
        """Validate the fixed workflow exception response."""
        message = "I am unable to provide a response right now. Please try again."

        try:
            report = PolicyValidator().validate(message)
            safe_message = report.final_output

            if (
                report.is_safe is not True
                or not isinstance(safe_message, str)
                or safe_message != message
            ):
                raise ValueError("Invalid exception fallback content")

            return safe_message

        except Exception:
            logger.warning("Workflow exception fallback validation failed")
            return "I'm unable to respond safely right now. Please try again later."

    async def stream_execution(
        self, specs: Any, request: Any, *, trauma_detected: bool = False
    ) -> AsyncGenerator[str, None]:
        """
        Streaming counterpart to `execute_plan`.

        The provider reply is buffered and policy-checked before the first chunk
        is yielded, so blocked content never reaches the client.
        """
        execution_id = str(uuid.uuid4())
        start_time = time.time()
        state: WorkflowState = {
            "execution_id": execution_id,
            "request": request,
            "specs": specs,
            "data_source_results": [],
            "tool_results": [],
            "messages": [],
            "context": {"session_id": getattr(request.user_context, "session_id", None)},
            "llm_response": None,
            "final_content": None,
            "errors": [],
            "execution_steps": [],
            "status": "running",
            "start_time": start_time,
            "end_time": None,
            "validation_attempts": 0,
            "max_validation_runs": settings.max_validation_attempts,
            "validation_feedback": None,
            "is_validated": False,
            "confidence_score": 0.0,
        }

        full_content_parts: List[str] = []
        delivered: List[str] = []
        try:
            state = await self._initialize_node(state)
            state = await self._query_data_sources_node(state)
            state = await self._execute_tools_node(state)
            trauma_scope = trauma_guidance_required.set(trauma_detected)
            try:
                state = await self._build_messages_node(state)
            finally:
                trauma_guidance_required.reset(trauma_scope)

            if not specs.provider:
                raise ValueError("No provider specified")

            config = specs.provider.to_dict() if hasattr(specs.provider, "to_dict") else {}
            p_type = specs.provider.provider_type
            config.pop("provider_type", None)
            if "api_key" not in config:
                provider_key = settings.provider_api_key(p_type)
                if provider_key:
                    config["api_key"] = provider_key

            kwargs: Dict[str, Any] = {}
            if specs.provider.model: kwargs["model"] = specs.provider.model
            if specs.provider.temperature is not None: kwargs["temperature"] = specs.provider.temperature
            if specs.provider.max_tokens: kwargs["max_tokens"] = specs.provider.max_tokens

            async with self.provider_semaphore, managed_provider(p_type, config) as provider:
                # ResilientProvider always has stream_response, so check what it wraps.
                if hasattr(getattr(provider, "_inner", provider), "stream_response"):
                    async for chunk in provider.stream_response(messages=state["messages"], **kwargs):
                        if chunk:
                            full_content_parts.append(chunk)
                else:
                    # Graceful degradation for providers without a streaming
                    # implementation
                    response = await provider.generate_response(messages=state["messages"], **kwargs)
                    if response.get("success"):
                        full_content_parts.append(response.get("content") or "")
                    else:
                        raise RuntimeError(response.get("metadata", {}).get("error", "Provider call failed"))

            # Outside the provider context: a slow client must not hold a semaphore slot.
            # shortcut: buffered, so no time-to-first-token benefit and no LLM-judge retry here;
            # switch to windowed validation if streaming latency matters.
            report = PolicyValidator().validate(
                "".join(full_content_parts),
                {"retrieved_context": self._format_data_source_context(state)},
            )
            chunks = full_content_parts if report.is_safe else [report.final_output]

            # Protect the complete response before yielding any content.
            validated_content = "".join(chunks)
            safe_content = await self._redact_output_content(validated_content)

            if safe_content != validated_content:
                final_report = PolicyValidator().validate(
                    safe_content,
                    {"retrieved_context": self._format_data_source_context(state)},
                )

                if not final_report.is_safe:
                    raise RuntimeError("Redacted output failed final policy validation")

                chunks = [safe_content]

            for chunk in chunks:
                if chunk:
                    delivered.append(chunk)
                    yield chunk

            state["status"] = "completed"

        except Exception:
            self._log_safe_exception("Streaming execution failed for %s", execution_id)
            state["status"] = "failed"
            state["errors"].append("Streaming execution failed")
            raise RuntimeError("Streaming execution failed") from None

        finally:
            state["final_content"] = "".join(delivered)
            state["end_time"] = time.time()
            if state["status"] == "running":
                state["status"] = "failed"
            await self._record_execution(execution_id, state)

    
    @observe(name="workflow_execute_graph")
    async def _execute_graph(self, initial_state: WorkflowState) -> WorkflowState:
        try:
            return await self.graph.ainvoke(initial_state)
        except Exception:
            self._log_safe_exception("Graph execution failed")
            initial_state["status"] = "failed"
            initial_state["errors"].append("Graph execution failed")
            initial_state["messages"] = []
            initial_state["llm_response"] = None
            initial_state["final_content"] = None
            initial_state["end_time"] = time.time()
            return initial_state
    
    @observe(name="workflow_execute_sequential")
    async def _execute_sequential(self, state: WorkflowState) -> WorkflowState:
        """Fallback sequential execution with validation loop"""
        try:
            state = await self._initialize_node(state)
            
            if state["specs"].data_sources:
                state = await self._query_data_sources_node(state)
            
            if state["specs"].tools:
                state = await self._execute_tools_node(state)
            
            # Agentic loop: retry until validated or max attempts reached
            while True:
                state = await self._build_messages_node(state)
                state = await self._call_provider_node(state)
                state = await self._validate_response_node(state)
                
                # Check if we should continue or break
                route = self._route_after_validation(state)
                if route == "finalize":
                    break
                # else route == "retry", continue loop
            
            state = await self._finalize_node(state)
            
        except Exception:
            self._log_safe_exception("Sequential execution failed")
            state["status"] = "failed"
            state["errors"].append("Sequential execution failed")
            state["messages"] = []
            state["llm_response"] = None
            state["final_content"] = None
            state["end_time"] = time.time()
        
        return state

    # Nodes
    
    @observe(name="workflow_node_initialize")
    async def _initialize_node(self, state: WorkflowState) -> WorkflowState:
        state["execution_steps"].append("initialize")
        return state
    
    async def _get_vector_source(self, source_config: Dict[str, Any]):
        """Initialize once per retrieval configuration and reuse across requests."""
        from ..data_sources import create_vector_data_source, DataSourceConfig
        from ..specs import DataSourceType

        config = dict(source_config)
        config.pop("filter", None)
        key = json.dumps(config, sort_keys=True)
        async with self._vector_source_lock:
            if self._vector_sources_closing:
                raise RuntimeError("Workflow vector sources are shutting down")
            failure = self._vector_failures.get(key)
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

    async def _query_one_data_source(self, ds_spec, state: WorkflowState) -> Dict[str, Any]:
        """
        Query a single data source and return its result dict.
        """
        from ..data_sources import get_data_source_registry

        registry = get_data_source_registry()
        request = state["request"]

        try:
            source_name = str(ds_spec.source_type.value if hasattr(ds_spec.source_type, 'value') else ds_spec.source_type)

            if source_name == "vector_db":
                if not registry.check_data_source_available("vector_db"):
                    return {"source": source_name, "error": "Not available", "_soft_unavailable": True}

                config = ds_spec.config or {}
                source = await self._get_vector_source(config)
                if source is None:
                    return {"source": source_name, "results": [], "count": 0}
                query_res = await source.query(
                    query=ds_spec.query or request.message,
                    context={"filter": config.get("filter")},
                    k=ds_spec.limit or 5
                )
                return {"source": source_name, "results": query_res, "count": len(query_res)}

            return {"source": source_name, "error": "Unsupported data source type", "_soft_unavailable": True}

        except Exception as e:
            logger.warning(f"Data source query failed for {ds_spec.source_type}: {e}")
            return {"source": str(ds_spec.source_type), "error": str(e), "_soft_unavailable": False}

    @observe(name="workflow_node_query_data_sources", as_type="retriever", capture_input=False, capture_output=False)
    async def _query_data_sources_node(self, state: WorkflowState) -> WorkflowState:
        state["execution_steps"].append("query_data_sources")
        stage_t0 = time.perf_counter()

        try:
            specs = state["specs"]
            enabled_specs = [ds for ds in specs.data_sources if ds.enabled]

            # Data sources are independent of one another, so query them
            # concurrently rather than one at a time.
            gathered = await asyncio.gather(
                *(self._query_one_data_source(ds_spec, state) for ds_spec in enabled_specs),
                return_exceptions=True,
            )

            results = []
            errors = []
            for ds_spec, outcome in zip(enabled_specs, gathered):
                if isinstance(outcome, BaseException):
                    logger.exception(f"Data source query failed for {ds_spec.source_type}", exc_info=outcome)
                    errors.append(f"DS Error: {str(outcome)}")
                    continue

                if "error" in outcome and not outcome.pop("_soft_unavailable", False):
                    # A genuine query/initialize failure
                    errors.append(f"DS Error: {outcome['error']}")
                else:
                    outcome.pop("_soft_unavailable", None)
                    results.append(outcome)

            state["data_source_results"] = results
            state["errors"].extend(errors)

            query_texts = [ds.query or state["request"].message for ds in enabled_specs]
            update_current_span(
                input=query_texts[0] if len(query_texts) == 1 else query_texts,
                output=results,
                metadata={"data_source_count": len(specs.data_sources)},
            )
            
        except Exception as e:
            logger.exception("Data source node error")
            state["errors"].append(str(e))
        finally:
            durations = state.setdefault("stage_durations", {})
            durations["retrieval"] = durations.get("retrieval", 0.0) + (time.perf_counter() - stage_t0)

        return state
    
    async def _execute_one_tool(self, tool_spec, state: WorkflowState) -> Dict[str, Any]:
        """
        Run a single tool and return its result dict.
        """
        if not self._authorize_tool(
            tool_spec.name, state.get("request")
        ):
            return {
                "tool": tool_spec.name,
                "status": "denied",
                "error": "Access denied by RBAC",
            }

        from ..tools import get_tool_registry, create_tool
        registry = get_tool_registry()

        if not registry.check_tool_available(tool_spec.name):
            return {"tool": tool_spec.name, "error": "Not available"}

        try:
            tool_instance = create_tool(tool_spec.name, tool_spec.config)
        except (ValueError, ImportError) as e:
            logger.warning(f"Tool '{tool_spec.name}' available but not runnable: {e}")
            return {"tool": tool_spec.name, "error": "Not available"}

        call_kwargs = dict(tool_spec.required_params or {})
        schema = tool_instance.get_parameters()
        if "query" in schema and "query" not in call_kwargs:
            call_kwargs["query"] = state["request"].message

        try:
            # run_tool_with_retry
            tool_result = await run_tool_with_retry(tool_instance, DEFAULT_TOOL_TIMEOUT_SECONDS, **call_kwargs)
            if tool_result.success:
                return {"tool": tool_spec.name, "status": "executed", "result": tool_result.content}
            return {"tool": tool_spec.name, "error": tool_result.error or "Tool execution failed"}
        except asyncio.TimeoutError:
            logger.warning(f"Tool '{tool_spec.name}' timed out")
            return {"tool": tool_spec.name, "error": "Tool execution timed out"}
        except Exception as e:
            logger.exception(f"Tool '{tool_spec.name}' execution failed")
            return {"tool": tool_spec.name, "error": str(e)}

    @observe(name="workflow_node_execute_tools")
    async def _execute_tools_node(self, state: WorkflowState) -> WorkflowState:
        state["execution_steps"].append("execute_tools")
        
        try:
            enabled_specs = [t for t in state["specs"].tools if t.enabled]

            # Tools are independent of one another, so run them concurrently
            # rather than one at a time. return_exceptions=True
            # means one tool's unexpected failure can't prevent the others'
            # results from coming back (each tool already has its own
            # try/except in _execute_one_tool, so this is a second line of
            # defense, not the primary error handling).
            async def traced(tool_spec):
                with start_span(f"tool.{tool_spec.name}", as_type="tool", input={"tool": tool_spec.name}) as span:
                    result = await self._execute_one_tool(tool_spec, state)
                    if span is not None:
                        span.update(output=result)
                    return result

            gathered = await asyncio.gather(
                *(traced(tool_spec) for tool_spec in enabled_specs),
                return_exceptions=True,
            )

            results = []
            for tool_spec, outcome in zip(enabled_specs, gathered):
                if isinstance(outcome, BaseException):
                    logger.exception(f"Tool '{tool_spec.name}' execution failed", exc_info=outcome)
                    results.append({"tool": tool_spec.name, "error": str(outcome)})
                else:
                    results.append(outcome)

            state["tool_results"] = results
            
        except Exception as e:
            logger.exception("Tool execution node error")
            state["errors"].append(str(e))
        
        return state
    
    @observe(name="workflow_node_build_messages")
    async def _build_messages_node(self, state: WorkflowState) -> WorkflowState:
        state["execution_steps"].append("build_messages")
        
        try:
            request = state["request"]
            specs = state["specs"]
            messages = []
            
            # Check if this is a retry with validation feedback
            is_retry = state.get("validation_attempts", 0) > 0 and state.get("validation_feedback")
            
            # User Context
            user_info = self._extract_user_info_for_llm(request.user_context)
            
            # Agent Metadata
            agent_meta = getattr(specs, 'agent_metadata', {})
            msg_context = agent_meta.get("messages_context", {})
            
            if msg_context:
                # Use agent provided context
                sys_prompt = msg_context.get("system_prompt", "")
                if user_info and not self._has_user_context_in_prompt(sys_prompt):
                    sys_prompt = self._enhance_prompt_with_user_info(sys_prompt, user_info)
                
                if (
                    agent_meta.get("agent_type") == "zoe"
                    and trauma_guidance_required.get()
                ):
                    sys_prompt += (
                        "\n\nRespond to the user's actual context with care. "
                        "Do not assume a personal trauma history, diagnosis, "
                        "or immediate crisis from a mention alone. "
                        "Distinguish past, third-party, educational, "
                        "and current experiences. If the user describes "
                        "immediate danger, prioritize safety and appropriate support."
                    )

                if sys_prompt:
                    messages.append({"role": "system", "content": sys_prompt})
                
                # History - redact sensitive data before provider use
                for msg in msg_context.get("conversation_history", []):
                    history_content = msg.get("content", "")
                    if not isinstance(history_content, str):
                        raise ValueError("Invalid conversation history content")

                    redaction = await asyncio.to_thread(
                        self._get_security_manager().redact_sensitive_data,
                        history_content,
                    )
                    safe_content = redaction["content"]
                    if not isinstance(safe_content, str):
                        raise ValueError("Invalid history redaction result")

                    messages.append({
                        "role": msg.get("role", "user"),
                        "content": safe_content,
                    })
                
                # Context injection
                self._inject_context_messages(messages, state)
                
                # Current message
                messages.append({
                    "role": "user", 
                    "content": request.message
                })
            else:
                # Generic build
                sys_parts = []
                if user_info:
                    sys_parts.append(self._build_user_context_prompt(user_info))
                
                # Context injection into system prompt
                ds_ctx = self._format_data_source_context(state)
                if ds_ctx: sys_parts.append(f"Context from data sources:\n{ds_ctx}")
                
                tool_ctx = self._format_tool_context(state)
                if tool_ctx: sys_parts.append(f"Tool results:\n{tool_ctx}")
                
                # Add validation feedback for retry attempts
                if is_retry:
                    prev_response = state.get("final_content", "")
                    feedback = state.get("validation_feedback", "")
                    retry_guidance = f"""IMPORTANT - Response Improvement Required:
Your previous response was not satisfactory. 

Previous response: {prev_response[:500]}{'...' if len(prev_response) > 500 else ''}

Feedback: {feedback}

Please generate a better, more helpful, and complete response that addresses the user's question properly."""
                    sys_parts.append(retry_guidance)
                
                if sys_parts:
                    messages.append({"role": "system", "content": "\n\n".join(sys_parts)})
                
                messages.append({"role": "user", "content": request.message})
            
            state["messages"] = messages
            
        except Exception:
            self._log_safe_exception("Secure message building failed")
            state["errors"].append("Secure message building failed")
            state["messages"] = []
            raise RuntimeError("Secure message building failed") from None
        
        return state
    
    def _inject_context_messages(self, messages: List[Dict], state: WorkflowState):
        """Helper to inject DS/Tool results into messages"""
        ds_ctx = self._format_data_source_context(state)
        if ds_ctx:
            messages.append({"role": "system", "content": f"Context:\n{ds_ctx}"})
            
        tool_ctx = self._format_tool_context(state)
        if tool_ctx:
            messages.append({"role": "system", "content": f"Tool Results:\n{tool_ctx}"})

    def _format_data_source_context(self, state: WorkflowState) -> str:
        if not state["data_source_results"]: return ""
        return "\n".join([
            f"Data from {r['source']}: {r.get('message', r.get('results', ''))}"
            for r in state["data_source_results"]
        ])

    def _format_tool_context(self, state: WorkflowState) -> str:
        if not state["tool_results"]: return ""
        return "\n".join([
            f"Tool {r['tool']}: {r.get('result', r.get('error', ''))}"
            for r in state["tool_results"]
        ])

    @observe(name="workflow_node_call_provider", as_type="generation", capture_input=False, capture_output=False)
    async def _call_provider_node(self, state: WorkflowState) -> WorkflowState:
        # capture_input/capture_output are disabled above because @observe's default
        # auto-capture would use this function's raw args/return value -- the full
        # WorkflowState dict (messages, request, specs, ...) -- which is noisy and
        # would clobber the more precise input/output set via update_current_generation
        # below (auto-capture of the return value happens *after* this function body
        # runs, so it would silently overwrite anything set mid-function).
        state["execution_steps"].append("call_provider")
        stage_t0 = time.perf_counter()

        try:
            specs = state["specs"]
            if not specs.provider:
                raise ValueError("No provider specified")
                
            config = specs.provider.to_dict() if hasattr(specs.provider, 'to_dict') else {}
            p_type = specs.provider.provider_type
            config.pop("provider_type", None)
            
            # Auto-inject API keys from centralized settings (config/settings.py)
            if "api_key" not in config:
                provider_key = settings.provider_api_key(p_type)
                if provider_key:
                    config["api_key"] = provider_key
            
            async with self.provider_semaphore, managed_provider(p_type, config) as provider:
                # Prepare params
                kwargs = {}
                if specs.provider.model: kwargs["model"] = specs.provider.model
                if specs.provider.temperature is not None: kwargs["temperature"] = specs.provider.temperature
                if specs.provider.max_tokens: kwargs["max_tokens"] = specs.provider.max_tokens
                if specs.provider.custom_params: kwargs.update(specs.provider.custom_params)
                
                response = await provider.generate_response(messages=state["messages"], **kwargs)
                state["llm_response"] = response

                if response.get("success"):
                    state["final_content"] = response.get("content", "")
                else:
                    err = response.get("metadata", {}).get("error", "Unknown provider error")
                    state["errors"].append(err)
                    state["final_content"] = f"Error: {err}"

                # Attach model + real token usage to the generation span so Langfuse
                # computes actual cost (requires model pricing configured server-side).
                resp_metadata = response.get("metadata", {}) or {}
                model_name = resp_metadata.get("model") or kwargs.get("model")
                usage_details = _extract_usage_details(resp_metadata)
                actual_cost_usd = CostEstimator.actual_cost(model_name, usage_details)
                if actual_cost_usd is not None:
                    state["total_cost_usd"] = state.get("total_cost_usd", 0.0) + actual_cost_usd

                update_current_generation(
                    model=model_name,
                    input=state["messages"],
                    output=response.get("content", ""),
                    usage_details=usage_details,
                    cost_details={"total": actual_cost_usd} if actual_cost_usd is not None else None,
                    metadata={
                        "provider": resp_metadata.get("provider", p_type),
                        "finish_reason": resp_metadata.get("finish_reason"),
                        "temperature": kwargs.get("temperature"),
                        "max_tokens": kwargs.get("max_tokens"),
                        "prompt": (specs.agent_metadata or {}).get("messages_context", {}).get("system_prompt_version"),
                    },
                )

                
        except Exception as e:
            logger.exception("Provider call failed")
            state["errors"].append(str(e))
            state["final_content"] = f"Error calling provider: {str(e)}"
        finally:
            durations = state.setdefault("stage_durations", {})
            durations["llm_generation"] = durations.get("llm_generation", 0.0) + (time.perf_counter() - stage_t0)

        return state

    @observe(name="workflow_node_validate_response")
    async def _validate_response_node(self, state: WorkflowState) -> WorkflowState:
        """Validate the LLM response for quality and sensibility with confidence scoring"""
        state["execution_steps"].append("validate_response")
        state["validation_attempts"] += 1
        stage_t0 = time.perf_counter()
        
        try:
            # Get response content
            response_content = state.get("final_content", "")
            if not response_content or response_content.startswith("Error:"):
                state["validation_feedback"] = "Response generation failed or returned error"
                state["confidence_score"] = 0.0
                return state
            
            # Validate response quality and get confidence score
            validation_result = await self._validate_response_quality(
                response=response_content,
                user_message=state["request"].message,
                state=state
            )
            
            # Update confidence score
            confidence = validation_result.get("confidence", 0.0)
            state["confidence_score"] = confidence
            
            # Threshold check: see config.settings.confidence_threshold
            if confidence >= settings.confidence_threshold:
                state["is_validated"] = True
                logger.info(f"Response validated successfully (attempt {state['validation_attempts']}, confidence: {confidence:.2f})")
            else:
                state["is_validated"] = False
                state["validation_feedback"] = validation_result.get("feedback", f"Confidence too low: {confidence:.2f}")
                logger.warning(f"Response validation failed (attempt {state['validation_attempts']}, confidence: {confidence:.2f}): {state['validation_feedback']}")
                
        except Exception as e:
            logger.exception("Validation node error")
            state["errors"].append(f"Validation error: {str(e)}")
            # If validation itself fails, use low confidence
            state["confidence_score"] = 0.5
            state["is_validated"] = True
        finally:
            durations = state.setdefault("stage_durations", {})
            durations["validation"] = durations.get("validation", 0.0) + (time.perf_counter() - stage_t0)

        return state

    @observe(name="workflow_validate_response_quality", as_type="evaluator", capture_input=False)
    async def _validate_response_quality(
        self,
        response: str,
        user_message: str,
        state: WorkflowState
    ) -> Dict[str, Any]:
        """
        Validate response quality using rule-based checks and LLM validation
        Returns confidence score (0.0 - 1.0) along with validation result

        Typed as "evaluator" (assesses a prior LLM response), not "generation" --
        the actual judge LLM call is nested as its own "generation" span below so
        it still gets cost/usage tracking (evaluator-typed spans don't). capture_output
        is left on (default) since the return value here is already a small, clean
        {is_valid, confidence, ...} dict with many return points -- unlike
        _call_provider_node, there's no noisy WorkflowState leaking into it.
        """
        update_current_span(input={"user_message": user_message, "response": response})
        confidence_score = 0.0
        
        # Rule-based checks with confidence scoring
        if len(response.strip()) < 10:
            return {"is_valid": False, "feedback": "Response is too short", "confidence": 0.1}
        
        if response.count(" ") < 3:
            return {"is_valid": False, "feedback": "Response lacks substance", "confidence": 0.2}
        
        # Check for common error patterns
        error_patterns = [
            "i cannot", "i can't", "i don't have", "i'm unable",
            "as an ai", "i apologize, but", "i'm sorry, but"
        ]
        response_lower = response.lower()
        if any(pattern in response_lower for pattern in error_patterns) and len(response) < 100:
            return {"is_valid": False, "feedback": "Response appears to be a refusal or error message", "confidence": 0.3}
        
        # Base confidence from rule-based checks
        confidence_score = 0.5  # Passed basic checks
        
        # LLM-based validation for semantic quality with confidence scoring
        try:
            from ..providers import create_provider
            specs = state["specs"]
            
            if not specs.provider:
                # No provider, skip LLM validation - return base confidence
                return {"is_valid": True, "confidence": confidence_score}
            
            # Use same provider for validation
            config = specs.provider.to_dict() if hasattr(specs.provider, 'to_dict') else {}
            p_type = specs.provider.provider_type
            config.pop("provider_type", None)
            
            # Auto-inject API keys from centralized settings (config/settings.py)
            if "api_key" not in config:
                provider_key = settings.provider_api_key(p_type)
                if provider_key:
                    config["api_key"] = provider_key
            
            provider = create_provider(p_type, config)
            if not await provider.initialize():
                # Provider init failed, skip LLM validation
                return {"is_valid": True, "confidence": confidence_score}
            
            try:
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

                with start_span("judge_call", as_type="generation"):
                    validation_response = await provider.generate_response(
                        messages=[{"role": "user", "content": validation_prompt}],
                        max_tokens=200,
                        temperature=0.3
                    )

                    validation_metadata = validation_response.get("metadata", {}) or {}
                    update_current_generation(
                        model=validation_metadata.get("model") or specs.provider.model,
                        input=validation_prompt,
                        output=validation_response.get("content", ""),
                        usage_details=_extract_usage_details(validation_metadata),
                        metadata={"provider": validation_metadata.get("provider", p_type), "purpose": "response_validation"},
                    )

                validation_text = validation_response.get("content", "").strip()
                
                # Parse confidence score
                import re
                score_match = re.search(r'SCORE:\s*(\d+)', validation_text)
                
                if score_match:
                    llm_score = int(score_match.group(1))
                    # Normalize to 0-1 scale
                    llm_confidence = min(llm_score / 100.0, 1.0)
                    
                    # Combine base confidence with LLM confidence (weighted average)
                    final_confidence = (confidence_score * 0.3) + (llm_confidence * 0.7)
                    
                    # Extract reasoning
                    reasoning_match = re.search(r'REASONING:\s*(.+)', validation_text, re.IGNORECASE | re.DOTALL)
                    reasoning = reasoning_match.group(1).strip() if reasoning_match else "No reasoning provided"
                    
                    is_valid = final_confidence >= settings.confidence_threshold
                    
                    if is_valid:
                        return {"is_valid": True, "confidence": final_confidence, "reasoning": reasoning}
                    else:
                        return {
                            "is_valid": False, 
                            "confidence": final_confidence,
                            "feedback": f"Confidence too low ({final_confidence:.2f}): {reasoning}"
                        }
                else:
                    # Couldn't parse score, fall back to keyword check
                    logger.warning("Could not parse confidence score from validation response")
                    if "acceptable" in validation_text.lower() or "good" in validation_text.lower():
                        return {"is_valid": True, "confidence": settings.confidence_threshold}
                    else:
                        return {"is_valid": False, "confidence": 0.5, "feedback": validation_text}
                    
            finally:
                await provider.close()
                
        except Exception as e:
            logger.warning(f"LLM validation error, accepting response with base confidence: {e}")
            return {"is_valid": True, "confidence": confidence_score}
    
    @observe(name="workflow_node_finalize")
    async def _finalize_node(self, state: WorkflowState) -> WorkflowState:
        state["execution_steps"].append("finalize")
        
        # Check if confidence is below threshold after all attempts
        confidence = state.get("confidence_score", 0.0)
        
        if confidence < settings.confidence_threshold:
            # Replace with fallback response for low confidence
            logger.warning(f"Final confidence {confidence:.2f} below threshold {settings.confidence_threshold}, using fallback response")
            
            # Generate appropriate fallback message
            fallback_messages = [
                "I'm not confident I can provide an accurate answer to that question right now.",
                "I don't have enough information to give you a reliable response at this time.",
                "I'm uncertain about the best way to answer that. Could you rephrase or provide more context?",
                "I don't know enough about this topic to provide a helpful response."
            ]
            
            # Use the first fallback as default
            state["final_content"] = fallback_messages[0]
            state["errors"].append(f"Low confidence response ({confidence:.2f}) replaced with fallback")
        
        state["status"] = "completed_with_errors" if state["errors"] else "completed"
        state["end_time"] = time.time()

        # Quality signal for the monitoring dashboard -- the LLM-judge confidence
        # score computed in _validate_response_quality, persisted per-trace so it
        # can be trended over time (see docs/EVAL_METRICS.md for the offline
        # counterpart; this is the online, per-request analog).
        score_current_trace(name="response_confidence", value=confidence, data_type="NUMERIC")

        durations = state.get("stage_durations", {})
        state["latency_ms"] = {
            "total": round((state["end_time"] - state["start_time"]) * 1000, 1),
            "retrieval": round(durations.get("retrieval", 0.0) * 1000, 1),
            "llm_generation": round(durations.get("llm_generation", 0.0) * 1000, 1),
            "validation": round(durations.get("validation", 0.0) * 1000, 1),
        }

        logger.info(f"Workflow {state['execution_id']} finished: {state['status']} (confidence: {confidence:.2f}, attempts: {state.get('validation_attempts', 0)})")
        return state

    # Routing
    
    @observe(name="workflow_route_after_initialize")
    def _route_after_initialize(self, state: WorkflowState) -> str:
        specs = state["specs"]
        if specs.data_sources and any(d.enabled for d in specs.data_sources): return "data_sources"
        if specs.tools and any(t.enabled for t in specs.tools): return "tools"
        return "messages"
    
    @observe(name="workflow_route_after_data_sources")
    def _route_after_data_sources(self, state: WorkflowState) -> str:
        specs = state["specs"]
        if specs.tools and any(t.enabled for t in specs.tools): return "tools"
        return "messages"
    
    @observe(name="workflow_route_after_validation")
    def _route_after_validation(self, state: WorkflowState) -> str:
        """Route after validation: retry if failed and under max attempts, else finalize"""
        if state["is_validated"]:
            return "finalize"
        
        if state["validation_attempts"] >= state["max_validation_runs"]:
            logger.warning(f"Max validation attempts ({state['max_validation_runs']}) reached, finalizing anyway")
            state["is_validated"] = True  # Force accept after max attempts
            state["errors"].append(f"Response validation failed after {state['validation_attempts']} attempts")
            return "finalize"
        
        logger.info(f"Retrying response generation (attempt {state['validation_attempts'] + 1}/{state['max_validation_runs']})")
        return "retry"

    # User Context Utilities
    
    def _extract_user_info_for_llm(self, user_context) -> Optional[Dict[str, Any]]:
        if not user_context: return None
        
        from dataclasses import asdict
        ctx = asdict(user_context) if hasattr(user_context, '__dataclass_fields__') else dict(user_context or {})
        
        if not ctx.get("is_authenticated") and not ctx.get("authenticated"):
            return None
            
        info = {k: ctx.get(k) for k in ["user_id", "session_id", "name", "email", "roles"] if ctx.get(k)}
        
        profile = ctx.get("user_profile")
        if profile:
            ace = profile.get("ace_score") if isinstance(profile, dict) else getattr(profile, "ace_score", None)
            if ace is not None: info["ace_score"] = ace
            
        return info if len(info) > 1 else None # >1 because user_id/session_id almost always exist

    def _has_user_context_in_prompt(self, prompt: str) -> bool:
        if not prompt: return False
        indicators = ["user_id", "session_id", "user context", "user information", "authenticated user"]
        prompt_lower = prompt.lower()
        return any(i in prompt_lower for i in indicators)

    def _enhance_prompt_with_user_info(self, prompt: str, user_info: Dict[str, Any]) -> str:
        ctx_str = self._build_user_context_prompt(user_info)
        return f"{ctx_str}\n\n{prompt}" if ctx_str else prompt

    def _build_user_context_prompt(self, info: Dict[str, Any]) -> str:
        if not info: return ""
        lines = []
        if info.get("name"): lines.append(f"User name: {info['name']}")
        if info.get("email"): lines.append(f"User email: {info['email']}")
        if info.get("roles"): lines.append(f"User roles: {', '.join(info['roles'])}")
        if info.get("ace_score") is not None: lines.append(f"User ACE score: {info['ace_score']}")
        
        return "User Context:\n" + "\n".join(f"- {l}" for l in lines) if lines else ""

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
        logger.info("Workflow Engine shutdown")

# Singleton
_workflow_engine_instance: Optional[WorkflowEngine] = None

def get_workflow_engine() -> WorkflowEngine:
    global _workflow_engine_instance
    if _workflow_engine_instance is None:
        _workflow_engine_instance = WorkflowEngine()
    return _workflow_engine_instance
