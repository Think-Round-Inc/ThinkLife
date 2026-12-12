"""
Cortex - Generalized AI orchestration system
"""

import asyncio
import logging
import time
import uuid
from datetime import datetime
from typing import Dict, Any, AsyncGenerator, Optional, Union
from dotenv import load_dotenv

from ..specs import (
    BrainRequest, BrainConfig, BrainAnalytics, WorkflowExecution,
    AgentExecutionSpec, ExecutionPlan, IAgent,
    ProviderSpec, ProcessingSpec, ApplicationType, UserContext
)
from .workflow_engine import WorkflowEngine, get_workflow_engine
from .reasoning_engine import ReasoningEngine, get_reasoning_engine
from ..data_sources import get_data_source_registry
from ..tools import get_tool_registry
from ..providers import get_provider_registry
from ..guardrails import SecurityManager
from ..guardrails.policy_validator import PolicyValidator
from background import get_background_queue
from evaluation import (
    get_evaluation_manager, CostEstimator, LatencyEstimator, get_latency_statistics,
    initialize_langfuse_client, is_langfuse_enabled, LANGFUSE_AVAILABLE
)

load_dotenv()

logger = logging.getLogger(__name__)

# Conditional Langfuse import for tracing
try:
    from langfuse import observe
except ImportError:
    # No-op decorator if Langfuse not available
    def observe(name=None, **kwargs):
        def decorator(func):
            return func
        return decorator


class CortexFlow:
    """
    CortexFlow - Two-Phase Execution System
    
    Phase 1: Planning - Agent specs - Optional reasoning
    Phase 2: Execution - Workflow engine executes the plan
    
    Key Features:
    - Two-phase execution (planning - execution)
    - Optional reasoning engine for optimization
    - Plugin-based agent system
    - Workflow engine for standardized execution
    """
    
    _instance = None
    _initialized = False
    
    def __new__(cls, config=None):
        """Singleton pattern implementation"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, config: Optional[Union[BrainConfig, Dict[str, Any]]] = None):
        """Initialize the Cortex"""
        if self._initialized:
            return
        
        # Store config
        if isinstance(config, BrainConfig):
            self.config = config
        elif isinstance(config, dict):
            self.config = BrainConfig(**config)
        else:
            self.config = BrainConfig()

        # Core components  
        self.reasoning_engine: Optional[ReasoningEngine] = None
        self.workflow_engine: Optional[WorkflowEngine] = None
        self.provider_registry = get_provider_registry()
        self.tool_registry = get_tool_registry()
        self.data_source_registry = get_data_source_registry()
        self.security_manager: SecurityManager = SecurityManager(self.config.security)
        
        # Analytics and monitoring
        self.analytics = BrainAnalytics()
        self.start_time = datetime.now()
        self.active_executions: Dict[str, WorkflowExecution] = {}

        # Task 7.2 (Epic 5 / Story 5.1): CortexFlow is a singleton, so
        # `analytics` and `active_executions` are shared across every
        # concurrent request.
        self._analytics_lock = asyncio.Lock()
        self._executions_lock = asyncio.Lock()
        
        logger.info("Cortex instance created")

    
    async def initialize(self) -> None:
        """Initialize all Cortex components"""
        if self._initialized:
            return
        
        logger.info("Initializing Cortex components...")
        
        try:
            # Initialize reasoning engine
            self.reasoning_engine = get_reasoning_engine()
            await self.reasoning_engine.initialize()
            
            # Initialize workflow engine 
            self.workflow_engine = get_workflow_engine()
            await self.workflow_engine.initialize()
            
            # Initialize guardrails
            self.security_manager = SecurityManager(self.config.security)
            
            self._initialized = True
            logger.info("Cortex initialized successfully")
            
        except Exception as e:
            logger.critical(f"Failed to initialize Cortex: {e}", exc_info=True)
            raise
    
    
    async def _ensure_initialized(self):
        if not self._initialized:
            await self.initialize()
    
    @observe(name="cortex_process_agent_request")
    async def process_agent_request(
        self,
        agent_specs: AgentExecutionSpec,
        request: BrainRequest
    ) -> Dict[str, Any]:
        """
        Process agent request with agent specs and LLM request.

        """
        execution_id = request.id
        start_time = time.time()
        await self._record_request_start(execution_id)
        result: Optional[Dict[str, Any]] = None

        try:
            result = await self._process_agent_request_inner(agent_specs, request, start_time)
            return result
        finally:
            duration = time.time() - start_time
            success = bool(result.get("success", True)) if result is not None else False
            provider_type = agent_specs.provider.provider_type if agent_specs.provider else None
            application = getattr(request.application, "value", request.application)
            await self._record_request_end(execution_id)
            await self._record_analytics(
                success=success,
                duration=duration,
                provider_type=provider_type,
                application=str(application) if application else None,
                cost=((result or {}).get("metadata") or {}).get("actual_cost_usd"),
            )

    async def _record_request_start(self, execution_id: str) -> None:
        """Track a request as in-flight."""
        async with self._executions_lock:
            self.active_executions[execution_id] = time.time()

    async def _record_request_end(self, execution_id: str) -> None:
        """Stop tracking a request as in-flight."""
        async with self._executions_lock:
            self.active_executions.pop(execution_id, None)

    async def _record_analytics(
        self,
        *,
        success: bool,
        duration: float,
        provider_type: Optional[str] = None,
        application: Optional[str] = None,
        cost: Optional[float] = None,
    ) -> None:
        """
        Update `self.analytics`
        """
        async with self._analytics_lock:
            a = self.analytics
            prev_total = a.total_requests
            a.total_requests += 1

            # Running average response time.
            a.average_response_time = (
                duration if prev_total == 0
                else ((a.average_response_time * prev_total) + duration) / a.total_requests
            )

            prev_successes = round(a.success_rate * prev_total)
            new_successes = prev_successes + (1 if success else 0)
            a.success_rate = new_successes / a.total_requests
            a.error_rate = 1.0 - a.success_rate

            if provider_type:
                a.provider_usage[provider_type] = a.provider_usage.get(provider_type, 0) + 1
            if application:
                a.application_usage[application] = a.application_usage.get(application, 0) + 1
            if cost is not None:
                a.total_cost_usd += cost
                a.priced_requests += 1
                a.average_cost_usd = a.total_cost_usd / a.priced_requests

    async def process_agent_request_streaming(
        self,
        agent_specs: AgentExecutionSpec,
        request: BrainRequest,
    ) -> AsyncGenerator[str, None]:
        """
        Streaming counterpart to `process_agent_request`.
        """
        execution_id = request.id
        start_time = time.time()
        await self._record_request_start(execution_id)
        success = False

        try:
            await self._ensure_initialized()

            if agent_specs.provider:
                is_valid, errors, _ = self.provider_registry.check_provider_and_model(
                    agent_specs.provider.provider_type,
                    agent_specs.provider.model
                )
                if not is_valid:
                    raise ValueError("Provider validation failed")

            for tool in agent_specs.tools:
                if tool.enabled and not self.tool_registry.check_tool_available(tool.name):
                    raise ValueError("A required tool is unavailable")

            for ds in agent_specs.data_sources:
                if ds.enabled and str(ds.source_type) == "vector_db":
                    if not self.data_source_registry.check_data_source_available("vector_db"):
                        raise ValueError("A required data source is unavailable")

            from dataclasses import asdict
            ctx_dict = asdict(request.user_context) if hasattr(request.user_context, '__dataclass_fields__') else dict(request.user_context)
            from brain.guardrails.auth_context import request_auth_token
            token = request_auth_token.get()

            auth_result = await self.security_manager.validate_user(ctx_dict, token=token)
            if not auth_result["valid"]:
                raise PermissionError("Authentication failed")

            # Apply validated authentication context in every execution path.
            validated_context = auth_result["user_context"]

            request.user_context.user_id = validated_context["user_id"]
            request.user_context.session_id = validated_context["session_id"]
            request.user_context.is_authenticated = (
                validated_context.get("is_authenticated") is True
            )

            roles = validated_context.get("roles", [])
            request.user_context.roles = (
                list(roles)
                if request.user_context.is_authenticated
                and isinstance(roles, (list, tuple))
                and all(
                    isinstance(role, str) and role.strip()
                    for role in roles
                )
                else []
            )

            request.user_context.permissions = (
                validated_context.get("permissions", [])
                if request.user_context.is_authenticated
                else []
            )

            ctx_dict = asdict(request.user_context)

            if not self.security_manager.check_rate_limit(request.user_context.user_id, ctx_dict):
                raise PermissionError("Rate limit exceeded")

            self._apply_input_guardrails(request)

            async for chunk in self.workflow_engine.stream_execution(agent_specs, request):
                yield chunk

            success = True

        finally:
            duration = time.time() - start_time
            provider_type = agent_specs.provider.provider_type if agent_specs.provider else None
            application = getattr(request.application, "value", request.application)
            await self._record_request_end(execution_id)
            await self._record_analytics(
                success=success,
                duration=duration,
                provider_type=provider_type,
                application=str(application) if application else None,
            )

    async def _process_agent_request_inner(
        self,
        agent_specs: AgentExecutionSpec,
        request: BrainRequest,
        start_time: float,
    ) -> Dict[str, Any]:
        """
        Process agent request with agent specs and LLM request
        
        Flow:
        1. Check availability of providers, tools, and data sources via registries
        2. Apply guardrails (rate limiting, content filtering)
        3. Check if reasoning is enabled
        4. If reasoning enabled - invoke reasoning engine (create_execution_plan)
        5. If reasoning not enabled - invoke execute_agent_request (workflow engine)
        6. Return response from workflow engine
        """
        start_time = time.time()

        # Langfuse is initialized once at app startup (see main.py lifespan).
        # initialize_langfuse_client() is idempotent after the first call, so this
        # is just a defensive fallback for callers that construct CortexFlow outside
        # the FastAPI lifespan (e.g. scripts, tests).
        if LANGFUSE_AVAILABLE:
            initialize_langfuse_client()

        try:
            await self._ensure_initialized()
            
            # 1. Validation
            if agent_specs.provider:
                is_valid, errors, _ = self.provider_registry.check_provider_and_model(
                    agent_specs.provider.provider_type, 
                    agent_specs.provider.model
                )
                if not is_valid:
                    return self._create_error_response("Provider validation failed", start_time)
            
            for tool in agent_specs.tools:
                if tool.enabled and not self.tool_registry.check_tool_available(tool.name):
                    return self._create_error_response("A required tool is unavailable", start_time)
            
            for ds in agent_specs.data_sources:
                if ds.enabled and str(ds.source_type) == "vector_db":
                    if not self.data_source_registry.check_data_source_available("vector_db"):
                        return self._create_error_response("A required data source is unavailable", start_time)
            
            # 2. Guardrails
            # Convert context safely
            from dataclasses import asdict
            ctx_dict = asdict(request.user_context) if hasattr(request.user_context, '__dataclass_fields__') else dict(request.user_context)
            from brain.guardrails.auth_context import request_auth_token
            token = request_auth_token.get()
            
            auth_result = await self.security_manager.validate_user(ctx_dict, token=token)
            if not auth_result["valid"]:
                return self._create_error_response("Authentication failed", start_time)
            
            # Apply validated authentication context in every execution path.
            validated_context = auth_result["user_context"]

            request.user_context.user_id = validated_context["user_id"]
            request.user_context.session_id = validated_context["session_id"]
            request.user_context.is_authenticated = (
                validated_context.get("is_authenticated") is True
            )

            roles = validated_context.get("roles", [])
            request.user_context.roles = (
                list(roles)
                if request.user_context.is_authenticated
                and isinstance(roles, (list, tuple))
                and all(
                    isinstance(role, str) and role.strip()
                    for role in roles
                )
                else []
            )

            request.user_context.permissions = (
                validated_context.get("permissions", [])
                if request.user_context.is_authenticated
                else []
            )

            ctx_dict = asdict(request.user_context)

            if not self.security_manager.check_rate_limit(request.user_context.user_id, ctx_dict):
                return self._create_error_response("Rate limit exceeded", start_time)
            
            try:
                self._apply_input_guardrails(request)
            except ValueError:
                return self._create_error_response(
                    "Message could not be processed safely",
                    start_time
                )

            # 3. Planning
            strategy = agent_specs.processing.execution_strategy if agent_specs.processing else "direct"
            
            if strategy in ["reasoned", "adaptive"]:
                logger.info(f"Creating execution plan using strategy: {strategy}")
                plan = await self.create_execution_plan(agent_specs, request)
                
                # Validate reasoning output before execution
                validation = self._validate_reasoning_output(plan, request)
                if not validation["valid"]:
                    logger.error(f"Reasoning validation failed: {validation['issues']}")
                    return self._create_error_response(
                        "Reasoning validation failed",
                        start_time
                    )
                
                result = await self.execute_plan(plan, request)
            else:
                logger.info("Executing directly (no reasoning)")
                estimates = self._get_estimates(agent_specs)
                plan = ExecutionPlan(
                    original_specs=agent_specs,
                    optimized_specs=agent_specs,
                    reasoning_applied=False,
                    confidence=1.0,
                    reasoning_notes={"strategy": "direct"},
                    estimated_cost=estimates["cost"],
                    estimated_latency=estimates["latency"]
                )
                result = await self.execute_agent_request(plan, request)
            
            end_time = time.time()
            result["processing_time"] = end_time - start_time
            await get_background_queue().enqueue(
                self._record_latency_evaluation, start_time, end_time, request, name="latency_evaluation"
            )
            return result

        except Exception as e:
            logger.exception("Error processing agent request")
            return self._create_error_response("An internal error occurred. Please try again.", start_time)

    async def _record_latency_evaluation(self, start_time: float, end_time: float, request: BrainRequest) -> None:
        """Feed real request latency into the existing LatencyEvaluator so its rolling
        p50/p95-style stats (exposed via get_analytics()/GET /api/brain/analytics)
        reflect production traffic instead of staying empty forever."""
        try:
            eval_manager = get_evaluation_manager()
            context = {
                "user_id": getattr(request.user_context, "user_id", None),
                "session_id": getattr(request.user_context, "session_id", None),
            }
            await eval_manager.latency_evaluator.evaluate(start_time, end_time, context)
        except Exception as e:
            logger.debug(f"Latency evaluation recording failed (non-fatal): {e}")

    def _create_error_response(self, message: str, start_time: float) -> Dict[str, Any]:
        """Create consistent, policy-protected error responses."""
        try:
            report = PolicyValidator().validate(message)
            safe_message = report.final_output

            if not isinstance(safe_message, str) or not safe_message.strip():
                raise ValueError("Invalid error response content")

        except Exception:
            logger.warning("Error response policy validation failed")
            safe_message = "I'm unable to respond safely right now. Please try again later."

        return {
            "success": False,
            "content": safe_message,
            "metadata": {"error": safe_message},
            "processing_time": time.time() - start_time
        }

    @observe(name="cortex_create_execution_plan")
    async def create_execution_plan(
        self,
        agent_specs: AgentExecutionSpec,
        request: BrainRequest
    ) -> ExecutionPlan:
        """Create execution plan based on strategy"""
        strategy = agent_specs.processing.execution_strategy
        
        if strategy == "reasoned":
            return await self._create_reasoned_plan(agent_specs, request)
        
        elif strategy == "adaptive":
            # Use reasoning, but fallback to agent specs if confidence low
            return await self._create_adaptive_plan(agent_specs, request)
        
        else:
            logger.warning(f"Unknown execution strategy: {strategy}, using direct")
            return self._create_direct_plan(agent_specs)
    
    @observe(name="cortex_create_direct_plan")
    def _create_direct_plan(self, agent_specs: AgentExecutionSpec) -> ExecutionPlan:
        estimates = self._get_estimates(agent_specs)
        return ExecutionPlan(
            original_specs=agent_specs,
            optimized_specs=agent_specs,
            reasoning_applied=False,
            confidence=1.0,
            reasoning_notes={"strategy": "direct", "message": "Skipped reasoning as requested"},
            estimated_cost=estimates["cost"],
            estimated_latency=estimates["latency"]
        )
    
    @observe(name="cortex_create_reasoned_plan")
    async def _create_reasoned_plan(
        self,
        agent_specs: AgentExecutionSpec,
        request: BrainRequest
    ) -> ExecutionPlan:
        try:
            reasoning_result = await self.reasoning_engine.optimize_execution_specs(
                original_specs=agent_specs,
                request=request,
                context=self._get_execution_context()
            )
            
            return ExecutionPlan(
                original_specs=agent_specs,
                optimized_specs=reasoning_result.get("optimized_specs", agent_specs),
                reasoning_applied=True,
                confidence=reasoning_result.get("confidence", 0.8),
                reasoning_notes=reasoning_result.get("notes", {}),
                estimated_cost=reasoning_result.get("estimated_cost", 0.0),
                estimated_latency=reasoning_result.get("estimated_latency", 0.0)
            )
        except Exception as e:
            logger.warning(f"Reasoning failed, falling back to direct: {e}")
            return self._create_direct_plan(agent_specs)
    
    @observe(name="cortex_create_adaptive_plan")
    async def _create_adaptive_plan(
        self,
        agent_specs: AgentExecutionSpec,
        request: BrainRequest
    ) -> ExecutionPlan:
        try:
            reasoning_result = await self.reasoning_engine.optimize_execution_specs(
                original_specs=agent_specs,
                request=request,
                context=self._get_execution_context()
            )
            
            confidence = reasoning_result.get("confidence", 0.0)
            threshold = agent_specs.processing.reasoning_threshold
            
            if confidence >= threshold:
                # High confidence - use reasoning suggestions
                logger.info(f"Using reasoning suggestions (confidence: {confidence} >= {threshold})")
                
                return ExecutionPlan(
                    original_specs=agent_specs,
                    optimized_specs=reasoning_result["optimized_specs"],
                    reasoning_applied=True,
                    confidence=confidence,
                    reasoning_notes=reasoning_result.get("notes", {}),
                    estimated_cost=reasoning_result.get("estimated_cost", 0.0),
                    estimated_latency=reasoning_result.get("estimated_latency", 0.0)
                )
            else:
                # Low confidence - stick with agent specs
                logger.info(f"Reasoning confidence too low ({confidence} < {threshold}), using agent specs")
                
                estimates = self._get_estimates(agent_specs)
                return ExecutionPlan(
                    original_specs=agent_specs,
                    optimized_specs=agent_specs,
                    reasoning_applied=False,
                    confidence=1.0,
                    reasoning_notes={
                        "skipped": f"confidence {confidence} < {threshold}",
                        "suggestion": reasoning_result.get("notes", {})
                    },
                    estimated_cost=estimates["cost"],
                    estimated_latency=estimates["latency"]
                )
        except Exception as e:
            logger.warning(f"Adaptive planning failed, falling back to direct: {e}")
            return self._create_direct_plan(agent_specs)
    
    def _get_execution_context(self) -> Dict[str, Any]:
        """Gather context for reasoning engine"""
        from ..providers.provider_registry import PROVIDER_CONFIGS
        from ..tools.tool_registry import TOOLS
        from ..data_sources.data_source_registry import DATA_SOURCES
        
        return {
            "available_providers": list(PROVIDER_CONFIGS.keys()),
            "available_tools": TOOLS,
            "data_sources": DATA_SOURCES,
            "system_load": {
                "total_requests": self.analytics.total_requests,
                "average_response_time": self.analytics.average_response_time
            }
        }
    
    def _get_estimates(self, specs: AgentExecutionSpec) -> Dict[str, float]:
        try:
            eval_manager = get_evaluation_manager()
            stats = eval_manager.get_latency_statistics() if hasattr(eval_manager, 'get_latency_statistics') else None
            
            return {
                "cost": CostEstimator.estimate(specs),
                "latency": LatencyEstimator.estimate(specs, stats)
            }
        except Exception as e:
            logger.warning(f"Estimation failed: {e}")
            return {"cost": 0.0, "latency": 1.0}
    
    def _validate_reasoning_output(self, plan: ExecutionPlan, request: BrainRequest) -> Dict[str, Any]:
        """
        Validate reasoning engine output before workflow execution
        
        Checks:
        1. Plan has valid specs
        2. Provider is specified and valid
        3. Reasoning confidence is reasonable
        4. Optimized specs are different from original (if reasoning was applied)
        """
        issues = []
        
        try:
            # Check if plan exists
            if not plan:
                return {"valid": False, "issues": ["No execution plan generated"]}
            
            # Check if optimized specs exist
            if not plan.optimized_specs:
                issues.append("No optimized specs in plan")
            
            # Check provider
            if plan.optimized_specs and not plan.optimized_specs.provider:
                issues.append("No provider specified in optimized specs")
            
            # Check reasoning confidence if reasoning was applied
            if plan.reasoning_applied:
                if plan.confidence < 0.3:
                    issues.append(f"Reasoning confidence too low: {plan.confidence}")
                    logger.warning(f"Low reasoning confidence: {plan.confidence}")
                
                # Verify reasoning made meaningful changes
                if plan.optimized_specs and plan.original_specs:
                    original_dict = plan.original_specs.to_dict() if hasattr(plan.original_specs, 'to_dict') else {}
                    optimized_dict = plan.optimized_specs.to_dict() if hasattr(plan.optimized_specs, 'to_dict') else {}
                    
                    # Check if specs are identical (reasoning didn't do anything)
                    if original_dict == optimized_dict:
                        logger.info("Reasoning applied but specs unchanged - this may be intentional")
                        # Not necessarily an issue, reasoning might have validated the original specs
            
            # Check if estimated cost/latency are reasonable
            if plan.estimated_cost and plan.estimated_cost < 0:
                issues.append(f"Invalid estimated cost: {plan.estimated_cost}")
            
            if plan.estimated_latency and plan.estimated_latency < 0:
                issues.append(f"Invalid estimated latency: {plan.estimated_latency}")
            
            # Validate specs have necessary components
            if plan.optimized_specs:
                specs = plan.optimized_specs
                
                # Check provider details
                if specs.provider:
                    if not specs.provider.provider_type:
                        issues.append("Provider type not specified")
                    if not specs.provider.model:
                        issues.append("Provider model not specified")
            
            if issues:
                logger.warning(f"Reasoning validation found {len(issues)} issue(s): {', '.join(issues)}")
                return {"valid": False, "issues": issues}
            
            logger.info("Reasoning output validated successfully")
            return {"valid": True, "issues": []}
            
        except Exception as e:
            logger.error(f"Reasoning validation error: {e}")
            return {"valid": False, "issues": [f"Validation error: {str(e)}"]}
    
    @observe(name="cortex_execute_plan")
    async def execute_plan(
        self,
        plan: ExecutionPlan,
        request: BrainRequest,
        agent: Optional[IAgent] = None
    ) -> Dict[str, Any]:
        """Execute plan via workflow engine"""
        try:
            result = await self.workflow_engine.execute_plan(plan=plan, request=request)
            result["execution_plan"] = plan.to_dict()
            return result
        except Exception as e:
            logger.error(f"Execution failed: {e}")
            raise
    
    @observe(name="cortex_execute_agent_request")
    async def execute_agent_request(
        self,
        plan: ExecutionPlan,
        request: BrainRequest
    ) -> Dict[str, Any]:
        return await self.execute_plan(plan, request, None)
    
    def _safe_api_metadata(self, agent_metadata):
        """Preserve approved public metadata without exposing raw internals."""
        import math
        from datetime import datetime

        safe_metadata = {}

        if not isinstance(agent_metadata, dict):
            return safe_metadata

        def safe_number(value):
            try:
                return (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                )
            except (ValueError, OverflowError):
                return False

        for key in (
            "confidence_score",
            "duration_seconds",
            "estimated_cost",
            "estimated_latency",
            "validation_attempts",
            "actual_cost_usd",
        ):
            value = agent_metadata.get(key)
            if safe_number(value):
                safe_metadata[key] = value

        if (
            "actual_cost_usd" in agent_metadata
            and agent_metadata["actual_cost_usd"] is None
        ):
            safe_metadata["actual_cost_usd"] = None

        latency = agent_metadata.get("latency_ms")
        if isinstance(latency, dict):
            safe_metadata["latency_ms"] = {
                key: value
                for key, value in latency.items()
                if isinstance(key, str)
                and key.isidentifier()
                and len(key) <= 80
                and safe_number(value)
            }

        plan = agent_metadata.get("execution_plan")
        if isinstance(plan, dict):
            safe_plan = {}

            if isinstance(plan.get("reasoning_applied"), bool):
                safe_plan["reasoning_applied"] = plan["reasoning_applied"]

            for key in (
                "confidence",
                "estimated_cost",
                "estimated_latency",
            ):
                if safe_number(plan.get(key)):
                    safe_plan[key] = plan[key]

            planned_at = plan.get("planned_at")
            if isinstance(planned_at, str):
                try:
                    datetime.fromisoformat(planned_at)
                    safe_plan["planned_at"] = planned_at
                except ValueError:
                    pass

            safe_metadata["execution_plan"] = safe_plan

        guardrails = agent_metadata.get("guardrails")
        if isinstance(guardrails, dict):
            safe_guardrails = {}

            for key in ("is_safe", "fallback_used"):
                if isinstance(guardrails.get(key), bool):
                    safe_guardrails[key] = guardrails[key]

            failed = guardrails.get("failed_policies")
            if isinstance(failed, list):
                safe_guardrails["failed_policies"] = [
                    name for name in failed
                    if isinstance(name, str)
                    and name.isidentifier()
                    and len(name) <= 100
                ]

            if guardrails.get("schema_errors"):
                safe_guardrails["schema_errors"] = [
                    "Response schema validation failed"
                ]

            safe_metadata["guardrails"] = safe_guardrails

        if isinstance(agent_metadata.get("errors"), list):
            safe_metadata["errors"] = [
                "Workflow processing issue"
                for _ in agent_metadata["errors"]
            ]

        moderation = agent_metadata.get("output_moderation")
        if moderation in ("passed", "blocked"):
            safe_metadata["output_moderation"] = moderation

        return safe_metadata

    async def process_request(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generic entry point for the raw-dict app API (POST /api/brain and its
        per-application aliases in main.py). Builds a default direct-execution
        spec from the configured provider and delegates to process_agent_request.

        Agent plugins (e.g. Zoe) should call process_agent_request directly with
        their own AgentExecutionSpec instead of going through this method.
        """
        await self._ensure_initialized()

        user_context_data = data.get("user_context") or {}
        user_id = str(user_context_data.get("user_id") or data.get("user_id") or "anonymous")
        session_id = str(data.get("id") or user_context_data.get("session_id") or uuid.uuid4())

        try:
            application = ApplicationType(data.get("application", "general"))
        except ValueError:
            application = ApplicationType.GENERAL

        request = BrainRequest(
            id=session_id,
            application=application,
            message=data.get("message", ""),
            user_context=UserContext(
                user_id=user_id,
                session_id=session_id,
                is_authenticated=(
                    user_context_data.get("is_authenticated") is True
                ),
                roles=(
                    list(user_context_data["roles"])
                    if user_context_data.get("is_authenticated") is True
                    and isinstance(user_context_data.get("roles"), (list, tuple))
                    and all(
                        isinstance(role, str) and role.strip()
                        for role in user_context_data["roles"]
                    )
                    else []
                ),
            ),
        )

        default_provider_config = (self.config.providers or {}).get("openai", {})
        agent_specs = AgentExecutionSpec(
            provider=ProviderSpec(
                provider_type="openai",
                model=default_provider_config.get("model"),
                temperature=default_provider_config.get("temperature", 0.7),
                max_tokens=default_provider_config.get("max_tokens", 2000),
            ),
            processing=ProcessingSpec(execution_strategy="direct"),
        )

        result = await self.process_agent_request(agent_specs, request)

        raw_metadata = result.get("metadata")
        public_metadata = self._safe_api_metadata(raw_metadata)

        public_error = None
        if (
            isinstance(raw_metadata, dict)
            and raw_metadata.get("error")
        ):
            public_error = "Unable to process the request safely."
            public_metadata["error"] = public_error

        return {
            "success": result.get("success", False),
            "message": result.get("content"),
            "data": {
                "execution_id": result.get("execution_id"),
                "confidence": result.get("confidence"),
            },
            "error": public_error,
            "metadata": public_metadata,
            "timestamp": datetime.now().isoformat(),
        }

    async def get_health_status(self) -> Dict[str, Any]:
        """
        Aggregate health of the Brain and its dependencies.

        Returns a dict matching the `HealthStatus` shape already defined in
        `brain/specs/core_specs.py` (overall/providers/system/timestamp).

        This is the fix (Epic 5 / Story 5.1, "health check endpoints".
        """
        from ..providers.provider_registry import PROVIDER_CONFIGS
        from ..resilience import all_circuit_breaker_status

        circuit_breaker_status = all_circuit_breaker_status()

        provider_health: Dict[str, Dict[str, Any]] = {}
        for provider_type in PROVIDER_CONFIGS:
            is_valid, errors, _ = self.provider_registry.check_provider_and_model(provider_type)
            entry = {"available": is_valid, "errors": errors}
            # Circuit breakers are created lazily (brain/resilience/circuit_breaker.py)
            # on first real generate_response() call, so a provider that's
            # never been called yet simply won't have an entry here.
            if provider_type in circuit_breaker_status:
                entry["circuit_breaker"] = circuit_breaker_status[provider_type]
            provider_health[provider_type] = entry

        workflow_ready = bool(self.workflow_engine and getattr(self.workflow_engine, "_initialized", False))
        system = {
            "initialized": self._initialized,
            "workflow_engine_ready": workflow_ready,
            "reasoning_engine_ready": self.reasoning_engine is not None,
            "langfuse_tracing_active": is_langfuse_enabled(),
            "active_executions": len(self.active_executions),
            "uptime_seconds": (datetime.now() - self.start_time).total_seconds(),
        }

        any_provider_available = any(p["available"] for p in provider_health.values())
        any_circuit_open = any(cb.get("state") == "open" for cb in circuit_breaker_status.values())

        if self._initialized and any_provider_available and not any_circuit_open:
            overall = "healthy"
        elif self._initialized and (any_provider_available or any_circuit_open):
            overall = "degraded"  # Brain is up, but either no provider is usable or a circuit is open
        else:
            overall = "unhealthy"

        return {
            "overall": overall,
            "providers": provider_health,
            "system": system,
            "timestamp": datetime.now().isoformat(),
        }

    async def get_analytics(self) -> Dict[str, Any]:
        """
        Brain-level analytics: request volume/success/latency counters (updated in
        _record_analytics on each process_agent_request completion) plus the
        LatencyEvaluator's rolling p50/p95-style stats. Cost and quality rollups
        live in Langfuse's own dashboards (see backend/docs/LANGFUSE_SETUP.md) --
        there's no local cost aggregator yet, so this endpoint doesn't fabricate one.
        """
        from dataclasses import asdict

        analytics = asdict(self.analytics)
        analytics["uptime_seconds"] = (datetime.now() - self.start_time).total_seconds()
        analytics["latency_statistics"] = get_latency_statistics()
        return analytics


    def _apply_input_guardrails(self, request: BrainRequest) -> None:
        sanitized_message = self.security_manager.sanitize_input(
            request.message
        )

        if not sanitized_message:
            raise ValueError("Message is empty after sanitization")

        redaction_result = self.security_manager.redact_sensitive_data(
            sanitized_message
        )

        redacted_message = redaction_result["content"]

        if not isinstance(redacted_message, str) or not redacted_message.strip():
            raise ValueError("Invalid message after redaction")

        content_check = self.security_manager.filter_content(
            redacted_message
        )

        if not content_check["safe"]:
            raise ValueError("Message blocked by content filter")

        safe_message = content_check["content"]

        if not isinstance(safe_message, str) or not safe_message.strip():
            raise ValueError("Invalid message after content filtering")

        request.message = safe_message

    async def shutdown(self):
        logger.info("Shutting down CortexFlow...")
        try:
            if self.workflow_engine:
                await self.workflow_engine.shutdown()
            
            if self.reasoning_engine and hasattr(self.reasoning_engine, 'shutdown'):
                await self.reasoning_engine.shutdown()
            
            self._initialized = False
            logger.info("CortexFlow shutdown complete")
        except Exception as e:
            logger.error(f"Error during shutdown: {e}")
