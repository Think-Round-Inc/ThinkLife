"""
Zoe's Plugin - Lightweight connector
All domain logic (personality, prompts, conversation) stays in agents/zoe/
"""

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict

from agents.zoe import ZoeCore
from agents.zoe.conversation_manager import ConversationKey
from brain.cortex import CortexFlow
from brain.cortex.workflow_engine import QUALITY_THRESHOLD
from brain.specs import (
    AgentCapability,
    AgentConfig,
    AgentExecutionSpec,
    AgentMetadata,
    AgentResponse,
    BrainRequest,
    DataSourceSpec,
    DataSourceType,
    IAgent,
    ProcessingSpec,
    ProviderSpec,
    ReasoningPattern,
)

logger = logging.getLogger(__name__)


class ZoeAgent(IAgent):
    """Zoe Agent - Connector to CortexFlow"""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.initialized = False
        self.zoe_core = None
        self.cortex = None

    @property
    def metadata(self) -> AgentMetadata:
        return AgentMetadata(
            name="Zoe",
            version="0.7.0",
            description="Empathetic AI companion",
            capabilities=[AgentCapability.CONVERSATIONAL, AgentCapability.ANALYTICAL],
            supported_applications=["chatbot", "general", "healing-rooms"],
            requires_auth=False,
            author="ThinkLife",
        )

    async def initialize(self, config: AgentConfig) -> bool:
        try:
            self.config = config
            self.zoe_core = ZoeCore()
            self.cortex = CortexFlow()
            await self.cortex.initialize()

            self.initialized = True
            logger.info("ZoeAgent initialized")
            return True
        except Exception:
            logger.exception("Failed to initialize ZoeAgent")
            return False

    @staticmethod
    def _key(request):
        user = request.user_context
        return ConversationKey(user.session_id, user.user_id, request.application)

    async def create_execution_specs(self, request: BrainRequest) -> AgentExecutionSpec:
        settings = self.config.config
        key = self._key(request)
        profile = request.user_context.user_profile
        use_memory = settings.get("enable_conversation_memory", True)
        history = self.zoe_core.get_conversation_history(key) if use_memory else []
        context = self.zoe_core.prepare_context(
            request.message,
            {
                "user_id": key.user_id,
                "application": key.application,
                "ace_score": profile.ace_score if profile else None,
            },
            key.session_id,
            history=history,
        )
        msg_ctx = {
            "system_prompt": self.zoe_core.build_system_prompt(context),
            "conversation_history": history,
        }

        default_db = Path(__file__).resolve().parent.parent / "data" / "zoe.sqlite3"
        db_path = os.getenv("ZOE_VECTOR_DB_PATH", str(default_db))

        return AgentExecutionSpec(
            data_sources=[
                DataSourceSpec(
                    source_type=DataSourceType.VECTOR_DB,
                    query=request.message,
                    limit=5,
                    enabled=True,
                    config={
                        "collection_name": settings.get("vector_collection", "zoe_knowledge"),
                        "db_path": db_path,
                    },
                ),
            ],
            provider=ProviderSpec(
                provider_type="openai",
                model="gpt-4o-mini",
                temperature=0.7,
                max_tokens=1500,
                custom_params={"presence_penalty": 0.1, "frequency_penalty": 0.1},
            ),
            tools=[],
            processing=ProcessingSpec(
                max_iterations=2,
                timeout_seconds=30.0,
                enable_safety_checks=True,
                enable_conversation_memory=use_memory,
                enable_context_enhancement=settings.get("enable_context_enhancement", True),
                reasoning_pattern=ReasoningPattern(settings.get("reasoning_pattern", "plan_and_execute")),
                require_evidence=settings.get("require_evidence", False),
                execution_strategy="direct",
                eval=True,
            ),
            agent_metadata={"agent_type": "zoe", "messages_context": msg_ctx},
        )

    async def process_request(self, request: BrainRequest) -> AgentResponse:
        if not self.initialized:
            await self.initialize(self.config)

        key = self._key(request)
        started = time.monotonic()
        try:
            specs = await self.create_execution_specs(request)
            store = self.zoe_core.conversation_manager
            turn = store.begin_turn(key) if specs.processing.enable_conversation_memory else None
            result = await self.cortex.process_agent_request(specs, request)
            metadata = {**result.get("metadata", {}), "agent": "zoe", "session_id": key.session_id}
            plan = result.get("execution_plan")
            if plan:
                metadata["execution_plan"] = plan
                for name in ("estimated_cost", "estimated_latency"):
                    if name in plan:
                        metadata[name] = plan[name]

            confidence = metadata.get("confidence_score", 0.0)
            checks = metadata.get("guardrails", {})
            accepted = bool(
                result.get("success")
                and confidence >= QUALITY_THRESHOLD
                and checks.get("is_safe")
                and not checks.get("fallback_used")
            )
            if accepted:
                content = self.zoe_core.post_process_response(
                    result["content"], {"user_id": key.user_id, "session_id": key.session_id}
                )
                if turn is not None:
                    store.commit_turn(key, turn, request.message, content)
            else:
                # Only surface a guardrail's safe fallback, never provider/internal diagnostics.
                content = (
                    result["content"]
                    if checks.get("fallback_used")
                    else self.zoe_core.get_fallback_response()
                )
                metadata.pop("error", None)

            return AgentResponse(
                success=accepted,
                content=content,
                metadata=metadata,
                confidence=confidence,
                processing_time=time.monotonic() - started,
                session_id=key.session_id,
            )
        except Exception as exc:
            logger.warning("Zoe processing failed (%s)", type(exc).__name__)
            return AgentResponse(
                success=False,
                content=self.zoe_core.get_error_response() if self.zoe_core else "Technical error.",
                metadata={"error": "processing_failed", "agent": "zoe"},
                processing_time=time.monotonic() - started,
                session_id=key.session_id,
            )

    async def health_check(self) -> Dict[str, Any]:
        health = {
            "agent": "zoe",
            "status": "healthy" if self.initialized else "not_initialized",
            "initialized": self.initialized,
        }
        if self.zoe_core:
            health["zoe_core"] = self.zoe_core.health_check()
        return health

    async def shutdown(self) -> None:
        if self.zoe_core:
            self.zoe_core.shutdown()
        if self.cortex:
            await self.cortex.shutdown()
        logger.info("ZoeAgent shutdown")


def create_zoe_agent(config: AgentConfig) -> ZoeAgent:
    return ZoeAgent(config)
