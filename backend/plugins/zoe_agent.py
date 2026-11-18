"""
Zoe's Plugin - Lightweight connector
All domain logic (personality, prompts, conversation) stays in agents/zoe/
"""

import logging
import sys
import os
from typing import Any, AsyncGenerator, Dict, List, Optional

backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from brain.specs import (
    IAgent, IStreamingAgent, AgentMetadata, AgentConfig, AgentResponse, BrainRequest,
    AgentCapability, AgentExecutionSpec, DataSourceSpec, ProviderSpec, 
    ProcessingSpec, DataSourceType
)
from brain.cortex import CortexFlow
from brain.guardrails.policy_validator import PolicyValidator
from agents.zoe import ZoeCore
from config import settings

logger = logging.getLogger(__name__)


class ZoeAgent(IStreamingAgent):
    """Zoe Agent - Connector to CortexFlow. Implements IStreamingAgent (Task 10.2) in addition to IAgent."""
    
    def __init__(self, config: AgentConfig):
        self.config = config
        self.initialized = False
        self.zoe_core = None
        self.cortex = None
    
    def _validate_final_response(
        self, response: str
    ) -> tuple[str, bool]:
        """Validate and redact post-processed assistant output."""
        safe_fallback = (
            "I'm unable to respond safely right now. "
            "Please try again later."
        )

        try:
            validator = PolicyValidator()
            report = validator.validate(response)
            candidate = report.final_output
            blocked = not report.is_safe or report.fallback_used

            if not isinstance(candidate, str) or not candidate.strip():
                raise ValueError("Invalid validated response")

            redaction = self.cortex.security_manager.redact_sensitive_data(
                candidate, is_output=True
            )
            safe_response = redaction["content"]

            if not isinstance(safe_response, str) or not safe_response.strip():
                raise ValueError("Invalid redacted response")

            final_report = validator.validate(safe_response)

            if not final_report.is_safe or final_report.fallback_used:
                return safe_fallback, True

            return safe_response, blocked

        except Exception:
            logger.warning("Zoe final response validation failed")
            return safe_fallback, True

    def _protect_history_input(self, message: str) -> str:
        """Protect user content before conversation history storage."""
        try:
            security = self.cortex.security_manager
            sanitized = security.sanitize_input(message)
            redaction = security.redact_sensitive_data(sanitized)
            safe_message = redaction["content"]

            if not isinstance(safe_message, str) or not safe_message.strip():
                raise ValueError("Invalid sanitized history input")

            return safe_message

        except Exception:
            logger.warning("Zoe history input protection failed")
            return "[Message withheld for privacy protection]"

    @property
    def metadata(self) -> AgentMetadata:
        return AgentMetadata(
            name="Zoe",
            version="0.7.0",
            description="Empathetic AI companion",
            capabilities=[AgentCapability.CONVERSATIONAL, AgentCapability.ANALYTICAL],
            supported_applications=["chatbot", "general"],
            requires_auth=False,
            author="ThinkLife"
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
    
    async def create_execution_specs(self, request: BrainRequest) -> AgentExecutionSpec:
        # 1. Context
        user_context = {
            "user_id": request.user_context.user_id,
            "ace_score": getattr(request.user_context.user_profile, 'ace_score', None) if request.user_context.user_profile else None
        }
        
        context = self.zoe_core.prepare_context(
            message=request.message,
            user_context=user_context,
            session_id=request.user_context.session_id
        )
        
        # 2. History & Prompt
        history = self.zoe_core.get_conversation_history(request.user_context.session_id)
        prompt, prompt_version = self.zoe_core.build_system_prompt_versioned(context)

        msg_ctx = {
            "system_prompt": prompt,
            "system_prompt_version": prompt_version,
            "conversation_history": history[-10:],
            "current_message": request.message
        }
        
        chroma_mode = settings.zoe_chroma_mode.strip().lower()
        retrieval_config = {"chroma_mode": chroma_mode}
        if chroma_mode == "local":
            retrieval_config["persist_directory"] = settings.zoe_vector_db_path_resolved
        elif chroma_mode == "replica":
            retrieval_config.update({
                "chroma_host": settings.zoe_chroma_host,
                "read1_port": settings.zoe_chroma_read1_port,
                "read2_port": settings.zoe_chroma_read2_port
            })
        provider, model = settings.default_llm()
        # penalties are OpenAI-API params; openrouter is OpenAI-compatible
        extra = {"presence_penalty": 0.1, "frequency_penalty": 0.1} if provider in ("openai", "openrouter") else {}
        
        return AgentExecutionSpec(
            data_sources=[
                DataSourceSpec(
                    source_type=DataSourceType.VECTOR_DB,
                    query=request.message,
                    limit=5,
                    enabled=True,
                    config=retrieval_config
                ),
            ],
            provider=ProviderSpec(
                provider_type=provider,
                model=model,
                temperature=0.7,
                max_tokens=1500,
                custom_params=extra
            ),
            tools=[],
            processing=ProcessingSpec(
                max_iterations=2,
                timeout_seconds=30.0,
                enable_safety_checks=True,
                enable_conversation_memory=True,
                execution_strategy="direct",
                eval=True
            ),
            agent_metadata={
                "agent_type": "zoe",
                "messages_context": msg_ctx
            }
        )
    
    async def process_request(self, request: BrainRequest) -> AgentResponse:
        if not self.initialized:
            await self.initialize(self.config)
        
        session_id = request.user_context.session_id
        start_time = 0.0
        
        try:
            import time
            start_time = time.time()
            
            agent_specs = await self.create_execution_specs(request)
            
            logger.info(f"Zoe processing for session: {session_id}")
            cortex_res = await self.cortex.process_agent_request(agent_specs, request)
            
            if cortex_res.get("success"):
                llm_res = cortex_res.get("content", "")
                
                # Context for post-processing
                u_ctx = {
                    "user_id": request.user_context.user_id,
                    "ace_score": getattr(request.user_context, 'ace_score', None)
                }
                ctx = self.zoe_core.prepare_context(request.message, u_ctx, session_id)
                
                final_res = self.zoe_core.post_process_response(llm_res, ctx)
                final_res, output_blocked = self._validate_final_response(
                    final_res
                )
                safe_user_message = self._protect_history_input(
                    request.message
                )
                
                self.zoe_core.update_conversation(
                    session_id, safe_user_message, final_res
                )
                
                # Prepare metadata
                metadata = {
                    **cortex_res.get("metadata", {}),
                    "agent": "zoe",
                    "session_id": session_id
                }
                
                if output_blocked:
                    metadata["output_moderation"] = "blocked"

                # Include execution plan and estimates if available
                if "execution_plan" in cortex_res:
                    metadata["execution_plan"] = cortex_res["execution_plan"]
                    # Hoist estimates to top-level metadata for visibility
                    if "estimated_cost" in cortex_res["execution_plan"]:
                        metadata["estimated_cost"] = cortex_res["execution_plan"]["estimated_cost"]
                    if "estimated_latency" in cortex_res["execution_plan"]:
                        metadata["estimated_latency"] = cortex_res["execution_plan"]["estimated_latency"]
                
                return AgentResponse(
                    success=True,
                    content=final_res,
                    metadata=metadata,
                    confidence=0.9,
                    processing_time=time.time() - start_time,
                    session_id=session_id
                )
            else:
                logger.error("Cortex request failed")
                fallback = self.zoe_core.get_fallback_response()
                fallback, output_blocked = self._validate_final_response(
                    fallback
                )

                previous_metadata = cortex_res.get("metadata") or {}
                previous_guardrails = previous_metadata.get("guardrails") or {}

                output_blocked = (
                    output_blocked
                    or previous_metadata.get("output_moderation") == "blocked"
                    or previous_guardrails.get("is_safe") is False
                    or previous_guardrails.get("fallback_used") is True
                    or bool(previous_guardrails.get("schema_errors"))
                )

                return AgentResponse(
                    success=False,
                    content=fallback,
                    metadata={
                        "error": "Unable to process the request safely.",
                        "agent": "zoe",
                        "output_moderation": (
                            "blocked" if output_blocked else "passed"
                        ),
                    },
                    processing_time=time.time() - start_time,
                    session_id=session_id
                )
        
        except Exception as e:
            logger.exception("ZoeAgent process error")

            try:
                error_res = (
                    self.zoe_core.get_error_response()
                    if self.zoe_core
                    else "Technical error."
                )
            except Exception:
                error_res = (
                    "I'm unable to respond safely right now. "
                    "Please try again later."
                )

            error_res, output_blocked = self._validate_final_response(
                error_res
            )

            return AgentResponse(
                success=False,
                content=error_res,
                metadata={
                    "error": "Unable to process the request safely.",
                    "agent": "zoe",
                    "output_moderation": (
                        "blocked" if output_blocked else "passed"
                    ),
                },
                processing_time=time.time() - start_time if start_time else 0,
                session_id=session_id
            )

    async def stream_response(self, request: BrainRequest) -> AsyncGenerator[str, None]:
        """
        Streaming counterpart to `process_request`
        """
        if not self.initialized:
            await self.initialize(self.config)

        session_id = request.user_context.session_id
        agent_specs = await self.create_execution_specs(request)
        logger.info(f"Zoe streaming for session: {session_id}")

        full_response_parts: List[str] = []
        post_processed: Optional[str] = None
        try:
            async for chunk in self.cortex.process_agent_request_streaming(agent_specs, request):
                full_response_parts.append(chunk)
                yield chunk
        finally:
            full_response = "".join(full_response_parts)
            if full_response:
                u_ctx = {
                    "user_id": request.user_context.user_id,
                    "ace_score": getattr(request.user_context, "ace_score", None),
                }
                ctx = self.zoe_core.prepare_context(request.message, u_ctx, session_id)
                candidate = self.zoe_core.post_process_response(
                    full_response, ctx
                )

                safe_response, output_blocked = self._validate_final_response(
                    candidate
                )

                # Never append content that changes previously delivered chunks.
                if (
                    not output_blocked
                    and safe_response.startswith(full_response)
                ):
                    post_processed = safe_response
                    history_response = safe_response
                else:
                    # Suppress unsafe or incompatible supplementary content.
                    post_processed = None
                    history_response, _ = self._validate_final_response(
                        full_response
                    )

                safe_user_message = self._protect_history_input(
                    request.message
                )

                self.zoe_core.update_conversation(
                    session_id, safe_user_message, history_response
                )

        # Only reached on normal stream completion - a client disconnect
        # (GeneratorExit) propagates out through the `finally` above and
        # this line is never reached in that case.
        if post_processed is not None:
            supplement = post_processed[len(full_response):]
            if supplement:
                yield supplement

    async def health_check(self) -> Dict[str, Any]:
        health = {
            "agent": "zoe",
            "status": "healthy" if self.initialized else "not_initialized",
            "initialized": self.initialized
        }
        if self.zoe_core:
            health["zoe_core"] = self.zoe_core.health_check()
        return health
    
    async def shutdown(self) -> None:
        if self.zoe_core: self.zoe_core.shutdown()
        if self.cortex: await self.cortex.shutdown()
        logger.info("ZoeAgent shutdown")


def create_zoe_agent(config: AgentConfig) -> ZoeAgent:
    return ZoeAgent(config)
