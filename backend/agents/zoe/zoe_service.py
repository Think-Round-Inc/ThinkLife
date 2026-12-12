"""
Zoe Service - Frontend Interface

This service provides the interface between the frontend and the plugin architecture.
All LLM processing goes through: Frontend - ZoeService - Plugin - CortexFlow

Usage:
    from agents.zoe import ZoeService
    
    service = ZoeService()
    await service.initialize()
    
    response = await service.process_message(
        message="I'm feeling anxious",
        user_id="user_123",
        session_id="session_1",
        user_context={"ace_score": 5}
    )
"""

import logging
import uuid
from typing import Any, AsyncGenerator, Dict, Optional
from datetime import datetime
from brain.guardrails.policy_validator import PolicyValidator
from brain.guardrails.hallucination_tracker import HallucinationTracker

from evaluation import observe, safe_propagate_attributes, update_current_span, score_current_trace

logger = logging.getLogger(__name__)


class ZoeService:
    """
    Zoe Service - Clean interface for frontend
    
    This service:
    1. Receives requests from frontend/API
    2. Uses ZoeCore to prepare context and check safety
    3. Invokes the ZoeAgent plugin for LLM processing
    4. Returns formatted response to frontend
    
    All LLM calls go through the plugin - cortex architecture.
    """
    
    def __init__(self):
        self.zoe_core = None
        self.zoe_agent = None
        self.initialized = False
        self.policy_validator = PolicyValidator()
        self.hallucination_tracker = HallucinationTracker()
    
    def _record_hallucination_observation(
        self,
        reason="insufficient_evidence"
    ) -> None:
        """Record an unevaluated observation without exposing message content."""
        try:
            observation = self.hallucination_tracker.observe(
                status="unevaluated",
                agent_name="zoe",
                groundedness_score=None,
                reason=reason
            )

            if not observation["persisted"]:
                logger.warning(
                    "Hallucination observation was not persisted"
                )

        except Exception:
            logger.exception(
                "Hallucination observation tracking failed"
            )

    def _safe_public_metadata(self, agent_metadata):
        """Preserve approved public metadata without exposing raw internals."""
        import math
        from datetime import datetime

        safe_metadata = {"agent": "zoe"}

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

    @staticmethod
    def _combined_moderation_status(agent_metadata, output_blocked):
        """Preserve earlier blocking decisions across response layers."""
        if output_blocked:
            return "blocked"

        if isinstance(agent_metadata, dict):
            if agent_metadata.get("output_moderation") == "blocked":
                return "blocked"

            guardrails = agent_metadata.get("guardrails")
            if isinstance(guardrails, dict):
                if (
                    guardrails.get("is_safe") is False
                    or guardrails.get("fallback_used") is True
                    or bool(guardrails.get("schema_errors"))
                ):
                    return "blocked"

        return "passed"

    def _moderate_final_response(
        self,
        response_text: str,
        context: Optional[Dict[str, Any]] = None
    ) -> tuple[str, bool]:
        """Protect responses generated at the Zoe service boundary."""

        safe_replacement = (
            "I'm unable to respond safely right now. "
            "Please try again later."
        )

        try:
            report = self.policy_validator.validate(
                response_text,
                context
            )

            candidate = report.final_output
            output_blocked = (
                not report.is_safe or report.fallback_used
            )

            if not isinstance(candidate, str) or not candidate.strip():
                raise ValueError("Invalid moderated response")

            security_manager = self.zoe_agent.cortex.security_manager

            redaction_result = security_manager.redact_sensitive_data(
                candidate,
                is_output=True
            )

            safe_response = redaction_result["content"]

            if not isinstance(safe_response, str) or not safe_response.strip():
                raise ValueError("Invalid redacted response")

            final_report = self.policy_validator.validate(
                safe_response,
                context
            )

            if not final_report.is_safe or final_report.fallback_used:
                return safe_replacement, True

            return safe_response, output_blocked

        except Exception:
            logger.warning("Final response moderation failed")
            return safe_replacement, True

    def _sanitize_history_message(self, message: str) -> str:
        """Protect user messages before conversation history storage."""

        try:
            if not isinstance(message, str):
                raise ValueError("Invalid history message")

            security_manager = self.zoe_agent.cortex.security_manager

            sanitized_message = security_manager.sanitize_input(
                message
            )

            redaction_result = security_manager.redact_sensitive_data(
                sanitized_message
            )

            safe_message = redaction_result["content"]

            if not isinstance(safe_message, str) or not safe_message.strip():
                raise ValueError("Invalid sanitized history message")

            return safe_message

        except Exception:
            logger.warning("Conversation history sanitization failed")
            return "[Message withheld for privacy protection]"

    async def initialize(self) -> bool:
        """Initialize ZoeService"""
        try:
            from .zoe_core import ZoeCore
            from plugins.zoe_agent import ZoeAgent
            from brain.specs import AgentConfig
            
            # Initialize ZoeCore (personality, conversation)
            self.zoe_core = ZoeCore()
            logger.info("ZoeCore initialized")
            
            # Initialize ZoeAgent plugin
            config = AgentConfig(agent_id="zoe_main")
            self.zoe_agent = ZoeAgent(config)
            await self.zoe_agent.initialize(config)
            logger.info("ZoeAgent plugin initialized")
            
            self.initialized = True
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize ZoeService: {e}")
            return False
    
    @observe(name="zoe_chat", as_type="agent", capture_input=False, capture_output=False)
    async def process_message(
        self,
        message: str,
        user_id: str = "anonymous",
        session_id: Optional[str] = None,
        user_context: Optional[Dict[str, Any]] = None,
        application: str = "chatbot"
    ) -> Dict[str, Any]:
        """
        Process a user message through the plugin architecture

        Args:
            message: User's message
            user_id: User identifier
            session_id: Session ID from brain's unified session management
            user_context: Optional user context (ace_score, etc.) - should include session_id
            application: Application type

        Returns:
            Dictionary with response and metadata
        """
        # This is the root span of the trace (see @observe above). Every downstream
        # call (cortex, workflow nodes, provider generations) nests under it.

        if not self.initialized:
            await self.initialize()

        # Ensure user_context is a dict
        if user_context is None:
            user_context = {}

        # Resolve session_id
        if not session_id:
            session_id = user_context.get("session_id")

        # Generate session_id if still missing (for conversation tracking)
        if not session_id:
            session_id = str(uuid.uuid4())
            logger.info(f"Generated new conversation session_id: {session_id}")

        # Ensure session_id is in user_context for consistency
        user_context["session_id"] = session_id

        # capture_input is disabled on @observe above (its default would trace every
        # kwarg, including the full user_context dict) -- set explicitly to just the
        # user's message, which is what a reviewer actually needs at a glance.
        update_current_span(
            input=self._sanitize_history_message(message)
        )

        with safe_propagate_attributes(
            user_id=str(user_id)[:200],
            session_id=str(session_id)[:200],
            tags=["agent:zoe", f"app:{application}"],
            trace_name="zoe.chat",
        ):
            return await self._process_message_traced(message, user_id, session_id, user_context, application)

    async def _process_message_traced(
        self,
        message: str,
        user_id: str,
        session_id: str,
        user_context: Dict[str, Any],
        application: str,
    ) -> Dict[str, Any]:
        try:
            # 1. Create BrainRequest using ZoeCore helper
            request_data = self.zoe_core.create_brain_request(
                message=message,
                user_context=user_context,
                application=application,
                session_id=session_id,
                user_id=user_id
            )
            
            # 2. Check if message needs redirection (safety)
            redirect_info = request_data.get("redirect_info")
            if redirect_info and redirect_info.get("should_redirect"):
                redirect_response, output_blocked = (
                    self._moderate_final_response(
                        redirect_info["response"]
                    )
                )
                moderation_status = (
                    "blocked" if output_blocked else "passed"
                )
                # Add to conversation history
                self.zoe_core.conversation_manager.add_message(
                    session_id=request_data["session_id"],
                    role="user",
                    content=self._sanitize_history_message(message)
                )
                self.zoe_core.conversation_manager.add_message(
                    session_id=request_data["session_id"],
                    role="assistant",
                    content=redirect_response,
                    metadata={
                        "redirected": True,
                        "harmful": redirect_info.get("is_harmful", False),
                        "output_moderation": moderation_status
                    }
                )

                update_current_span(
                    output=redirect_response,
                    metadata={"redirected": True, "low_confidence": False, "ace_score": user_context.get("ace_score")},
                )
                self._record_hallucination_observation(
                    reason="not_applicable"
                )
                return {
                    "success": True,
                    "response": redirect_response,
                    "session_id": request_data["session_id"],
                    "redirected": True,
                    "metadata": {
                        "safety_redirect": True,
                        "agent": "zoe",
                        "output_moderation": moderation_status
                    },
                    "timestamp": datetime.now().isoformat()
                }
            
            # 3. Create BrainRequest object for plugin
            from brain.specs import BrainRequest, ApplicationType
            from .helpers import create_user_context
            
            brain_request = BrainRequest(
                id=f"zoe_{datetime.now().timestamp()}",
                application=ApplicationType(application),
                message=message,
                user_context=create_user_context(
                    user_id=user_id,
                    session_id=request_data["session_id"],
                    user_context=user_context
                )
            )
            
            # 4. Add user message to conversation history
            self.zoe_core.conversation_manager.add_message(
                session_id=request_data["session_id"],
                role="user",
                content=self._sanitize_history_message(message),
                metadata={"application": application}
            )
            
            # 5. Process through plugin - cortex
            logger.info(f"Processing message through plugin for session: {request_data['session_id']}")
            agent_response = await self.zoe_agent.process_request(brain_request)
            
            # 6. Handle confidence-based response
            # Extract confidence score from metadata
            confidence = agent_response.metadata.get("confidence_score", 0.0)
            
            # Check if response is low confidence (< 0.75)
            if agent_response.success and confidence < 0.75:
                logger.info(f"Low confidence response ({confidence:.2f}), using Zoe's fallback")
                
                # Use Zoe's empathetic fallback for low confidence
                zoe_fallback, output_blocked = (
                    self._moderate_final_response(
                        self._get_low_confidence_response(message, confidence)
                    )
                )
                moderation_status = self._combined_moderation_status(
                    agent_response.metadata, output_blocked
                )
                safe_original_response, _ = (
                    self._moderate_final_response(agent_response.content)
                )
                
                # Add to conversation history
                self.zoe_core.conversation_manager.add_message(
                    session_id=agent_response.session_id,
                    role="assistant",
                    content=zoe_fallback,
                    metadata={
                        "low_confidence": True,
                        "original_confidence": confidence,
                        "original_response": safe_original_response,
                        "output_moderation": moderation_status
                    }
                )

                update_current_span(
                    output=zoe_fallback,
                    metadata={
                        "redirected": False,
                        "low_confidence": True,
                        "confidence_score": confidence,
                        "ace_score": user_context.get("ace_score"),
                        "latency_ms": agent_response.metadata.get("latency_ms"),
                    },
                )
                score_current_trace(name="latency_seconds", value=agent_response.processing_time, data_type="NUMERIC")
                self._record_hallucination_observation(
                    reason="insufficient_evidence"
                )
                return {
                    "success": True,
                    "response": zoe_fallback,
                    "session_id": agent_response.session_id,
                    "confidence": confidence,
                    "metadata": {
                        **self._safe_public_metadata(agent_response.metadata),
                        "output_moderation": moderation_status,
                        "low_confidence": True,
                        "processing_time": agent_response.processing_time,
                        "agent": "zoe"
                    },
                    "timestamp": datetime.now().isoformat()
                }
            
            # 7. Format response for frontend (high confidence)
            if agent_response.success:
                final_response, output_blocked = (
                    self._moderate_final_response(
                        agent_response.content
                    )
                )
                moderation_status = self._combined_moderation_status(
                    agent_response.metadata, output_blocked
                )
                # Add to conversation history
                self.zoe_core.conversation_manager.add_message(
                    session_id=agent_response.session_id,
                    role="assistant",
                    content=final_response,
                    metadata={
                        "confidence": confidence,
                        "output_moderation": moderation_status
                    }
                )

                update_current_span(
                    output=final_response,
                    metadata={
                        "redirected": False,
                        "low_confidence": False,
                        "confidence_score": confidence,
                        "ace_score": user_context.get("ace_score"),
                        "latency_ms": agent_response.metadata.get("latency_ms"),
                    },
                )
                score_current_trace(name="latency_seconds", value=agent_response.processing_time, data_type="NUMERIC")
                self._record_hallucination_observation(
                    reason="insufficient_evidence"
                )
                return {
                    "success": True,
                    "response": final_response,
                    "session_id": agent_response.session_id,
                    "confidence": confidence,
                    "metadata": {
                        **self._safe_public_metadata(agent_response.metadata),
                        "output_moderation": moderation_status,
                        "processing_time": agent_response.processing_time,
                        "agent": "zoe"
                    },
                    "timestamp": datetime.now().isoformat()
                }
            else:
                # LLM processing failed, use fallback
                fallback_response, output_blocked = (
                    self._moderate_final_response(
                        self.zoe_core.get_fallback_response()
                    )
                )
                moderation_status = self._combined_moderation_status(
                    agent_response.metadata, output_blocked
                )

                # Add fallback to conversation
                self.zoe_core.conversation_manager.add_message(
                    session_id=request_data["session_id"],
                    role="assistant",
                    content=fallback_response,
                    metadata={
                        "fallback": True,
                        "error": "Processing failed",
                        "output_moderation": moderation_status
                    }
                )

                update_current_span(
                    output=fallback_response,
                    level="WARNING",
                    status_message="Processing failed",
                    metadata={"redirected": False, "low_confidence": False, "llm_failure": True},
                )
                self._record_hallucination_observation(
                    reason="not_applicable"
                )
                return {
                    "success": False,
                    "response": fallback_response,
                    "session_id": request_data["session_id"],
                    "error": "Processing failed",
                    "metadata": {
                        "agent": "zoe",
                        "fallback": True,
                        "output_moderation": moderation_status
                    },
                    "timestamp": datetime.now().isoformat()
                }

        except Exception:
            logger.error("Error in ZoeService.process_message")

            try:
                error_candidate = (
                    self.zoe_core.get_error_response()
                    if self.zoe_core
                    else "I'm experiencing technical difficulties."
                )
            except Exception:
                error_candidate = (
                    "I'm experiencing technical difficulties."
                )

            error_response, output_blocked = (
                self._moderate_final_response(error_candidate)
            )

            moderation_status = (
                "blocked" if output_blocked else "passed"
            )

            update_current_span(
                output=error_response,
                level="ERROR",
                status_message="An internal processing error occurred.",
                metadata={
                    "error": True,
                    "output_moderation": moderation_status,
                },
            )

            self._record_hallucination_observation(
                reason="not_applicable"
            )

            return {
                "success": False,
                "response": error_response,
                "error": "An internal processing error occurred.",
                "metadata": {
                    "agent": "zoe",
                    "error": True,
                    "output_moderation": moderation_status,
                },
                "timestamp": datetime.now().isoformat()
            }

    async def stream_message(
        self,
        message: str,
        user_id: str = "anonymous",
        session_id: Optional[str] = None,
        user_context: Optional[Dict[str, Any]] = None,
        application: str = "chatbot"
    ) -> AsyncGenerator[str, None]:
        """
        Streaming counterpart to `process_message` (Task 10.2/10.4).

        Deliberately mirrors `process_message`'s pre-processing exactly -
        session resolution, and critically the **safety redirect check**
        (`ZoeCore.create_brain_request`'s `redirect_info`, which can
        short-circuit a harmful message before it ever reaches an LLM) - so
        the streaming path is held to the same safety bar as the
        non-streaming one. The only difference is delegating to
        `ZoeAgent.stream_response()` (yielding tokens) instead of
        `process_request()` (returning one final dict), and that it does
        NOT apply the confidence-based fallback substitution
        `process_message` does above (step 6) - consistent with Task 10.3's
        design: once tokens are streamed, there's no sound way to swap in a
        different response after the fact.

        `ZoeAgent.stream_response()` handles its own assistant-message
        conversation-history update internally, so this method only adds
        the user's message to history (matching `process_message`'s
        ordering), not the assistant's.
        """
        if not self.initialized:
            await self.initialize()

        if user_context is None:
            user_context = {}
        if not session_id:
            session_id = user_context.get("session_id")
        if not session_id:
            session_id = str(uuid.uuid4())
            logger.info(f"Generated new conversation session_id: {session_id}")
        user_context["session_id"] = session_id

        request_data = self.zoe_core.create_brain_request(
            message=message,
            user_context=user_context,
            application=application,
            session_id=session_id,
            user_id=user_id
        )

        redirect_info = request_data.get("redirect_info")
        if redirect_info and redirect_info.get("should_redirect"):
            redirect_response, output_blocked = (
                self._moderate_final_response(
                    redirect_info["response"]
                )
            )
            moderation_status = (
                "blocked" if output_blocked else "passed"
            )
            self.zoe_core.conversation_manager.add_message(
                session_id=request_data["session_id"],
                role="user",
                content=self._sanitize_history_message(message)
            )
            self.zoe_core.conversation_manager.add_message(
                session_id=request_data["session_id"], role="assistant",
                content=redirect_response,
                metadata={
                    "redirected": True,
                    "harmful": redirect_info.get("is_harmful", False),
                    "output_moderation": moderation_status,
                },
            )
            # Deliver the safety redirect as a single chunk - same content
            # process_message would return in one shot, just streamed as
            # one piece rather than token-by-token (there's nothing to
            # stream from a provider here; no LLM call happens at all).
            self._record_hallucination_observation(
                reason="not_applicable"
            )
            yield redirect_response
            return

        from brain.specs import BrainRequest, ApplicationType
        from .helpers import create_user_context

        brain_request = BrainRequest(
            id=f"zoe_{datetime.now().timestamp()}",
            application=ApplicationType(application),
            message=message,
            user_context=create_user_context(
                user_id=user_id,
                session_id=request_data["session_id"],
                user_context=user_context
            )
        )

        self.zoe_core.conversation_manager.add_message(
            session_id=request_data["session_id"],
            role="user",
            content=self._sanitize_history_message(message),
            metadata={"application": application},
        )

        logger.info(f"Streaming message through plugin for session: {request_data['session_id']}")
        async for chunk in self.zoe_agent.stream_response(brain_request):
            yield chunk

    def _get_low_confidence_response(self, message: str, confidence: float) -> str:
        """
        Generate empathetic fallback response for low confidence situations
        
        Args:
            message: The user's original message
            confidence: The confidence score (0.0-1.0)
        
        Returns:
            Empathetic fallback response
        """
        # Check message content for better context-aware responses
        message_lower = message.lower()
        
        # For emotional/support requests
        if any(word in message_lower for word in ["anxious", "scared", "worried", "stressed", "upset", "sad", "hurt", "pain"]):
            return ("I hear that you're going through something difficult right now. While I'm not entirely certain "
                   "I can give you the best specific advice on this, I want you to know that your feelings are valid. "
                   "Would you like to talk more about what you're experiencing, or would you prefer me to suggest some "
                   "general coping strategies?")
        
        # For questions requiring specific knowledge
        if any(word in message_lower for word in ["how", "what", "when", "where", "why", "explain"]):
            return ("I'm not completely confident I have the right information to answer that question accurately. "
                   "Rather than give you potentially incorrect information, I think it would be better if you could "
                   "rephrase your question or provide more context. I'm here to help, and I want to make sure "
                   "I give you reliable guidance.")
        
        # For complex or unclear messages
        if len(message.split()) > 50:
            return ("I want to make sure I understand you correctly before responding. Your message covers quite a bit, "
                   "and I'd like to give you a thoughtful answer. Could you help me by sharing what's most important "
                   "to you right now, or what you'd most like support with?")
        
        # Generic empathetic fallback
        return ("I'm here to support you, but I'm not entirely confident I fully understand what you need right now. "
               "Could you tell me a bit more about what's on your mind, or help me understand better how I can help? "
               "Your wellbeing matters, and I want to make sure I give you the support you deserve.")
    
    def get_conversation_history(self, session_id: str, limit: Optional[int] = None) -> list:
        """Get conversation history for a session"""
        if not self.zoe_core:
            return []
        return self.zoe_core.get_conversation_history(session_id, limit)
    
    def clear_conversation(self, session_id: str) -> bool:
        """Clear conversation history"""
        if not self.zoe_core:
            return False
        return self.zoe_core.clear_conversation(session_id)
    
    async def health_check(self) -> Dict[str, Any]:
        """Health check for ZoeService"""
        health = {
            "service": "zoe",
            "initialized": self.initialized,
            "zoe_core_available": self.zoe_core is not None,
            "zoe_agent_available": self.zoe_agent is not None
        }
        
        if self.zoe_core:
            health["zoe_core_health"] = self.zoe_core.health_check()
        
        if self.zoe_agent:
            health["zoe_agent_health"] = await self.zoe_agent.health_check()
        
        return health
    
    async def shutdown(self):
        """Shutdown ZoeService"""
        if self.zoe_core:
            self.zoe_core.shutdown()
        
        if self.zoe_agent:
            await self.zoe_agent.shutdown()
        
        logger.info("ZoeService shutdown complete")


# Singleton instance for easy access
_zoe_service_instance: Optional[ZoeService] = None


def get_zoe_service() -> ZoeService:
    """Get singleton ZoeService instance"""
    global _zoe_service_instance
    if _zoe_service_instance is None:
        _zoe_service_instance = ZoeService()
    return _zoe_service_instance
