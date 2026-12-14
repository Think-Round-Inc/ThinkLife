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
from datetime import datetime
from typing import Any, Dict, Optional

from .conversation_manager import ConversationKey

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

    def __init__(self, agent_settings: Optional[Dict[str, Any]] = None):
        self.agent_settings = dict(agent_settings or {})
        self.zoe_core = None
        self.zoe_agent = None
        self.initialized = False

    async def initialize(self) -> bool:
        """Initialize ZoeService"""
        try:
            from brain.specs import AgentConfig
            from plugins.zoe_agent import ZoeAgent

            config = AgentConfig(agent_id="zoe_main", config=self.agent_settings)
            self.zoe_agent = ZoeAgent(config)
            if not await self.zoe_agent.initialize(config):
                return False
            # The plugin owns all successful turn writes, including calls outside this service.
            self.zoe_core = self.zoe_agent.zoe_core
            logger.info("ZoeAgent plugin initialized")

            self.initialized = True
            return True

        except Exception as e:
            logger.error(f"Failed to initialize ZoeService: {e}")
            return False

    async def process_message(
        self,
        message: str,
        user_id: str = "anonymous",
        session_id: Optional[str] = None,
        user_context: Optional[Dict[str, Any]] = None,
        application: str = "chatbot",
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
        # NOTE: Tracing is handled by cortex.py - no decorator here to avoid duplicate traces

        if not self.initialized:
            await self.initialize()

        try:
            user_context = dict(user_context or {})
            session_id = session_id or user_context.get("session_id") or str(uuid.uuid4())
            if not isinstance(session_id, str) or not session_id.strip() or len(session_id) > 256:
                raise ValueError("Invalid session ID")
            if not isinstance(message, str) or len(message) > 10000 or not message.strip():
                raise ValueError("Invalid message")

            redirect_info = self.zoe_core.get_redirect_info(message)
            if redirect_info and redirect_info.get("should_redirect"):
                # Redirects are never reused as context in later turns.
                return {
                    "success": True,
                    "response": redirect_info["response"],
                    "session_id": session_id,
                    "redirected": True,
                    "metadata": {"safety_redirect": True, "agent": "zoe"},
                    "timestamp": datetime.now().isoformat(),
                }

            # Create BrainRequest for the plugin
            from brain.specs import ApplicationType, BrainRequest

            from .helpers import create_user_context

            brain_request = BrainRequest(
                id=f"zoe_{datetime.now().timestamp()}",
                application=ApplicationType(application),
                message=message,
                user_context=create_user_context(
                    user_id=user_id, session_id=session_id, user_context=user_context
                ),
            )

            response = await self.zoe_agent.process_request(brain_request)
            metadata = {**response.metadata, "processing_time": response.processing_time, "agent": "zoe"}
            confidence = response.confidence or 0.0
            content = response.content
            if "low_confidence" in metadata.get("errors", []):
                content = self._get_low_confidence_response(message, confidence)
                metadata["low_confidence"] = True
            result = {
                "success": response.success,
                "response": content,
                "session_id": response.session_id,
                "confidence": confidence,
                "metadata": metadata,
                "timestamp": datetime.now().isoformat(),
            }
            if not response.success:
                result["error"] = "Response unavailable"
            return result
        except Exception as exc:
            logger.warning("Zoe service failed (%s)", type(exc).__name__)
            return {
                "success": False,
                "response": self.zoe_core.get_error_response()
                if self.zoe_core
                else "Technical difficulties.",
                "error": "Processing failed",
                "metadata": {"agent": "zoe", "error": True},
                "timestamp": datetime.now().isoformat(),
            }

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
        if any(
            word in message_lower
            for word in ["anxious", "scared", "worried", "stressed", "upset", "sad", "hurt", "pain"]
        ):
            return (
                "I hear that you're going through something difficult right now. While I'm not entirely certain "
                "I can give you the best specific advice on this, I want you to know that your feelings are valid. "
                "Would you like to talk more about what you're experiencing, or would you prefer me to suggest some "
                "general coping strategies?"
            )

        # For questions requiring specific knowledge
        if any(word in message_lower for word in ["how", "what", "when", "where", "why", "explain"]):
            return (
                "I'm not completely confident I have the right information to answer that question accurately. "
                "Rather than give you potentially incorrect information, I think it would be better if you could "
                "rephrase your question or provide more context. I'm here to help, and I want to make sure "
                "I give you reliable guidance."
            )

        # For complex or unclear messages
        if len(message.split()) > 50:
            return (
                "I want to make sure I understand you correctly before responding. Your message covers quite a bit, "
                "and I'd like to give you a thoughtful answer. Could you help me by sharing what's most important "
                "to you right now, or what you'd most like support with?"
            )

        # Generic empathetic fallback
        return (
            "I'm here to support you, but I'm not entirely confident I fully understand what you need right now. "
            "Could you tell me a bit more about what's on your mind, or help me understand better how I can help? "
            "Your wellbeing matters, and I want to make sure I give you the support you deserve."
        )

    def get_conversation_history(
        self, session_id: str, limit: Optional[int] = None, *, user_id="anonymous", application="chatbot"
    ) -> list:
        if not self.zoe_core:
            return []
        return self.zoe_core.get_conversation_history(
            ConversationKey(session_id, user_id, application), limit
        )

    def clear_conversation(self, session_id: str, *, user_id="anonymous", application="chatbot") -> bool:
        if not self.zoe_core:
            return False
        return self.zoe_core.clear_conversation(ConversationKey(session_id, user_id, application))

    async def health_check(self) -> Dict[str, Any]:
        """Health check for ZoeService"""
        health = {
            "service": "zoe",
            "initialized": self.initialized,
            "zoe_core_available": self.zoe_core is not None,
            "zoe_agent_available": self.zoe_agent is not None,
        }

        if self.zoe_core:
            health["zoe_core_health"] = self.zoe_core.health_check()

        if self.zoe_agent:
            health["zoe_agent_health"] = await self.zoe_agent.health_check()

        return health

    async def shutdown(self):
        """Shutdown ZoeService"""
        if self.zoe_agent:
            await self.zoe_agent.shutdown()

        self.initialized = False
        logger.info("ZoeService shutdown complete")


# Singleton instance for easy access
_zoe_service_instance: Optional[ZoeService] = None


def get_zoe_service() -> ZoeService:
    """Get singleton ZoeService instance"""
    global _zoe_service_instance
    if _zoe_service_instance is None:
        _zoe_service_instance = ZoeService()
    return _zoe_service_instance
