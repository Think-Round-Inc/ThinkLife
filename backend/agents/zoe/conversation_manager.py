"""Process-local conversation storage shared by ZoeService and its plugin."""

import time
import uuid
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, NamedTuple, Optional, Union


class ConversationKey(NamedTuple):
    session_id: str
    user_id: str = "anonymous"
    application: str = "chatbot"


@dataclass
class ConversationMessage:
    id: str
    role: str
    content: str
    timestamp: datetime
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class _Conversation:
    last_used: float
    messages: List[ConversationMessage] = field(default_factory=list)


class ZoeConversationManager:
    """Bounded, session-scoped memory. A bare session ID selects the anonymous chatbot scope."""

    def __init__(self, max_sessions=256, idle_seconds=1800, clock=time.monotonic):
        if max_sessions < 1 or idle_seconds <= 0:
            raise ValueError("Conversation limits must be positive")
        self.max_sessions = max_sessions
        self.idle_seconds = idle_seconds
        self.clock = clock
        self.max_message_history = 50
        self.conversations = OrderedDict()

    @staticmethod
    def _key(session_id: Union[str, ConversationKey]) -> ConversationKey:
        return session_id if isinstance(session_id, ConversationKey) else ConversationKey(session_id)

    def _get(self, session_id, create=False):
        key = self._key(session_id)
        if not all(isinstance(value, str) and value.strip() for value in key):
            return None
        now = self.clock()
        while self.conversations:
            oldest = next(iter(self.conversations.values()))
            if now - oldest.last_used < self.idle_seconds:
                break
            self.conversations.popitem(last=False)
        conversation = self.conversations.get(key)
        if conversation is None and create:
            if len(self.conversations) >= self.max_sessions:
                self.conversations.popitem(last=False)
            conversation = self.conversations[key] = _Conversation(now)
        if conversation is not None:
            conversation.last_used = now
            self.conversations.move_to_end(key)
        return conversation

    def begin_turn(self, key):
        """A clear, expiry or eviction invalidates pending writes for the old conversation."""
        return self._get(key, create=True)

    def commit_turn(self, key, turn, question: str, answer: str) -> bool:
        if turn is None or self._get(key) is not turn:
            return False
        if not all(isinstance(text, str) and text.strip() for text in (question, answer)):
            return False
        # Build the complete pair before modifying shared state.
        pair = [
            ConversationMessage(str(uuid.uuid4()), role, text[:10000], datetime.now(), {})
            for role, text in (("user", question), ("assistant", answer))
        ]
        turn.messages.extend(pair)
        del turn.messages[: -self.max_message_history]
        return True

    def add_message(self, session_id, role: str, content: str, metadata=None) -> bool:
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            return False
        conversation = self._get(session_id, create=True)
        if conversation is None:
            return False
        message = ConversationMessage(
            str(uuid.uuid4()), role, content[:10000], datetime.now(), deepcopy(metadata or {})
        )
        conversation.messages.append(message)
        del conversation.messages[: -self.max_message_history]
        return True

    def get_conversation_history(self, session_id, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        conversation = self._get(session_id)
        if not conversation or (limit is not None and limit <= 0):
            return []
        messages = conversation.messages[-limit:] if limit else conversation.messages
        return [
            {
                "id": msg.id,
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.timestamp.isoformat(),
                "metadata": deepcopy(msg.metadata),
            }
            for msg in messages
        ]

    def clear_conversation(self, session_id) -> bool:
        return self.conversations.pop(self._key(session_id), None) is not None

    def get_context_for_ai(self, session_id) -> Dict[str, Any]:
        history = self.get_conversation_history(session_id)
        if not history:
            return {}
        return {
            "conversation_history": [
                {k: message[k] for k in ("role", "content", "timestamp")} for message in history[-10:]
            ],
            "session_id": self._key(session_id).session_id,
            "conversation_length": len(history),
        }
