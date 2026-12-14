"""Bounded projection of previous turns into one generation request."""

import re
from itertools import chain
from typing import Any, Callable, Iterable

from ..specs import ReasoningPattern, ReasoningTemplate

RECENT_TURNS = 5
RECALL_LIMIT = 2
MESSAGE_CHARS = 1200
MAX_DOCUMENTS = 5
DOCUMENT_CHARS = 1200


def _field(item, name, default=None):
    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)


def _terms(text):
    # Bigrams also work for Chinese text without spaces.
    words = re.findall(r"[a-z0-9À-ɏ]{4,}|[\u3400-\u9fff]+", text.casefold())
    terms = set()
    for word in words:
        if "\u3400" <= word[0] <= "\u9fff" and len(word) > 1:
            terms.update(word[i : i + 2] for i in range(len(word) - 1))
        elif word not in {"this", "that", "what", "with", "have", "about", "would", "could", "please"}:
            terms.add(word)
    return terms


def _history(messages, objective, safe, recall_enabled):
    """Only adjacent, complete user/assistant pairs qualify as conversational memory."""
    pairs = []
    previous = None
    for item in messages[-50:]:
        role = _field(item, "role")
        content = _field(item, "content")
        if not isinstance(content, str) or not content.strip() or not safe(content):
            previous = None
            continue
        if role == "assistant" and previous:
            pairs.append((previous, content[:MESSAGE_CHARS]))
        previous = content[:MESSAGE_CHARS] if role == "user" else None

    recent = tuple(
        turn for user, reply in pairs[-RECENT_TURNS:] for turn in (("user", user), ("assistant", reply))
    )
    if not recall_enabled:
        return recent, ()
    # Recall what the user said, never a model's guesses about the user.
    wanted = _terms(objective)
    ranked = []
    seen = {user for user, _ in pairs[-RECENT_TURNS:]} | {objective}
    for index, (user, _) in reversed(list(enumerate(pairs[:-RECENT_TURNS]))):
        overlap = len(wanted & _terms(user))
        if overlap and user not in seen:
            ranked.append((overlap, index, user))
            seen.add(user)
    return recent, tuple(row[2] for row in sorted(ranked, reverse=True)[:RECALL_LIMIT])


def _preferences(request):
    prefs = _field(request.context, "user_preferences") or _field(request.user_context, "preferences")
    values = []
    language = _field(prefs, "language")
    if isinstance(language, str) and re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8}){0,2}", language):
        values.append(("language", language))
    style = _field(prefs, "communication_style")
    if style in ("formal", "casual", "empathetic"):
        values.append(("communication_style", style))
    return tuple(values)


def select_documents(documents: Iterable[Any], safe: Callable[[str], bool]):
    """Keep text only. Exclude provider metadata, credentials, raw results and errors."""
    selected = []
    for doc in documents:
        text = doc if isinstance(doc, str) else _field(doc, "content") or _field(doc, "page_content")
        if not isinstance(text, str) or not text.strip():
            continue
        text = text.strip()[:DOCUMENT_CHARS]
        if text not in selected and safe(text):
            selected.append(text)
        if len(selected) == MAX_DOCUMENTS:
            break
    return tuple(selected)


def build_template(request, specs, evidence, retry, safe):
    processing = specs.processing
    context = specs.agent_metadata.get("messages_context") or {}
    history = recall = preferences = ()
    enhanced = processing.enable_context_enhancement
    if processing.enable_conversation_memory:
        source = (
            context.get("conversation_history", _field(request.context, "conversation_history", [])) or []
        )
        history, recall = _history(source, request.message, safe, enhanced)
    if enhanced:
        preferences = _preferences(request)
        evidence = select_documents(chain(evidence, _field(request.context, "retrieved_docs") or ()), safe)
    return ReasoningTemplate(
        pattern=ReasoningPattern(processing.reasoning_pattern),
        objective=request.message,
        persona=context.get("system_prompt", ""),
        history=history,
        recall=recall,
        preferences=preferences,
        evidence=evidence if enhanced else (),
        retry=retry,
        require_evidence=processing.require_evidence,
    )
