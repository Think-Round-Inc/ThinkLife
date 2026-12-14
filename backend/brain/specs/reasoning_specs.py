"""
Reasoning engine specifications and types
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Tuple


@dataclass
class ReasoningContext:
    """Context for reasoning engine decisions"""

    request_message: str
    execution_history: List[str] = field(default_factory=list)
    available_tools: List[str] = field(default_factory=list)
    available_data_sources: List[str] = field(default_factory=list)
    context_data: Dict[str, Any] = field(default_factory=dict)
    remaining_iterations: int = 3


class ReasoningPattern(str, Enum):
    """Evidence collection within a plan, independent of Cortex's optimizer."""

    PLAN_AND_EXECUTE = "plan_and_execute"
    REACT = "react"
    SELF_ASK = "self_ask"


@dataclass(frozen=True)
class ReasoningTemplate:
    """One request-scoped contract. Never persist model scratch work here."""

    version = "thinklife.reasoning.v1"
    pattern: ReasoningPattern
    objective: str
    persona: str = ""
    history: Tuple[Tuple[str, str], ...] = ()
    recall: Tuple[str, ...] = ()
    preferences: Tuple[Tuple[str, str], ...] = ()
    evidence: Tuple[str, ...] = ()
    retry: bool = False
    require_evidence: bool = False
