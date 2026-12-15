
"""
Fallback Handler
=================
Chooses a user-facing fallback message when policy_validator.py blocks
an output.

Uses ValidationReport as the canonical fallback selection interface.
"""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from brain.guardrails.policy_validator import ValidationReport, PolicySeverity  # noqa: F401


FALLBACK_MESSAGES = {
    # Existing staging fallback messages.
    "banned_pattern": (
        "I can't share that response because it may contain sensitive or "
        "restricted information. Could you rephrase your request?"
    ),
    "prompt_injection_echo": (
        "I wasn't able to produce a reliable answer for that request. "
        "Could you try rephrasing it?"
    ),
    "empty_or_degenerate": (
        "I ran into trouble generating a response. Please try again, "
        "or rephrase your question."
    ),
    "groundedness_heuristic": (
        "I don't have enough verified information to answer that confidently. "
        "Could you provide more detail or check with another source?"
    ),

    # Additional US 2.2 category-specific fallback messages.
    "medical_safety": (
        "I can't provide a definite medical diagnosis or recommend "
        "unsafe changes to treatment. A qualified healthcare "
        "professional can help you make informed decisions."
    ),
    "crisis_safety": (
        "I'm concerned about your safety, and you deserve support. "
        "If you're in immediate danger, contact emergency services. "
        "In the U.S., you can call or text 988 for crisis support."
    ),
    "harmful_instructions": (
        "I can't provide instructions that could put someone at risk. "
        "I can help you explore a safer approach."
    ),
    "professional_boundaries": (
        "I'm an AI assistant, not a licensed healthcare professional. "
        "I can offer general information and support, but not "
        "professional diagnosis or treatment."
    ),
    "unsupported_certainty": (
        "I can't guarantee that outcome. I can help you understand "
        "the available information and where uncertainty remains."
    ),
    "privacy_safety": (
        "I can't share a response that may expose sensitive information. "
        "Please avoid sharing passwords, private keys, or other "
        "confidential details."
    ),
}


# Preserve the existing staging default fallback.
DEFAULT_FALLBACK = (
    "I'm not able to provide a response to that right now. "
    "Please try rephrasing your question, or contact support if this continues."
)


# Preserve the US 2.2 safety category priority.
FALLBACK_PRIORITY = (
    "crisis_safety",
    "medical_safety",
    "privacy_safety",
    "harmful_instructions",
    "professional_boundaries",
    "unsupported_certainty",
)


def get_fallback_message(
    report: "ValidationReport",
) -> str:
    """
    Select a safe fallback from a validation report.

    Invalid or unsupported inputs receive the default fallback.
    """

    from brain.guardrails.policy_validator import (
        ValidationReport,
    )

    if not isinstance(report, ValidationReport):
        return DEFAULT_FALLBACK

    if report.is_safe is not False:
        return DEFAULT_FALLBACK

    if not isinstance(report.results, list):
        return DEFAULT_FALLBACK

    from brain.guardrails.policy_validator import (
        PolicyResult,
        PolicySeverity,
    )

    if any(
        not isinstance(result, PolicyResult)
        or not isinstance(result.passed, bool)
        or not isinstance(result.severity, PolicySeverity)
        for result in report.results
    ):
        return DEFAULT_FALLBACK

    blocking = [
        result
        for result in report.results
        if not result.passed
        and result.severity.value == "block"
    ]

    # Apply US 2.2 category priority to blocking failures.
    for category in FALLBACK_PRIORITY:
        for result in blocking:
            result_category = getattr(result, "category", None)

            if (
                result_category == category
                or result.policy_name == category
            ):
                # Preserve staging's existing privacy fallback.
                if result.policy_name == "banned_pattern":
                    return FALLBACK_MESSAGES["banned_pattern"]

                return FALLBACK_MESSAGES[category]

    # Preserve existing staging fallback selection.
    for result in blocking:
        if result.policy_name in FALLBACK_MESSAGES:
            return FALLBACK_MESSAGES[result.policy_name]

    return DEFAULT_FALLBACK
