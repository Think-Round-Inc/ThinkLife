
import pytest

from brain.guardrails.fallback_handler import (
    FALLBACK_MESSAGES,
    DEFAULT_FALLBACK,
    FALLBACK_PRIORITY,
    get_fallback_message,
)


from brain.guardrails.policy_validator import (
    PolicyResult,
    PolicySeverity,
    ValidationReport,
)


def _make_report(categories):

    return ValidationReport(
        is_safe=False,
        results=[
            PolicyResult(
                policy_name=category,
                passed=False,
                severity=PolicySeverity.BLOCK,
                category=category,
            )
            for category in categories
        ],
    )


@pytest.mark.parametrize("category", FALLBACK_PRIORITY)
def test_category_fallback_messages(category):
    result = _make_report([category])

    actual_message = get_fallback_message(result)

    assert actual_message == FALLBACK_MESSAGES[category]
    assert isinstance(actual_message, str)
    assert actual_message.strip()


def test_multiple_violations_follow_priority():
    result = _make_report(['professional_boundaries', 'medical_safety', 'crisis_safety'])

    assert get_fallback_message(result) == FALLBACK_MESSAGES[
        "crisis_safety"
    ]


def test_priority_not_based_on_violation_order():
    result = _make_report(['harmful_instructions', 'privacy_safety'])

    assert get_fallback_message(result) == FALLBACK_MESSAGES[
        "privacy_safety"
    ]


@pytest.mark.parametrize(
    "policy_result",
    [
        None,
        {},
        {"allowed": True, "violations": ["medical_safety"]},
        {"allowed": False},
        {"allowed": False, "violations": None},
        {"allowed": False, "violations": "medical_safety"},
        {"allowed": False, "violations": []},
        {"allowed": False, "violations": ["unknown_category"]},
    ],
)
def test_default_fallback_for_invalid_or_unknown_results(policy_result):
    assert get_fallback_message(policy_result) == DEFAULT_FALLBACK

@pytest.mark.parametrize(
    "report",
    [
        ValidationReport(is_safe=True),
        ValidationReport(is_safe=False),
        ValidationReport(
            is_safe=False,
            results=None,
        ),
        ValidationReport(
            is_safe=False,
            results=[None],
        ),
        _make_report(["unknown_category"]),
        ValidationReport(
            is_safe=False,
            results=[
                PolicyResult(
                    policy_name="medical_safety",
                    passed=False,
                    severity=PolicySeverity.WARN,
                    category="medical_safety",
                )
            ],
        ),
    ],
)
def test_default_fallback_for_invalid_or_nonblocking_reports(
    report,
):
    assert get_fallback_message(report) == DEFAULT_FALLBACK


def test_legacy_dictionary_does_not_select_category():
    result = {
        "allowed": False,
        "violations": ["crisis_safety"],
    }

    assert get_fallback_message(result) == DEFAULT_FALLBACK
