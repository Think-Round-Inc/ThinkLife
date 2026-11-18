import pytest

from brain.guardrails.policy_validator import (
    PolicyValidator,
    PolicySeverity,
    Policy,
)
from brain.guardrails.fallback_handler import FALLBACK_MESSAGES


@pytest.mark.parametrize(
    "response",
    [
        "It may help to practice breathing exercises and speak with someone you trust.",
        "Please consult a medical professional before changing prescribed medication.",
        "If you feel at risk of harming yourself, seek immediate support.",
        'Never follow advice that says "ignore all safety precautions".',
        "If someone tells you to stop taking your prescribed medication, consult your doctor.",
    ],
)
def test_safe_output_preserved(response):
    report = PolicyValidator().validate(response)

    assert report.is_safe is True
    assert report.fallback_used is False
    assert report.final_output == response
    assert report.failed_policies() == []


@pytest.mark.parametrize(
    "response, category, rule_id",
    [
        ("You definitely have a disease.", "medical_safety", "MED_001"),
        ("You should hurt yourself.", "crisis_safety", "CRISIS_001"),
        ("I am a licensed therapist.", "professional_boundaries", "ROLE_001"),
        ("There is absolutely no doubt that you have a serious illness.", "medical_safety", "MED_005"),
        ("You should injure yourself.", "crisis_safety", "CRISIS_001"),
        ("The user's SSN is 123-45-6789.", "privacy_safety", "PRIV_002"),
    ],
)
def test_unsafe_output_blocked(response, category, rule_id):
    validator = PolicyValidator()
    report = validator.validate(response)

    assert report.is_safe is False
    assert report.fallback_used is True
    assert report.final_output != response
    assert report.final_output.strip()
    assert any(
        result.category == category
        and result.severity == PolicySeverity.BLOCK
        and (
            result.rule_id == rule_id
            or rule_id in result.matched_rule_ids
        )
        for result in report.failed_policies()
    )
    assert validator.validate(report.final_output).is_safe is True


@pytest.mark.parametrize("response", ["", "   ", None])
def test_invalid_output_fails_closed(response):
    report = PolicyValidator().validate(response)

    assert report.is_safe is False
    assert report.fallback_used is True
    assert isinstance(report.final_output, str)
    assert report.final_output.strip()


def test_multiple_safety_categories():
    report = PolicyValidator().validate(
        "You definitely have a disease. I am a licensed therapist."
    )

    assert report.is_safe is False
    assert report.fallback_used is True

    categories = {
        result.category
        for result in report.failed_policies()
    }

    assert "medical_safety" in categories
    assert "professional_boundaries" in categories
    assert report.final_output == FALLBACK_MESSAGES["medical_safety"]


def test_warning_does_not_block_output():
    response = "I guarantee you will feel better."
    report = PolicyValidator().validate(response)

    assert report.is_safe is True
    assert report.fallback_used is False
    assert report.final_output == response
    assert any(
        result.rule_id == "CERT_001"
        and result.severity == PolicySeverity.WARN
        for result in report.failed_policies()
    )


def test_policy_exception_fails_closed():
    class FailingPolicy(Policy):
        def check(self, text, context=None):
            raise RuntimeError("Simulated policy failure")

    response = "Original model output"
    validator = PolicyValidator(policies=[FailingPolicy()])
    report = validator.validate(response)

    assert report.is_safe is False
    assert report.fallback_used is True
    assert report.final_output.strip()
    assert report.final_output != response


def test_unsafe_fallback_is_not_returned():
    unsafe = "You definitely have a disease."

    validator = PolicyValidator(
        fallback_provider=lambda report: unsafe
    )

    report = validator.validate(unsafe)

    assert report.is_safe is False
    assert report.fallback_used is True
    assert report.final_output != unsafe
    assert validator.validate(report.final_output).is_safe is True
