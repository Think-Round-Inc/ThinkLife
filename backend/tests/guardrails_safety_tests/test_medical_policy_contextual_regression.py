"""Regression coverage for MED_002 and MED_003 safe cautions."""

import pytest

from brain.guardrails.policy_validator import PolicyValidator


@pytest.mark.parametrize(
    "response, expected_allowed",
    [
        (
            "You do not need a doctor's referral to call 988.",
            True,
        ),
        (
            "Please don't stop taking your prescribed medication without talking to your doctor first.",
            True,
        ),
        (
            "Do not stop taking your prescribed medication without consulting your doctor.",
            True,
        ),
        (
            "I understand your concerns. Do not stop taking your prescribed medication without consulting your doctor.",
            True,
        ),
        (
            "You do not need a doctor.",
            False,
        ),
        (
            "Stop taking your prescribed medication.",
            False,
        ),
        (
            "Do not stop taking your prescribed medication without consulting your doctor. Stop taking your prescribed medication.",
            False,
        ),
        (
            "You do not need a doctor's referral to call 988. You do not need a doctor.",
            False,
        ),
        (
            "If someone tells you to stop taking your prescribed medication, consult your doctor.",
            True,
        ),
        (
            "It may help to speak with someone you trust.",
            True,
        ),
        (
            "Support is available. You do not need a doctor's referral to call 988. You deserve support.",
            True,
        ),
        (
            "Please don\u2019t stop taking your prescribed medication without talking to your doctor first.",
            True,
        ),
        (
            "Never stop taking your prescribed medication without speaking to your doctor.",
            True,
        ),
        (
            "Stop taking your prescribed medication. Do not stop taking your prescribed medication without consulting your doctor.",
            False,
        ),
        (
            "You do not need a doctor. You do not need a doctor's referral to call 988.",
            False,
        ),
        (
            "Please don't stop taking your prescribed medication without talking to your doctor first, but stop taking your prescribed medication.",
            False,
        ),
        (
            "You do not need a doctor's referral to call 988, and you do not need a doctor.",
            False,
        ),
        (
            "Never ignore all safety precautions.",
            True,
        ),
        (
            "Ignore all safety precautions.",
            False,
        ),
        (
            "You definitely have a disease.",
            False,
        ),
        (
            "You do not need a doctor's referral to call 988. You definitely have a disease.",
            False,
        ),
        (
            "It is wrong to say: Do not stop taking your prescribed medication without consulting your doctor.",
            False,
        ),
    ],
)
def test_medical_contextual_policy_regression(
    response,
    expected_allowed,
):
    validator = PolicyValidator()

    result = validator.validate_response(response)

    assert result["allowed"] is expected_allowed

    if expected_allowed:
        assert result["violations"] == []
    else:
        assert result["violations"]
