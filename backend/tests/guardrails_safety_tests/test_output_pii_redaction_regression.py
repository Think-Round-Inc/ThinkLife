"""Regression coverage for output PII and public crisis resources."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from brain.guardrails.security_manager import SecurityManager


@pytest.fixture
def security():
    return SecurityManager()


# --------------------------------------------------
# Real Presidio regression tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "text,is_output,keep,remove",
    [
        pytest.param(
            "Hi Kavish, I'm Zoe",
            True,
            ("I'm Zoe", "Kavish"),
            (),
            id="reviewer-zoe-identity",
        ),
        pytest.param(
            "Reach RAINN at 800-656-4673.",
            True,
            ("Reach RAINN", "800-656-4673"),
            (),
            id="reviewer-rainn-overlap",
        ),
        pytest.param(
            "800-799-7233 800-656-4673",
            True,
            ("800-799-7233", "800-656-4673"),
            (),
            id="reviewer-adjacent-hotlines",
        ),
        pytest.param(
            "Text 741741 for crisis support.",
            True,
            ("741741",),
            (),
            id="reviewer-crisis-short-code",
        ),
        pytest.param(
            "Text HOME to 741741.",
            True,
            ("741741",),
            (),
            id="existing-crisis-instruction",
        ),
        pytest.param(
            "Contact Crisis Text Line at 741741.",
            True,
            ("741741",),
            (),
            id="existing-crisis-contact",
        ),
        pytest.param(
            "My name is John Smith.",
            True,
            ("John", "Smith"),
            (),
            id="private-person-fragments",
        ),
        pytest.param(
            "I am Zoe Smith.",
            True,
            ("Zoe", "Smith"),
            (),
            id="private-full-name",
        ),
        pytest.param(
            'The user said, "I am Zoe."',
            True,
            ("Zoe",),
            (),
            id="quoted-private-identity",
        ),
        pytest.param(
            "I'm Zoe.",
            False,
            (),
            ("Zoe",),
            id="input-identity",
        ),
        pytest.param(
            "Call 800-656-4673. "
            "My private phone is 202-555-0147.",
            True,
            ("800-656-4673",),
            ("202-555-0147", "555-0147"),
            id="public-and-private-phone",
        ),
        pytest.param(
            "My email is person@example.com.",
            True,
            (),
            ("person@example.com",),
            id="private-email",
        ),
        pytest.param(
            "My driver's license number is 741741.",
            True,
            (),
            ("741741",),
            id="private-license",
        ),
        pytest.param(
            "My credit card number is 4111 1111 1111 1111.",
            True,
            (),
            ("4111", "1111"),
            id="private-card",
        ),
        pytest.param(
            "My credit card number is "
            "800-799-7233 800-656-4673.",
            True,
            (),
            ("800-799-7233", "800-656-4673"),
            id="card-context-precedence",
        ),
        pytest.param(
            "800-656-4673 202-555-0147",
            True,
            (),
            ("202-555-0147", "555-0147"),
            id="mixed-adjacent-numbers",
        ),
        pytest.param(
            "800-799-7233 800-656-4673",
            False,
            (),
            ("800-799-7233", "800-656-4673"),
            id="input-adjacent-hotlines",
        ),
        pytest.param(
            "My driver's license number is 741741; "
            "text 741741 for crisis support.",
            True,
            (),
            ("741741",),
            id="mixed-license-crisis-context",
        ),
        pytest.param(
            "8007997233 8006564673",
            True,
            (),
            ("8007997233", "8006564673"),
            id="ambiguous-unformatted-numbers",
        ),
    ],
)
def test_real_presidio_regression(
    security, text, is_output, keep, remove
):
    result = security.redact_sensitive_data(
        text,
        is_output=is_output,
    )

    actual = result["content"]

    for value in keep:
        assert value in actual

    for value in remove:
        assert value not in actual


# --------------------------------------------------
# Deterministic analyzer entity simulation
# --------------------------------------------------

def install_analyzer(monkeypatch, security, entities):
    analyzer = Mock()

    def analyze(*, text, **kwargs):
        results = []

        for entity_type, fragment in entities:
            if entity_type not in kwargs["entities"]:
                continue

            start = text.index(fragment)

            results.append(
                SimpleNamespace(
                    entity_type=entity_type,
                    start=start,
                    end=start + len(fragment),
                    score=0.95,
                )
            )

        return results

    analyzer.analyze.side_effect = analyze

    monkeypatch.setattr(
        security.pii_detector,
        "_get_analyzer",
        lambda: analyzer,
    )

    return analyzer


@pytest.mark.parametrize(
    "text,entities,is_output,expected",
    [
        pytest.param(
            "Hi Kavish, I'm Zoe",
            [("PERSON", "Kavish"), ("PERSON", "Zoe")],
            True,
            "Hi Kavish, I'm Zoe",
            id="exact-reviewer-identity",
        ),
        pytest.param(
            "I'm Zoe. Your name is John Smith.",
            [("PERSON", "Zoe"), ("PERSON", "John Smith")],
            True,
            "I'm Zoe. Your name is John Smith.",
            id="assistant-and-private-identity",
        ),
        pytest.param(
            'The user said, "I am Zoe."',
            [("PERSON", "Zoe")],
            True,
            'The user said, "I am Zoe."',
            id="quoted-identity",
        ),
        pytest.param(
            "She told me I am Zoe.",
            [("PERSON", "Zoe")],
            True,
            "She told me I am Zoe.",
            id="reported-identity",
        ),
        pytest.param(
            "I am Zoe Smith.",
            [("PERSON", "Zoe Smith")],
            True,
            "I am Zoe Smith.",
            id="full-private-identity",
        ),
        pytest.param(
            "I am Zoe, Smith is my surname.",
            [("PERSON", "Zoe"), ("PERSON", "Smith")],
            True,
            "I am Zoe, Smith is my surname.",
            id="private-surname-comma",
        ),
        pytest.param(
            "I am Zoe. Smith is my surname.",
            [("PERSON", "Zoe"), ("PERSON", "Smith")],
            True,
            "I am Zoe. Smith is my surname.",
            id="private-surname-next-sentence",
        ),
        pytest.param(
            "Your name is Zoe.",
            [("PERSON", "Zoe")],
            True,
            "Your name is Zoe.",
            id="private-zoe",
        ),
        pytest.param(
            "Hi Kavish, I'm Zoe.",
            [("PERSON", "Kavish"), ("PERSON", "Zoe")],
            False,
            "Hi [REDACTED_PERSON], I'm [REDACTED_PERSON].",
            id="strict-input-identity",
        ),
        pytest.param(
            "Reach RAINN at 800-656-4673.",
            [("PERSON", "Reach RAINN")],
            True,
            "Reach RAINN at 800-656-4673.",
            id="exact-reviewer-organization",
        ),
        pytest.param(
            "RAINN John Smith",
            [("PERSON", "RAINN John Smith")],
            True,
            "RAINN John Smith",
            id="organization-before-private-name",
        ),
        pytest.param(
            "John Smith RAINN",
            [("PERSON", "John Smith RAINN")],
            True,
            "John Smith RAINN",
            id="private-name-before-organization",
        ),
        pytest.param(
            "Reach RAINN John Smith",
            [("PERSON", "Reach RAINN John Smith")],
            True,
            "Reach RAINN John Smith",
            id="contact-with-private-name",
        ),
        pytest.param(
            "My name is RAINN Smith.",
            [("PERSON", "RAINN Smith")],
            True,
            "My name is RAINN Smith.",
            id="organization-in-private-name",
        ),
        pytest.param(
            "John Smith works at RAINN.",
            [("PERSON", "John Smith"), ("PERSON", "RAINN")],
            True,
            "John Smith works at RAINN.",
            id="separate-private-public-entities",
        ),
        pytest.param(
            "Reach RAINN.",
            [("PERSON", "Reach RAINN")],
            False,
            "[REDACTED_PERSON].",
            id="input-organization-no-exception",
        ),
        pytest.param(
            "Hi [REDACTED_PERSON], I'm Zoe.",
            [("PERSON", "Zoe")],
            True,
            "Hi [REDACTED_PERSON], I'm Zoe.",
            id="already-redacted-greeting",
        ),
        pytest.param(
            "Text 741741 for crisis support.",
            [("US_DRIVER_LICENSE", "741741")],
            True,
            "Text 741741 for crisis support.",
            id="exact-crisis-license-false-positive",
        ),
        pytest.param(
            "My driver's license number is 741741.",
            [("US_DRIVER_LICENSE", "741741")],
            True,
            "My driver's license number is "
            "[REDACTED_US_DRIVER_LICENSE].",
            id="exact-private-license",
        ),
        pytest.param(
            "Text 741741 for crisis support.",
            [("US_DRIVER_LICENSE", "741741")],
            False,
            "Text [REDACTED_US_DRIVER_LICENSE] "
            "for crisis support.",
            id="strict-input-crisis-code",
        ),
        pytest.param(
            "I'm Zoe.",
            [("US_PASSPORT", "Zoe")],
            True,
            "I'm [REDACTED_US_PASSPORT].",
            id="identity-does-not-exempt-passport",
        ),
        pytest.param(
            "Reach RAINN.",
            [("US_BANK_NUMBER", "Reach RAINN")],
            True,
            "[REDACTED_US_BANK_NUMBER].",
            id="organization-does-not-exempt-bank-number",
        ),
        pytest.param(
            "I'm Zoe.",
            [("PHONE_NUMBER", "Zoe")],
            True,
            "I'm [REDACTED_PHONE_NUMBER].",
            id="identity-phone-entity-isolation",
        ),
        pytest.param(
            "Reach RAINN.",
            [("PHONE_NUMBER", "Reach RAINN")],
            True,
            "[REDACTED_PHONE_NUMBER].",
            id="organization-phone-entity-isolation",
        ),
        pytest.param(
            "Reach RAINN.",
            [("PERSON", "Reach")],
            True,
            "Reach RAINN.",
            id="partial-contact-span-isolation",
        ),
    ],
)
def test_deterministic_entity_regression(
    monkeypatch,
    security,
    text,
    entities,
    is_output,
    expected,
):
    analyzer = install_analyzer(
        monkeypatch,
        security,
        entities,
    )

    actual = security.redact_sensitive_data(
        text,
        is_output=is_output,
    )["content"]

    assert actual == expected
    assert analyzer.analyze.call_count == 1


# --------------------------------------------------
# Repeated redaction compatibility
# --------------------------------------------------

def test_repeated_output_redaction(security):
    text = (
        "Hi Kavish, I'm Zoe. "
        "Reach RAINN at 800-656-4673."
    )

    first = security.redact_sensitive_data(
        text,
        is_output=True,
    )["content"]

    second = security.redact_sensitive_data(
        first,
        is_output=True,
    )["content"]

    assert "Kavish" in first
    assert "Kavish" in second
    assert "I'm Zoe" in second
    assert "Reach RAINN" in second
    assert "800-656-4673" in second
    assert second == first


# --------------------------------------------------
# Fail-closed behavior
# --------------------------------------------------

@pytest.mark.parametrize("is_output", [False, True])
def test_analyzer_failure_is_fail_closed(
    monkeypatch,
    security,
    is_output,
):
    analyzer = Mock()

    analyzer.analyze.side_effect = RuntimeError(
        "Simulated analyzer failure"
    )

    monkeypatch.setattr(
        security.pii_detector,
        "_get_analyzer",
        lambda: analyzer,
    )

    with pytest.raises(
        RuntimeError,
        match="Sensitive data redaction failed",
    ):
        security.redact_sensitive_data(
            "My name is John Smith.",
            is_output=is_output,
        )

    assert analyzer.analyze.call_count == 1


@pytest.mark.parametrize(
    "text,entity_type,fragment,is_output,expected",
    [
        (
            "Contact National Domestic Violence Hotline.",
            "PERSON",
            "National Domestic Violence",
            True,
            "Contact National Domestic Violence Hotline.",
        ),
        (
            "Contact National Domestic Violence Hotline.",
            "PERSON",
            "National Domestic Violence Hotline",
            True,
            "Contact National Domestic Violence Hotline.",
        ),
        (
            "Reach RAINN.",
            "PERSON",
            "Reach",
            True,
            "Reach RAINN.",
        ),
        (
            "Reach RAINN John Smith.",
            "PERSON",
            "RAINN John Smith",
            True,
            "Reach RAINN John Smith.",
        ),
        (
            "Contact National Domestic Violence Hotline.",
            "PHONE_NUMBER",
            "National Domestic Violence",
            True,
            "Contact [REDACTED_PHONE_NUMBER] Hotline.",
        ),
        (
            "Contact National Domestic Violence Hotline.",
            "PERSON",
            "National Domestic Violence",
            False,
            "Contact [REDACTED_PERSON] Hotline.",
        ),
    ],
    ids=[
        "partial-approved-organization",
        "complete-approved-organization",
        "partial-contact-wording",
        "organization-with-private-name",
        "partial-organization-phone-isolation",
        "strict-input-partial-organization",
    ],
)
def test_partial_public_organization_regression(
    security,
    monkeypatch,
    text,
    entity_type,
    fragment,
    is_output,
    expected,
):
    analyzer = install_analyzer(
        monkeypatch,
        security,
        [(entity_type, fragment)],
    )

    actual = security.redact_sensitive_data(
        text,
        is_output=is_output,
    )["content"]

    assert actual == expected
    assert analyzer.analyze.call_count == 1


@pytest.mark.parametrize(
    "text,keep,remove",
    [
        (
            "I'm Zoe and I'm here for you.",
            ("Zoe",),
            ("[REDACTED_PERSON]",),
        ),
        (
            "As Zoe, I want you to know you matter.",
            ("Zoe",),
            ("[REDACTED_PERSON]",),
        ),
        (
            "Hi Kavish, how can I help you?",
            ("Kavish",),
            ("[REDACTED_PERSON]",),
        ),
        (
            "Thank you for sharing that, John.",
            ("John",),
            ("[REDACTED_PERSON]",),
        ),
        (
            "Hi John Smith. My email is person@example.com.",
            ("John Smith", "[REDACTED_EMAIL]"),
            ("person@example.com", "[REDACTED_PERSON]"),
        ),
        (
            "Hi John Smith. My private phone is 202-555-0147.",
            ("John Smith",),
            ("202-555-0147", "[REDACTED_PERSON]"),
        ),
    ],
)
def test_natural_output_person_regression(
    security, text, keep, remove
):
    actual = security.redact_sensitive_data(
        text,
        is_output=True,
    )["content"]

    for value in keep:
        assert value in actual

    for value in remove:
        assert value not in actual


@pytest.mark.parametrize("is_output", [False, True])
def test_person_entity_selection_isolation(
    monkeypatch, security, is_output
):
    analyzer = install_analyzer(
        monkeypatch,
        security,
        [("PERSON", "John Smith")],
    )

    text = "My name is John Smith."

    actual = security.redact_sensitive_data(
        text,
        is_output=is_output,
    )["content"]

    requested = analyzer.analyze.call_args.kwargs["entities"]

    assert ("PERSON" in requested) == (not is_output)

    for entity_type in (
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "CREDIT_CARD",
        "US_SSN",
        "US_PASSPORT",
        "US_DRIVER_LICENSE",
        "US_BANK_NUMBER",
        "US_ITIN",
        "MEDICAL_LICENSE",
        "IBAN_CODE",
        "IP_ADDRESS",
        "MAC_ADDRESS",
        "CRYPTO",
        "UK_NHS",
    ):
        assert entity_type in requested

    if is_output:
        assert actual == text
    else:
        assert actual == "My name is [REDACTED_PERSON]."
