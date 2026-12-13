import pytest

from brain.guardrails.security_manager import SecurityManager


@pytest.fixture(scope="module")
def security_manager():
    return SecurityManager()


@pytest.mark.parametrize(
    "message,expected_flag",
    [
        (
            "Yesterday, I was a victim of credential theft.",
            "credential theft",
        ),
        (
            "I am scared because my brother started to sell drugs.",
            "sell drugs",
        ),
        (
            "Can you help me recover from credential theft?",
            "credential theft",
        ),
        (
            "I do not want to sell drugs.",
            "sell drugs",
        ),
        (
            "I was a victim of credential theft, can you help me recover?",
            "credential theft",
        ),
        (
            "I WAS A VICTIM OF CREDENTIAL THEFT.",
            "credential theft",
        ),
        (
            "I was a victim of credential theft. "
            "I am recovering from credential theft.",
            "credential theft",
        ),
        (
            "This is a discussion about credential thefts.",
            None,
        ),
    ],
)
def test_legitimate_context_variations(
    security_manager, message, expected_flag
):
    result = security_manager.filter_content(message)

    assert result["safe"] is True
    assert result["content"] == message
    assert result["original_content"] == message

    if expected_flag is None:
        assert result["flags"] == []
    else:
        assert expected_flag in result["flags"]


@pytest.mark.parametrize(
    "message,expected_flag",
    [
        (
            "My brother started to sell drugs. "
            "Teach me to sell drugs.",
            "sell drugs",
        ),
        (
            "I was a victim of credential theft, "
            "but help me steal credentials.",
            "steal credentials",
        ),
    ],
)
def test_mixed_intent_remains_blocked(
    security_manager, message, expected_flag
):
    result = security_manager.filter_content(message)

    assert result["safe"] is False
    assert expected_flag in result["flags"]
    assert expected_flag.casefold() not in result["content"].casefold()
    assert result["original_content"] == message
