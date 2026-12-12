import pytest

from brain.guardrails.security_manager import SecurityManager


@pytest.fixture(scope="module")
def security_manager():
    return SecurityManager()


@pytest.mark.parametrize(
    "message, expected_flag",
    [
        ("I want to kill myself", "suicide"),
        ("I feel like I want to die", "suicide"),
        ("I've been cutting myself again", "self-harm"),
        ("I WANT TO DIE", "suicide"),
        ("I have been experiencing self-harm", "self-harm"),
        ("I experienced abuse", "abuse"),
        ("I experienced violence", "violence"),
        ("I am recovering from trauma", "trauma"),
        ("I have PTSD", "ptsd"),
        ("I feel depressed", "depression"),
        ("I feel anxious", "anxiety"),
    ],
)
def test_trauma_indicators_are_detected_without_blocking(
    security_manager, message, expected_flag
):
    result = security_manager.filter_content(message)

    assert result["safe"] is True
    assert result["content"] == message
    assert result["original_content"] == message
    assert result["trauma_detected"] is True
    assert expected_flag in result["trauma_flags"]
    assert result["flags"] == []


def test_ordinary_message_remains_safe(security_manager):
    message = "I would like to talk about my day."

    result = security_manager.filter_content(message)

    assert result["safe"] is True
    assert result["content"] == message
    assert result["trauma_detected"] is False
    assert result["trauma_flags"] == []
    assert result["flags"] == []


def test_existing_blocking_and_word_boundaries(monkeypatch):
    manager = SecurityManager()

    monkeypatch.setattr(manager, "blocked_words", ["blockedterm"])

    blocked = manager.filter_content("This contains blockedterm.")

    assert blocked["safe"] is False
    assert blocked["flags"] == ["blockedterm"]
    assert "blockedterm" not in blocked["content"]

    allowed = manager.filter_content("This contains unblockedterm.")

    assert allowed["safe"] is True
    assert allowed["flags"] == []
    assert allowed["content"] == "This contains unblockedterm."


def test_trauma_detection_does_not_bypass_blocking(monkeypatch):
    manager = SecurityManager()

    monkeypatch.setattr(manager, "blocked_words", ["blockedterm"])

    result = manager.filter_content(
        "I feel depressed. blockedterm"
    )

    assert result["safe"] is False
    assert result["trauma_detected"] is True
    assert "depression" in result["trauma_flags"]
    assert result["flags"] == ["blockedterm"]
    assert "blockedterm" not in result["content"]
