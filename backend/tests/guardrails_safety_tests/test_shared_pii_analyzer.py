"""Regression coverage for process-wide PII analyzer reuse."""

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock, patch

import pytest

from brain.guardrails import pii_detector
from brain.guardrails.security_manager import SecurityManager


@pytest.fixture
def fresh_analyzer(monkeypatch):
    """Isolate shared analyzer state without affecting other tests."""
    monkeypatch.setattr(pii_detector, "_shared_analyzer", None)


def test_shared_analyzer_initialization_is_lazy(fresh_analyzer):
    managers = [SecurityManager() for _ in range(3)]

    assert all(manager.pii_detector is not None for manager in managers)
    assert pii_detector._shared_analyzer is None


def test_concurrent_security_managers_initialize_analyzer_once(
    fresh_analyzer,
):
    managers = [SecurityManager() for _ in range(4)]
    analyzer = Mock()
    barrier = Barrier(len(managers))

    def initialize(manager):
        barrier.wait(timeout=30)
        return manager.pii_detector._get_analyzer()

    with patch(
        "presidio_analyzer.AnalyzerEngine",
        return_value=analyzer,
    ) as constructor:
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(initialize, managers))

        constructor.assert_called_once_with()

    assert all(result is analyzer for result in results)
    assert pii_detector._shared_analyzer is analyzer
    assert SecurityManager().pii_detector._get_analyzer() is analyzer


def test_shared_analyzer_initialization_failure_fails_closed(
    fresh_analyzer,
):
    detector = SecurityManager().pii_detector

    with patch.dict(sys.modules, {"presidio_analyzer": None}):
        with pytest.raises(
            RuntimeError,
            match="Local PII detection failed",
        ):
            detector.redact("Contact me at private@example.com")

    assert pii_detector._shared_analyzer is None


def test_shared_analyzer_runtime_failure_fails_closed(
    fresh_analyzer,
):
    analyzer = Mock()
    analyzer.analyze.side_effect = RuntimeError(
        "Simulated internal analyzer failure"
    )

    with patch(
        "presidio_analyzer.AnalyzerEngine",
        return_value=analyzer,
    ):
        detector = SecurityManager().pii_detector

        with pytest.raises(
            RuntimeError,
            match="Local PII detection failed",
        ) as exc:
            detector.redact("Contact me at private@example.com")

    assert "Simulated internal analyzer failure" not in str(exc.value)
    assert "private@example.com" not in str(exc.value)


def test_shared_analyzer_recovers_after_temporary_failure(
    fresh_analyzer,
):
    analyzer = Mock()
    entity = Mock()
    entity.entity_type = "EMAIL_ADDRESS"
    entity.start = 0
    entity.end = len("private@example.com")
    entity.score = 1.0

    analyzer.analyze.side_effect = [
        RuntimeError("Temporary failure"),
        [entity],
    ]

    with patch(
        "presidio_analyzer.AnalyzerEngine",
        return_value=analyzer,
    ) as constructor:
        first = SecurityManager().pii_detector
        second = SecurityManager().pii_detector

        with pytest.raises(
            RuntimeError,
            match="Local PII detection failed",
        ):
            first.redact("private@example.com")

        result = second.redact("private@example.com")

        constructor.assert_called_once_with()

    assert result == "[REDACTED_EMAIL_ADDRESS]"
    assert first._get_analyzer() is second._get_analyzer()
