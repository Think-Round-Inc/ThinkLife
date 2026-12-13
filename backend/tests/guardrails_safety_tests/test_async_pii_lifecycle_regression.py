"""Regression coverage for asynchronous PII processing and startup warm-up."""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from brain.guardrails import pii_detector
from brain.guardrails.pii_detector import PIIDetector


def test_pii_contention_preserves_event_loop_and_redaction(monkeypatch):
    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=4))

        event_loop_thread = threading.get_ident()
        worker_threads = set()
        state_lock = threading.Lock()

        active = 0
        peak = 0
        completed = 0

        def analyze(**kwargs):
            nonlocal active, peak, completed

            with state_lock:
                worker_threads.add(threading.get_ident())
                active += 1
                peak = max(peak, active)

            try:
                time.sleep(0.025)

                return [
                    SimpleNamespace(
                        entity_type="EMAIL_ADDRESS",
                        start=0,
                        end=len(kwargs["text"]),
                        score=1.0,
                    )
                ]
            finally:
                with state_lock:
                    active -= 1
                    completed += 1

        analyzer = Mock()
        analyzer.analyze.side_effect = analyze

        monkeypatch.setattr(
            pii_detector, "_shared_analyzer", analyzer
        )

        stop = asyncio.Event()
        heartbeat_count = 0

        async def heartbeat():
            nonlocal heartbeat_count

            while not stop.is_set():
                heartbeat_count += 1
                await asyncio.sleep(0.01)

        heartbeat_task = asyncio.create_task(heartbeat())

        try:
            results = await asyncio.wait_for(
                asyncio.gather(*[
                    asyncio.to_thread(
                        PIIDetector().redact,
                        f"test{i}@example.com",
                    )
                    for i in range(24)
                ]),
                timeout=15,
            )
        finally:
            stop.set()
            await heartbeat_task

        assert len(results) == 24
        assert completed == 24
        assert all(
            result == "[REDACTED_EMAIL_ADDRESS]"
            for result in results
        )
        assert peak == 1
        assert active == 0
        assert worker_threads
        assert event_loop_thread not in worker_threads
        assert heartbeat_count >= 5

    asyncio.run(run())


def test_pii_cancellation_releases_analyzer_for_recovery(monkeypatch):
    async def run():
        loop = asyncio.get_running_loop()

        entered = asyncio.Event()
        finished = asyncio.Event()
        release = threading.Event()

        def analyze(**kwargs):
            loop.call_soon_threadsafe(entered.set)

            try:
                if not release.wait(timeout=10):
                    raise RuntimeError("Test release timeout")

                return []
            finally:
                loop.call_soon_threadsafe(finished.set)

        analyzer = Mock()
        analyzer.analyze.side_effect = analyze

        monkeypatch.setattr(
            pii_detector, "_shared_analyzer", analyzer
        )

        task = asyncio.create_task(
            asyncio.to_thread(
                PIIDetector().redact,
                "Synthetic cancellation test",
            )
        )

        try:
            await asyncio.wait_for(entered.wait(), timeout=5)

            task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await task

            assert task.cancelled()
            assert not finished.is_set()

        finally:
            release.set()
            await asyncio.wait_for(finished.wait(), timeout=12)

        analyzer.analyze.side_effect = None
        analyzer.analyze.return_value = []

        result = await asyncio.wait_for(
            asyncio.to_thread(
                PIIDetector().redact,
                "Recovery verification",
            ),
            timeout=5,
        )

        assert result == "Recovery verification"

    asyncio.run(run())


@pytest.fixture
def isolated_lifespan(monkeypatch):
    import main

    settings = Mock()
    settings.validate_required_for_startup.return_value = []
    settings.openai_provider_config.return_value = {}

    brain = Mock()
    brain.initialize = AsyncMock()
    brain.shutdown = AsyncMock()

    zoe = Mock()
    zoe.initialize = AsyncMock()
    zoe.shutdown = AsyncMock()

    queue = Mock()
    queue.start = AsyncMock()
    queue.stop = AsyncMock()

    registry = Mock()
    registry.list_plugins.return_value = ["zoe"]

    brain_factory = Mock(return_value=brain)
    zoe_factory = Mock(return_value=zoe)
    register_plugins = Mock(return_value=registry)
    queue_factory = Mock(return_value=queue)
    flush = Mock()

    monkeypatch.setattr(main, "settings", settings)
    monkeypatch.setattr(main, "brain_instance", None)
    monkeypatch.setattr(main, "zoe_service_instance", None)
    monkeypatch.setattr(main, "CortexFlow", brain_factory)
    monkeypatch.setattr(main, "ZoeService", zoe_factory)
    monkeypatch.setattr(
        main, "register_builtin_plugins", register_plugins
    )
    monkeypatch.setattr(
        main, "get_background_queue", queue_factory
    )
    monkeypatch.setattr(
        main, "initialize_langfuse_client",
        Mock(return_value=False),
    )
    monkeypatch.setattr(main, "flush_langfuse", flush)

    return SimpleNamespace(
        main=main,
        settings=settings,
        brain=brain,
        zoe=zoe,
        queue=queue,
        brain_factory=brain_factory,
        zoe_factory=zoe_factory,
        register_plugins=register_plugins,
        queue_factory=queue_factory,
        flush=flush,
    )


@pytest.mark.parametrize(
    "environment", ["production", "development"]
)
def test_startup_warms_pii_before_services(
    monkeypatch, isolated_lifespan, environment
):
    env = isolated_lifespan
    env.settings.environment = environment

    warmup_threads = []

    def warm_up():
        warmup_threads.append(threading.get_ident())
        env.brain_factory.assert_not_called()
        env.zoe_factory.assert_not_called()

    warmup = Mock(side_effect=warm_up)

    monkeypatch.setattr(
        env.main,
        "PIIDetector",
        Mock(return_value=SimpleNamespace(warm_up=warmup)),
    )

    async def run():
        event_loop_thread = threading.get_ident()

        async with env.main.lifespan(env.main.app):
            warmup.assert_called_once_with()

            assert len(warmup_threads) == 1
            assert warmup_threads[0] != event_loop_thread

            env.brain.initialize.assert_awaited_once()
            env.zoe.initialize.assert_awaited_once()
            env.register_plugins.assert_called_once()
            env.queue.start.assert_awaited_once()

        env.queue.stop.assert_awaited_once()
        env.brain.shutdown.assert_awaited_once()
        env.zoe.shutdown.assert_awaited_once()
        env.flush.assert_called_once()

    asyncio.run(run())


def test_production_startup_aborts_on_pii_warmup_failure(
    monkeypatch, isolated_lifespan
):
    env = isolated_lifespan
    env.settings.environment = "production"

    warmup = Mock(
        side_effect=RuntimeError("Synthetic internal failure")
    )

    monkeypatch.setattr(
        env.main,
        "PIIDetector",
        Mock(return_value=SimpleNamespace(warm_up=warmup)),
    )

    async def run():
        with pytest.raises(
            RuntimeError,
            match="PII analyzer initialization failed during startup",
        ) as exc:
            async with env.main.lifespan(env.main.app):
                pytest.fail("Production startup must not succeed")

        assert "Synthetic internal failure" not in str(exc.value)

        warmup.assert_called_once_with()
        env.brain_factory.assert_not_called()
        env.zoe_factory.assert_not_called()
        env.register_plugins.assert_not_called()
        env.queue_factory.assert_not_called()

    asyncio.run(run())


def test_development_startup_continues_after_pii_warmup_failure(
    monkeypatch, isolated_lifespan, caplog
):
    env = isolated_lifespan
    env.settings.environment = "development"

    warmup = Mock(
        side_effect=RuntimeError("Synthetic internal failure")
    )

    monkeypatch.setattr(
        env.main,
        "PIIDetector",
        Mock(return_value=SimpleNamespace(warm_up=warmup)),
    )

    async def run():
        async with env.main.lifespan(env.main.app):
            warmup.assert_called_once_with()

            env.brain.initialize.assert_awaited_once()
            env.zoe.initialize.assert_awaited_once()
            env.queue.start.assert_awaited_once()

        env.queue.stop.assert_awaited_once()
        env.brain.shutdown.assert_awaited_once()
        env.zoe.shutdown.assert_awaited_once()
        env.flush.assert_called_once()

    with caplog.at_level("WARNING"):
        asyncio.run(run())

    assert "PII analyzer warm-up failed" in caplog.text
    assert "request-time protection remains fail-closed" in caplog.text
    assert "Synthetic internal failure" not in caplog.text
