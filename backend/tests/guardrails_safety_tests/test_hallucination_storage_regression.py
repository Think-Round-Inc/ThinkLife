"""Regression tests for bounded hallucination observation storage."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from filelock import FileLock

from config import settings
from brain.guardrails.hallucination_tracker import (
    HallucinationTracker,
)


@pytest.fixture
def tracker(tmp_path, monkeypatch):
    monkeypatch.setattr(
        settings, "hallucination_log_max_bytes", 4096
    )
    monkeypatch.setattr(
        settings, "hallucination_log_backup_count", 3
    )
    return HallucinationTracker(
        tmp_path / "observations.jsonl"
    )


def test_default_path_is_absolute():
    tracker = HallucinationTracker()
    assert tracker.log_path.is_absolute()


def test_configured_path_independent_of_cwd(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        settings,
        "hallucination_log_path",
        "logs/test_observations.jsonl",
    )

    first = HallucinationTracker().log_path

    monkeypatch.chdir(tmp_path)

    second = HallucinationTracker().log_path

    assert first == second
    assert second.is_absolute()


def test_custom_absolute_path(tmp_path):
    path = tmp_path / "custom.jsonl"
    tracker = HallucinationTracker(path)
    assert tracker.log_path == path.resolve()


def test_rotation_and_retention(tracker):
    for _ in range(150):
        result = tracker.observe(status="unevaluated")
        assert result["persisted"] is True

    files = list(
        tracker.log_path.parent.glob("observations.jsonl*")
    )

    logs = [
        path for path in files
        if not path.name.endswith(".lock")
    ]

    assert len(logs) == 4
    assert tracker._backup_path(3).exists()
    assert not tracker._backup_path(4).exists()

    assert all(
        path.stat().st_size <= tracker.max_bytes
        for path in logs
    )

    assert sum(
        path.stat().st_size for path in logs
    ) <= tracker.max_bytes * 4

    records = tracker.load_observations()

    assert 0 < len(records) < 150

    ids = [
        record["observation_id"]
        for record in records
    ]

    assert len(ids) == len(set(ids))


def test_statistics_across_rotated_files(tracker):
    tracker.max_bytes = 1024
    tracker.backup_count = 20

    for index in range(30):
        status = (
            "flagged" if index % 2 == 0
            else "unflagged"
        )

        result = tracker.observe(status=status)
        assert result["persisted"] is True

    assert tracker._backup_path(1).exists()

    stats = tracker.hallucination_rate()

    assert stats["total"] == 30
    assert stats["evaluated"] == 30
    assert stats["flagged"] == 15
    assert stats["unflagged"] == 15
    assert stats["rate"] == pytest.approx(0.5)


def test_concurrent_thread_writes(tracker):
    tracker.max_bytes = 4096
    tracker.backup_count = 20

    def write_observation(index):
        return tracker.observe(
            status="flagged"
            if index % 2 == 0
            else "unflagged"
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(write_observation, range(80))
        )

    assert all(
        result["persisted"] for result in results
    )

    assert tracker._backup_path(1).exists()

    records = tracker.load_observations()

    assert len(records) == 80

    ids = [
        record["observation_id"]
        for record in records
    ]

    assert len(set(ids)) == 80

    stats = tracker.hallucination_rate()

    assert stats["flagged"] == 40
    assert stats["unflagged"] == 40


def test_concurrent_process_writes(tracker):
    tracker.backup_count = 20

    backend_dir = Path(__file__).resolve().parents[2]

    worker = """
import sys
from brain.guardrails.hallucination_tracker import (
    HallucinationTracker,
)

tracker = HallucinationTracker(sys.argv[1])
tracker.max_bytes = 4096
tracker.backup_count = 20

for _ in range(20):
    result = tracker.observe(status=sys.argv[2])
    assert result["persisted"] is True
"""

    processes = []

    try:
        for index in range(4):
            status = (
                "flagged" if index % 2 == 0
                else "unflagged"
            )

            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        worker,
                        str(tracker.log_path),
                        status,
                    ],
                    cwd=backend_dir,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )

        for process in processes:
            stdout, stderr = process.communicate(
                timeout=60
            )

            assert process.returncode == 0, (
                stdout + stderr
            )

    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.communicate()

    assert tracker._backup_path(1).exists()

    records = tracker.load_observations()

    assert len(records) == 80

    ids = [
        record["observation_id"]
        for record in records
    ]

    assert len(set(ids)) == 80

    stats = tracker.hallucination_rate()

    assert stats["flagged"] == 40
    assert stats["unflagged"] == 40


def test_lock_timeout_preserves_failure_contract(tracker):
    with FileLock(str(tracker.lock_path)):
        result = tracker.observe(status="unevaluated")

    assert result["persisted"] is False
    assert tracker.load_observations() == []


def test_oversized_observation_rejected(tracker):
    tracker.max_bytes = 10

    result = tracker.observe(status="unevaluated")

    assert result["persisted"] is False
    assert not tracker.log_path.exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("hallucination_log_max_bytes", 0),
        ("hallucination_log_max_bytes", -1),
        ("hallucination_log_max_bytes", True),
        ("hallucination_log_backup_count", 0),
        ("hallucination_log_backup_count", -1),
        ("hallucination_log_backup_count", 101),
    ],
)
def test_invalid_storage_configuration(
    tmp_path, monkeypatch, field, value
):
    monkeypatch.setattr(settings, field, value)

    with pytest.raises(ValueError):
        HallucinationTracker(
            tmp_path / "observations.jsonl"
        )


def test_directory_destination_rejected(tmp_path):
    path = tmp_path / "directory"
    path.mkdir()

    tracker = HallucinationTracker(path)

    result = tracker.observe(status="unevaluated")

    assert result["persisted"] is False
    assert path.is_dir()


def test_rotation_preserves_directory_backup(tracker):
    tracker.max_bytes = 1024

    tracker.log_path.write_bytes(b"x" * 1024)

    backup = tracker._backup_path(1)
    backup.mkdir()

    result = tracker.observe(status="unevaluated")

    assert result["persisted"] is False
    assert backup.is_dir()
    assert tracker.log_path.read_bytes() == b"x" * 1024


def test_response_excerpt_not_persisted(tracker):
    sensitive_excerpt = "SYNTHETIC_PRIVATE_RESPONSE"

    for _ in range(30):
        result = tracker.observe(
            status="unevaluated",
            output_excerpt=sensitive_excerpt,
        )

        assert result["persisted"] is True

    files = tracker.log_path.parent.glob(
        "observations.jsonl*"
    )

    for path in files:
        if path.name.endswith(".lock"):
            continue

        content = path.read_text(encoding="utf-8")

        assert sensitive_excerpt not in content

        for line in content.splitlines():
            record = json.loads(line)
            assert "output_excerpt" not in record
