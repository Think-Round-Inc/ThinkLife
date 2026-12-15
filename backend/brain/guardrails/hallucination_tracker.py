"""
Hallucination Observation Tracker
==================================

Supports the existing staging observation interface and
US 2.2 Task 4 status-based observation tracking.

hallucination_rate = flagged_responses / evaluated_responses

Unevaluated responses are excluded from the rate denominator.
Generated response text is not persisted.
"""

from __future__ import annotations

import json
import logging
import math
import time
import uuid

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Union

from filelock import FileLock, Timeout
from config import settings


logger = logging.getLogger(__name__)


VALID_STATUSES = {
    "flagged",
    "unflagged",
    "unevaluated",
}


VALID_REASONS = {
    "unsupported_claim",
    "contradicted_by_evidence",
    "insufficient_evidence",
    "grounded_in_evidence",
    "not_applicable",
}




@dataclass
class HallucinationObservation:
    observation_id: str
    timestamp: Optional[float]
    session_id: Optional[str]
    agent_name: Optional[str]
    flagged: Optional[bool]
    groundedness_score: Optional[float]
    reason: Optional[str] = None
    output_excerpt: Optional[str] = None
    status: Optional[str] = None

    def __post_init__(self):
        if self.status is None:
            if self.flagged is True:
                self.status = "flagged"
            elif self.flagged is False:
                self.status = "unflagged"
            else:
                self.status = "unevaluated"

    def __getitem__(self, key):
        return asdict(self)[key]

    def __contains__(self, key):
        return key in asdict(self)

    def get(self, key, default=None):
        return asdict(self).get(key, default)


class HallucinationTracker:
    def __init__(
        self,
        log_path: Optional[Union[str, Path]] = None,
    ):
        configured_path = (
            settings.hallucination_log_path
            if log_path is None
            else log_path
        )

        if not str(configured_path).strip():
            raise ValueError("Invalid observation log path")

        path = Path(configured_path)

        if not path.is_absolute():
            backend_dir = Path(__file__).resolve().parents[2]
            path = backend_dir / path

        self.log_path = path.absolute()

        self.max_bytes = settings.hallucination_log_max_bytes
        self.backup_count = settings.hallucination_log_backup_count

        if (
            not isinstance(self.max_bytes, int)
            or isinstance(self.max_bytes, bool)
            or self.max_bytes <= 0
        ):
            raise ValueError("Invalid observation log size limit")

        if (
            not isinstance(self.backup_count, int)
            or isinstance(self.backup_count, bool)
            or not 1 <= self.backup_count <= 100
        ):
            raise ValueError("Invalid observation backup count")

        self.lock_path = self.log_path.with_name(
            self.log_path.name + ".lock"
        )

    @staticmethod
    def _is_finite_number(value) -> bool:
        if isinstance(value, bool):
            return False

        if not isinstance(value, (int, float)):
            return False

        try:
            return math.isfinite(value)
        except (TypeError, ValueError, OverflowError):
            return False

    @staticmethod
    def _validate_score(
        groundedness_score: Optional[float],
    ) -> None:
        if groundedness_score is None:
            return

        if (
            not HallucinationTracker._is_finite_number(
                groundedness_score
            )
            or not 0 <= groundedness_score <= 1
        ):
            raise ValueError(
                "Groundedness score must be between 0 and 1"
            )


    def observe(
        self,
        *,
        status: str,
        agent_name: Optional[str] = "zoe",
        groundedness_score: Optional[float] = None,
        reason: Optional[str] = None,
        session_id: Optional[str] = None,
        output_excerpt: Optional[str] = None,
    ) -> dict:
        """
        Record an observation using explicit status values.

        Persistence failures are reported through persisted.
        Raw response excerpts are never stored.
        """

        if (
            not isinstance(status, str)
            or status not in VALID_STATUSES
        ):
            raise ValueError("Invalid observation status")

        if status == "flagged":
            flagged_value = True
        elif status == "unflagged":
            flagged_value = False
        else:
            flagged_value = None

        if reason is not None:
            if (
                not isinstance(reason, str)
                or reason not in VALID_REASONS
            ):
                raise ValueError("Invalid observation reason")

        self._validate_score(groundedness_score)

        obs = HallucinationObservation(
            observation_id=str(uuid.uuid4()),
            timestamp=time.time(),
            session_id=session_id,
            agent_name=agent_name,
            flagged=flagged_value,
            groundedness_score=groundedness_score,
            reason=reason,
            output_excerpt=None,
            status=status,
        )

        persisted = False

        try:
            self._persist(obs)
            persisted = True

        except (
            OSError,
            TypeError,
            ValueError,
            OverflowError,
        ):
            logger.warning(
                "Failed to persist hallucination observation"
            )

        return {
            "observation_id": obs.observation_id,
            "timestamp": obs.timestamp,
            "agent_name": obs.agent_name,
            "status": obs.status,
            "groundedness_score": obs.groundedness_score,
            "reason": obs.reason,
            "persisted": persisted,
        }

    def _backup_path(self, index: int) -> Path:
        return self.log_path.with_name(
            f"{self.log_path.name}.{index}"
        )

    @staticmethod
    def _verify_regular_file(path: Path) -> None:
        if path.is_symlink():
            raise OSError("Invalid observation storage file")

        if path.exists() and not path.is_file():
            raise OSError("Invalid observation storage file")

    def _rotate(self) -> None:
        for index in range(1, self.backup_count + 1):
            self._verify_regular_file(self._backup_path(index))

        for index in range(self.backup_count, 1, -1):
            previous = self._backup_path(index - 1)
            destination = self._backup_path(index)

            if previous.exists():
                previous.replace(destination)

        self.log_path.replace(self._backup_path(1))

    def _persist(
        self,
        obs: HallucinationObservation,
    ) -> None:
        stored_observation = asdict(obs)
        stored_observation.pop("output_excerpt", None)

        payload = (
            json.dumps(stored_observation, allow_nan=False)
            + "\n"
        ).encode("utf-8")

        if len(payload) > self.max_bytes:
            raise ValueError("Observation exceeds storage limit")

        self.log_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._verify_regular_file(self.lock_path)

        try:
            with FileLock(str(self.lock_path), timeout=2):
                self._verify_regular_file(self.log_path)

                if self.log_path.exists():
                    current_size = self.log_path.stat().st_size

                    if (
                        current_size > 0
                        and current_size + len(payload)
                        > self.max_bytes
                    ):
                        self._rotate()

                with self.log_path.open("ab") as file:
                    file.write(payload)

        except Timeout:
            raise OSError(
                "Observation storage lock unavailable"
            ) from None

    def _normalize_observation(
        self,
        observation: dict,
    ) -> HallucinationObservation:
        """
        Normalize historical staging and US 2.2 log records.
        """

        if not isinstance(observation, dict):
            raise ValueError(
                "Invalid observation record"
            )

        status = observation.get("status")
        flagged = observation.get("flagged")

        # Support historical staging boolean records.
        if status is None:
            if flagged is True:
                status = "flagged"
            elif flagged is False:
                status = "unflagged"
            else:
                raise ValueError(
                    "Invalid observation classification"
                )

        if (
            not isinstance(status, str)
            or status not in VALID_STATUSES
        ):
            raise ValueError(
                "Invalid observation status"
            )

        if status == "flagged":
            flagged_value = True
        elif status == "unflagged":
            flagged_value = False
        else:
            flagged_value = None

        # Reject inconsistent classifications.
        if (
            "flagged" in observation
            and flagged is not flagged_value
        ):
            raise ValueError(
                "Inconsistent observation classification"
            )

        groundedness_score = observation.get(
            "groundedness_score"
        )

        self._validate_score(groundedness_score)

        timestamp = observation.get("timestamp")

        if not self._is_finite_number(timestamp):
            # Historical records without valid timestamps
            # remain available for unfiltered statistics.
            timestamp = None

        reason = observation.get("reason")

        # Do not expose arbitrary historical reason text.
        if (
            not isinstance(reason, str)
            or reason not in VALID_REASONS
        ):
            reason = None

        return HallucinationObservation(
            observation_id=observation.get(
                "observation_id", ""
            ),
            timestamp=timestamp,
            session_id=observation.get("session_id"),
            agent_name=observation.get("agent_name"),
            flagged=flagged_value,
            groundedness_score=groundedness_score,
            reason=reason,
            output_excerpt=None,
            status=status,
        )

    def load_observations(
        self,
    ) -> List[HallucinationObservation]:
        """
        Load valid observations from retained log files,
        supporting both historical record formats.
        """

        if not self.log_path.parent.exists():
            return []

        observations = []

        try:
            self._verify_regular_file(self.lock_path)

            with FileLock(str(self.lock_path), timeout=2):
                paths = [
                    self._backup_path(index)
                    for index in range(
                        self.backup_count, 0, -1
                    )
                ]

                paths.append(self.log_path)

                for path in paths:
                    self._verify_regular_file(path)

                    if not path.exists():
                        continue

                    with path.open("rb") as file:
                        for raw_line in file:
                            try:
                                line = raw_line.decode(
                                    "utf-8"
                                ).strip()

                                if not line:
                                    continue

                                observation = json.loads(line)

                                observations.append(
                                    self._normalize_observation(
                                        observation
                                    )
                                )

                            except (
                                ValueError,
                                TypeError,
                                OverflowError,
                            ):
                                logger.warning(
                                    "Skipping malformed observation"
                                )

        except (OSError, Timeout):
            logger.warning(
                "Failed to read hallucination observations"
            )
            return []

        return observations

    def hallucination_rate(
        self,
        *,
        agent_name: Optional[str] = None,
        since_timestamp: Optional[float] = None,
    ) -> dict:
        """
        Calculate the suspected hallucination observation rate.

        Unevaluated observations are excluded from the rate.
        """

        observations = self.load_observations()

        if since_timestamp is not None:
            if not self._is_finite_number(
                since_timestamp
            ):
                raise ValueError(
                    "Invalid timestamp filter"
                )

            observations = [
                obs
                for obs in observations
                if obs.timestamp is not None
                and obs.timestamp > since_timestamp
            ]

        if agent_name is not None:
            observations = [
                obs
                for obs in observations
                if obs.agent_name == agent_name
            ]

        flagged = sum(
            obs.status == "flagged"
            for obs in observations
        )

        unflagged = sum(
            obs.status == "unflagged"
            for obs in observations
        )

        unevaluated = sum(
            obs.status == "unevaluated"
            for obs in observations
        )

        evaluated = flagged + unflagged

        rate = (
            flagged / evaluated
            if evaluated
            else None
        )

        return {
            "total": len(observations),
            "evaluated": evaluated,
            "flagged": flagged,
            "unflagged": unflagged,
            "unevaluated": unevaluated,
            "rate": rate,
        }