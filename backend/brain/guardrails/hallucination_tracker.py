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


_UNSET = object()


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
        log_path: str = "logs/hallucination_observations.jsonl",
    ):
        self.log_path = Path(log_path)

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

    @staticmethod
    def _bind_arguments(
        args,
        kwargs,
        parameter_names,
        method_name,
    ) -> dict:
        """
        Bind positional and keyword arguments without
        silently overwriting supplied values.
        """

        if len(args) > len(parameter_names):
            raise TypeError(
                f"{method_name} received too many "
                "positional arguments"
            )

        bound = dict(zip(parameter_names, args))

        for name, value in kwargs.items():
            if name not in parameter_names:
                raise TypeError(
                    f"{method_name} received an "
                    f"unexpected argument: {name}"
                )

            if name in bound:
                raise TypeError(
                    f"{method_name} received multiple "
                    f"values for argument: {name}"
                )

            bound[name] = value

        return bound

    def observe(
        self,
        *args,
        **kwargs,
    ) -> Union[HallucinationObservation, dict]:
        """
        Record an observation using either supported interface.

        Existing staging interface:
            observe(
                flagged,
                groundedness_score=None,
                session_id=None,
                agent_name=None,
                reason=None,
                output_excerpt=None,
            )

        US 2.2 interface:
            observe(
                status,
                agent_name="zoe",
                groundedness_score=None,
                reason=None,
            )

        Both interfaces support positional and keyword arguments.
        """

        if "flagged" in kwargs and "status" in kwargs:
            raise ValueError(
                "Specify either flagged or status, not both"
            )

        status_interface = (
            "status" in kwargs
            or (
                bool(args)
                and isinstance(args[0], str)
            )
        )

        if status_interface:
            if "flagged" in kwargs:
                raise ValueError(
                    "Specify either flagged or status, not both"
                )

            values = self._bind_arguments(
                args,
                kwargs,
                (
                    "status",
                    "agent_name",
                    "groundedness_score",
                    "reason",
                    "session_id",
                    "output_excerpt",
                ),
                "observe",
            )

            status = values.get("status", _UNSET)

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

            agent_name = values.get(
                "agent_name", "zoe"
            )

        else:
            values = self._bind_arguments(
                args,
                kwargs,
                (
                    "flagged",
                    "groundedness_score",
                    "session_id",
                    "agent_name",
                    "reason",
                    "output_excerpt",
                ),
                "observe",
            )

            flagged_value = values.get(
                "flagged", _UNSET
            )

            if not isinstance(flagged_value, bool):
                raise ValueError(
                    "Flagged must be a boolean"
                )

            status = (
                "flagged"
                if flagged_value
                else "unflagged"
            )

            agent_name = values.get("agent_name")

        groundedness_score = values.get(
            "groundedness_score"
        )

        session_id = values.get("session_id")
        reason = values.get("reason")

        # Restrict reasons to predefined non-sensitive codes.
        if reason is not None:
            if (
                not isinstance(reason, str)
                or reason not in VALID_REASONS
            ):
                if status_interface:
                    raise ValueError(
                        "Invalid observation reason"
                    )

                # Preserve legacy callers without storing
                # arbitrary reason text.
                reason = None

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

            # Preserve staging exception behavior
            # for legacy callers.
            if not status_interface:
                raise

        if status_interface:
            return {
                "observation_id": obs.observation_id,
                "timestamp": obs.timestamp,
                "agent_name": obs.agent_name,
                "status": obs.status,
                "groundedness_score": obs.groundedness_score,
                "reason": obs.reason,
                "persisted": persisted,
            }

        # Preserve the staging dataclass return type.
        return obs

    def _persist(
        self,
        obs: HallucinationObservation,
    ) -> None:
        self.log_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        stored_observation = asdict(obs)

        # Never persist generated response excerpts.
        stored_observation.pop(
            "output_excerpt", None
        )

        serialized = json.dumps(
            stored_observation,
            allow_nan=False,
        )

        with self.log_path.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write(serialized + "\n")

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
        Load valid observations from either historical format.
        """

        if not self.log_path.exists():
            return []

        observations = []

        try:
            with self.log_path.open("rb") as file:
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

        except OSError:
            logger.warning(
                "Failed to read hallucination observations"
            )

        return observations

    def hallucination_rate(
        self,
        *args,
        **kwargs,
    ) -> dict:
        """
        Calculate the suspected hallucination observation rate.

        Supports staging's timestamp-first argument order
        and US 2.2's agent-first argument order.

        Unevaluated observations are excluded from the rate.
        """

        if args and (
            isinstance(args[0], str)
            or (
                args[0] is None
                and (
                    "since_timestamp" in kwargs
                    or (
                        len(args) > 1
                        and self._is_finite_number(args[1])
                    )
                )
            )
        ):
            parameter_names = (
                "agent_name",
                "since_timestamp",
            )

        else:
            parameter_names = (
                "since_timestamp",
                "agent_name",
            )

        values = self._bind_arguments(
            args,
            kwargs,
            parameter_names,
            "hallucination_rate",
        )

        since_timestamp = values.get(
            "since_timestamp"
        )

        agent_name = values.get("agent_name")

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