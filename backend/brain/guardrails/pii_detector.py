from typing import Optional, Sequence, Tuple
from threading import Lock
import logging
import re

logger = logging.getLogger(__name__)

# Share one lazily initialized Presidio analyzer per process.
_shared_analyzer = None
_analyzer_init_lock = Lock()
_analyzer_use_lock = Lock()


class PIIDetector:
    """Detect and redact sensitive personal information."""

    def _get_analyzer(self):
        """Initialize and reuse the process-wide analyzer."""
        global _shared_analyzer

        if _shared_analyzer is None:
            with _analyzer_init_lock:
                if _shared_analyzer is None:
                    from presidio_analyzer import AnalyzerEngine

                    _shared_analyzer = AnalyzerEngine()

        return _shared_analyzer

    def warm_up(self) -> None:
        """Initialize the shared analyzer before serving requests."""
        self._get_analyzer()

    @staticmethod
    def _is_crisis_text_line_false_positive(
        text: str,
        entity,
        protected_spans: Sequence[Tuple[int, int]],
    ) -> bool:
        """
        Preserve the public Crisis Text Line short code
        when Presidio incorrectly identifies it as a
        US driver's license number.

        This exception applies only to an exact protected
        span with explicit crisis-contact context.
        """

        if entity.entity_type != "US_DRIVER_LICENSE":
            return False

        if text[entity.start:entity.end] != "741741":
            return False

        if (entity.start, entity.end) not in protected_spans:
            return False

        # Restrict context to the surrounding sentence.
        sentence_start = max(
            text.rfind(".", 0, entity.start),
            text.rfind("!", 0, entity.start),
            text.rfind("?", 0, entity.start),
            text.rfind("\n", 0, entity.start),
        ) + 1

        sentence_ends = [
            position
            for separator in (".", "!", "?", "\n")
            if (
                position := text.find(
                    separator,
                    entity.end,
                )
            ) != -1
        ]

        sentence_end = (
            min(sentence_ends)
            if sentence_ends
            else len(text)
        )

        context = text[sentence_start:sentence_end]

        # Private identification context takes precedence.
        private_identifier_pattern = (
            r"\b(?:"
            r"driver(?:['’]s|s)?\s+licen[cs]e"
            r"|driving\s+licen[cs]e"
            r"|licen[cs]e\s+(?:number|no|id)"
            r"|identification\s+number"
            r"|personal\s+id"
            r"|DL\s+(?:number|no|id)"
            r")\b"
        )

        if re.search(
            private_identifier_pattern,
            context,
            flags=re.IGNORECASE,
        ):
            return False

        # Require a direct public crisis-contact instruction.
        contact_patterns = (
            r"\bCrisis\s+Text\s+Line\s+at\s+741741\b",
            r"\btext\s+HOME\s+to\s+741741\b",
            r"\btext\s+741741\s+for\s+"
            r"(?:crisis\s+support|crisis\s+help)\b",
        )

        relative_start = entity.start - sentence_start
        relative_end = entity.end - sentence_start

        for pattern in contact_patterns:
            for match in re.finditer(
                pattern,
                context,
                flags=re.IGNORECASE,
            ):
                if (
                    match.start() <= relative_start
                    and relative_end <= match.end()
                ):
                    return True

        return False

    def redact(
        self,
        text: Optional[str],
        protected_spans: Optional[
            Sequence[Tuple[int, int]]
        ] = None,
        *,
        redact_person: bool = True,
    ) -> str:
        """
        Redact sensitive entities while preserving
        explicitly approved public crisis resources.

        PERSON redaction is enabled by default.
        Trusted output callers may disable PERSON redaction
        while retaining all other sensitive entity protections.
        """

        if not text:
            return text or ""

        protected_spans = tuple(protected_spans or ())

        try:
            analyzer = self._get_analyzer()

            sensitive_entities = [
                "PERSON",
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
            ]

            # Preserve natural names in assistant output while
            # retaining PERSON protection for input by default.
            if not redact_person:
                sensitive_entities.remove("PERSON")

            with _analyzer_use_lock:
                results = analyzer.analyze(
                    text=text,
                    language="en",
                    entities=sensitive_entities,
                )

            priority = {
                "US_BANK_NUMBER": 100,
                "US_PASSPORT": 90,
                "US_DRIVER_LICENSE": 85,
                "US_SSN": 85,
                "US_ITIN": 85,
                "CREDIT_CARD": 80,
                "IBAN_CODE": 80,
                "MEDICAL_LICENSE": 80,
                "UK_NHS": 80,
                "CRYPTO": 75,
                "EMAIL_ADDRESS": 70,
                "PHONE_NUMBER": 70,
                "IP_ADDRESS": 70,
                "MAC_ADDRESS": 70,
                "PERSON": 60,
            }

            filtered_results = []

            for entity in results:
                # Preserve only complete approved spans.
                # Do not apply PERSON exceptions to phone
                # entities or exempt partial contact wording.
                entity_span = (entity.start, entity.end)

                if entity_span in protected_spans:
                    protected_text = text[
                        entity.start:entity.end
                    ]

                    if entity.entity_type == "PERSON":
                        if any(
                            character.isalpha()
                            for character in protected_text
                        ):
                            continue

                    elif entity.entity_type == "PHONE_NUMBER":
                        if (
                            any(
                                character.isdigit()
                                for character in protected_text
                            )
                            and re.fullmatch(
                                r"[0-9+(). \t-]+",
                                protected_text,
                            )
                        ):
                            continue

                # Preserve partial PERSON detections only
                # inside an explicitly approved organization.
                if entity.entity_type == "PERSON":
                    for start, end in protected_spans:
                        if not (
                            start <= entity.start
                            and entity.end <= end
                        ):
                            continue

                        # Local import avoids a module-level
                        # circular dependency.
                        from .security_manager import SecurityManager

                        organization = text[start:end].casefold()

                        if any(
                            organization == approved.casefold()
                            for approved in
                            SecurityManager.PUBLIC_CRISIS_ORGANIZATIONS
                        ):
                            break
                    else:
                        organization = None

                    if organization is not None:
                        continue

                # Narrow exception for the confirmed
                # Crisis Text Line false positive.
                if self._is_crisis_text_line_false_positive(
                    text,
                    entity,
                    protected_spans,
                ):
                    continue

                filtered_results.append(entity)

            sorted_results = sorted(
                filtered_results,
                key=lambda entity: (
                    -priority.get(entity.entity_type, 40),
                    -entity.score,
                    -(entity.end - entity.start),
                ),
            )

            selected_results = []

            for entity in sorted_results:
                overlaps = any(
                    entity.start < selected.end
                    and entity.end > selected.start
                    for selected in selected_results
                )

                if not overlaps:
                    selected_results.append(entity)

            redacted_text = text

            for entity in sorted(
                selected_results,
                key=lambda entity: entity.start,
                reverse=True,
            ):
                replacement = (
                    f"[REDACTED_{entity.entity_type}]"
                )

                redacted_text = (
                    redacted_text[:entity.start]
                    + replacement
                    + redacted_text[entity.end:]
                )

            return redacted_text

        except Exception:
            # Do not return unredacted text if PII
            # detection fails.
            logger.warning("Local PII detection failed")

            raise RuntimeError(
                "Local PII detection failed"
            ) from None