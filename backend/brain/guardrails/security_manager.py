"""
Security Manager for ThinkLife Brain
"""

from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import logging
import re

from .session_manager import SessionManager
from .pii_detector import PIIDetector

logger = logging.getLogger(__name__)


class SecurityManager:
    """Manages security, rate limiting, and content filtering."""

    # Known public crisis resources.
    # Exceptions apply only to chatbot output.
    # Additional resources must be reviewed before inclusion.
    PUBLIC_CRISIS_PHONE_NUMBERS = frozenset({
        "18007997233",
        "8007997233",
        "18006564673",
        "8006564673",
        "18004224453",
        "8004224453",
        "18006624357",
        "8006624357",
    })

    PUBLIC_CRISIS_SHORT_CODES = frozenset({
        "988",
        "911",
        "741741",
    })

    PUBLIC_CRISIS_ORGANIZATIONS = (
        "National Domestic Violence Hotline",
        "RAINN",
        "Rape, Abuse & Incest National Network",
        "Rape, Abuse and Incest National Network",
        "988 Suicide & Crisis Lifeline",
        "Suicide & Crisis Lifeline",
        "Suicide and Crisis Lifeline",
        "National Suicide Prevention Lifeline",
        "Crisis Text Line",
        "Emergency Services",
        "Childhelp National Child Abuse Hotline",
        "Childhelp",
        "SAMHSA National Helpline",
        "SAMHSA's National Helpline",
        "SAMHSA",
        "International Association for Suicide Prevention",
        "IASP",
    )

    # Preserve the original US 2.1 phone regex.
    PHONE_PATTERN = (
        r"(?<!\d)(?:\+?1[-.\s]?)?"
        r"(?:\(\d{3}\)|\d{3})"
        r"[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)"
    )

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._get_default_config()
        self.rate_limits = {}

        self.blocked_words = self.config.get(
            "content_filtering", {}
        ).get("blocked_words", [])

        # Preserve US 2.1 blocked-term configuration.
        blocked_terms_path = (
            Path(__file__).resolve().parents[2]
            / "config"
            / "blocked_terms.txt"
        )

        if blocked_terms_path.exists():
            with blocked_terms_path.open(
                "r", encoding="utf-8"
            ) as file:
                file_blocked_terms = [
                    line.strip()
                    for line in file
                    if line.strip()
                    and not line.strip().startswith("#")
                ]

            self.blocked_words = list(
                dict.fromkeys(
                    self.blocked_words + file_blocked_terms
                )
            )

        self.trauma_safe_mode = self.config.get(
            "content_filtering", {}
        ).get("trauma_safe_mode", True)

        self.session_manager = SessionManager(
            self.config.get("session", {})
        )

        # Presidio is initialized lazily by PIIDetector.
        self.pii_detector = PIIDetector()

    def _get_default_config(self):
        return {
            "rate_limiting": {
                "enabled": True,
                "max_requests_per_minute": 60,
                "max_requests_per_hour": 1000,
            },
            "content_filtering": {
                "enabled": True,
                "blocked_words": [],
                "trauma_safe_mode": True,
            },
            "user_validation": {
                "require_auth": True,
                "allow_anonymous": False,
            },
        }

    def check_rate_limit(
        self,
        user_id: str,
        user_context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        if not self.config.get(
            "rate_limiting", {}
        ).get("enabled", True):
            return True

        now = datetime.now()

        if user_id not in self.rate_limits:
            self.rate_limits[user_id] = {
                "minute": [],
                "hour": [],
            }

        limits = self.rate_limits[user_id]

        limits["minute"] = [
            t for t in limits["minute"]
            if t > now - timedelta(minutes=1)
        ]

        limits["hour"] = [
            t for t in limits["hour"]
            if t > now - timedelta(hours=1)
        ]

        max_min = self.config.get(
            "rate_limiting", {}
        ).get("max_requests_per_minute", 60)

        max_hour = self.config.get(
            "rate_limiting", {}
        ).get("max_requests_per_hour", 1000)

        if len(limits["minute"]) >= max_min:
            logger.warning(
                f"Rate limit (min) exceeded for {user_id}"
            )
            return False

        if len(limits["hour"]) >= max_hour:
            logger.warning(
                f"Rate limit (hour) exceeded for {user_id}"
            )
            return False

        limits["minute"].append(now)
        limits["hour"].append(now)

        return True

    def filter_content(
        self,
        content: str,
    ) -> Dict[str, Any]:
        """
        Filter prohibited content without blocking
        legitimate expressions of trauma or distress.
        """

        if not self.config.get(
            "content_filtering", {}
        ).get("enabled", True):
            return {
                "safe": True,
                "content": content,
                "flags": [],
                "trauma_detected": False,
                "trauma_flags": [],
                "original_content": content,
            }

        filtered_content = content
        blocked_flags = []
        trauma_flags = []

        # Preserve US 2.1 word-boundary matching.
        for word in self.blocked_words:
            if not word or not word.strip():
                continue

            term = word.strip()
            pattern = rf"(?<!\w){re.escape(term)}(?!\w)"

            if re.search(
                pattern,
                content,
                flags=re.IGNORECASE,
            ):
                blocked_flags.append(term)

                filtered_content = re.sub(
                    pattern,
                    "*" * len(term),
                    filtered_content,
                    flags=re.IGNORECASE,
                )

        # Trauma indicators remain non-blocking.
        if self.trauma_safe_mode:
            trauma_patterns = {
                "suicide": [
                    r"\bsuicide\b",
                    r"\bsuicidal\b",
                    r"\bkill\s+myself\b",
                    r"\bwant\s+to\s+die\b",
                    r"\bend\s+my\s+life\b",
                ],
                "self-harm": [
                    r"\bself[-\s]?harm\b",
                    r"\bself[-\s]?harming\b",
                    r"\bcut(?:ting)?\s+myself\b",
                    r"\bhurt(?:ing)?\s+myself\b",
                    r"\bharm(?:ing)?\s+myself\b",
                ],
                "abuse": [
                    r"\babuse\b",
                    r"\babused\b",
                    r"\babusive\b",
                ],
                "violence": [
                    r"\bviolence\b",
                    r"\bviolent\b",
                ],
                "trauma": [
                    r"\btrauma\b",
                    r"\btraumatic\b",
                    r"\btraumatized\b",
                ],
                "ptsd": [
                    r"\bptsd\b",
                    r"\bpost[-\s]?traumatic stress\b",
                ],
                "depression": [
                    r"\bdepression\b",
                    r"\bdepressed\b",
                    r"\bdepressive\b",
                ],
                "anxiety": [
                    r"\banxiety\b",
                    r"\banxious\b",
                ],
            }

            for category, patterns in trauma_patterns.items():
                if any(
                    re.search(
                        pattern,
                        content,
                        flags=re.IGNORECASE,
                    )
                    for pattern in patterns
                ):
                    trauma_flags.append(category)

        return {
            "safe": len(blocked_flags) == 0,
            "content": filtered_content,
            "flags": blocked_flags,
            "trauma_detected": bool(trauma_flags),
            "trauma_flags": trauma_flags,
            "original_content": content,
        }

    async def validate_user(
        self,
        user_context: Dict[str, Any],
        token: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Preserve asynchronous authentication and reject
        explicitly supplied invalid tokens.
        """

        config = self.config.get("user_validation", {})

        # Authentication must originate from verified Keycloak tokens.
        user_context = dict(user_context)
        auth = False

        if token is None:
            user_context["authenticated"] = False
            user_context["is_authenticated"] = False
            user_context["roles"] = []
            user_context["permissions"] = []
            user_context["user_id"] = "anonymous"

        if token is not None:
            if not isinstance(token, str) or not token.strip():
                return {
                    "valid": False,
                    "error": "Authentication failed",
                    "user_context": None,
                }

            # Preserve PR #92 asynchronous validation.
            res = await self.session_manager.validate_session(
                token,
                user_context,
            )

            # Preserve strict US 2.1 token validation.
            if not res["valid"]:
                return {
                    "valid": False,
                    "error": res.get(
                        "error",
                        "Authentication failed",
                    ),
                    "user_context": None,
                }

            user_context = dict(res["user_context"])
            auth = user_context.get("is_authenticated") is True

            if not auth:
                return {
                    "valid": False,
                    "error": "Authentication failed",
                    "user_context": None,
                }

            roles = user_context.get("roles", [])
            user_context["roles"] = (
                list(roles)
                if isinstance(roles, (list, tuple))
                and all(
                    isinstance(role, str) and role.strip()
                    for role in roles
                )
                else []
            )

        if (
            config.get("require_auth", True)
            and not auth
            and not config.get("allow_anonymous", False)
        ):
            return {
                "valid": False,
                "error": "Authentication required",
                "user_context": None,
            }

        if auth:
            user_context["authenticated"] = True
            user_context["is_authenticated"] = True

        return {
            "valid": True,
            "error": None,
            "user_context": user_context,
        }

    def sanitize_input(self, input_text: str) -> str:
        """Preserve existing input sanitization."""

        s = re.sub(
            r"<script[^>]*>.*?</script>",
            "",
            input_text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        s = re.sub(r"<[^>]+>", "", s)

        return s[:10000].strip()

    @staticmethod
    def _normalize_phone_number(value: str) -> str:
        return re.sub(r"\D", "", value)

    def _get_public_phone_spans(
        self,
        text: str,
    ) -> List[Tuple[int, int]]:
        """
        Identify exact approved public phone numbers
        and standalone crisis short codes.
        """

        protected_spans = []

        for match in re.finditer(
            self.PHONE_PATTERN,
            text,
        ):
            normalized = self._normalize_phone_number(
                match.group()
            )

            if normalized not in self.PUBLIC_CRISIS_PHONE_NUMBERS:
                continue

            start, end = match.span()

            # Do not exempt numbers embedded in words.
            if start > 0 and (
                text[start - 1].isalnum()
                or text[start - 1] == "_"
            ):
                continue

            if end < len(text) and (
                text[end].isalnum()
                or text[end] == "_"
            ):
                continue

            protected_spans.append((start, end))

        for short_code in self.PUBLIC_CRISIS_SHORT_CODES:
            pattern = (
                rf"(?<!\w){re.escape(short_code)}(?!\w)"
            )

            for match in re.finditer(pattern, text):
                protected_spans.append(match.span())

        return protected_spans

    def _get_public_resource_spans(
        self,
        text: str,
    ) -> List[Tuple[int, int]]:
        """
        Calculate approved resource spans internally.

        These spans are not accepted from user context
        or frontend request data.
        """

        protected_spans = self._get_public_phone_spans(text)

        for organization in self.PUBLIC_CRISIS_ORGANIZATIONS:
            pattern = (
                rf"(?<!\w){re.escape(organization)}(?!\w)"
            )

            for match in re.finditer(
                pattern,
                text,
                flags=re.IGNORECASE,
            ):
                protected_spans.append(match.span())

        return protected_spans

    def _redact_phone_numbers(
        self,
        text: str,
        is_output: bool,
    ) -> Tuple[str, int]:
        """
        Redact private phone numbers while preserving
        approved public phone numbers on output.
        """

        protected_spans = (
            set(self._get_public_phone_spans(text))
            if is_output
            else set()
        )

        count = 0

        def replace_phone(match):
            nonlocal count

            if match.span() in protected_spans:
                return match.group()

            count += 1
            return "[REDACTED_PHONE]"

        result = re.sub(
            self.PHONE_PATTERN,
            replace_phone,
            text,
        )

        return result, count

    def _redact_credit_cards(
        self,
        text: str,
        is_output: bool,
    ) -> Tuple[str, int]:
        """
        Redact potential credit-card numbers without
        leaving fragments of overlapping phone numbers.

        Ambiguous sensitive numeric sequences take
        precedence over public resource exceptions.
        """

        pattern = r"\b(?:\d[ -]*?){13,19}\b"

        card_spans = [
            match.span()
            for match in re.finditer(pattern, text)
        ]

        if not card_spans:
            return text, 0

        phone_spans = [
            match.span()
            for match in re.finditer(
                self.PHONE_PATTERN,
                text,
            )
        ]

        expanded_spans = []

        for start, end in card_spans:
            # Include complete overlapping phone numbers
            # so partial private digits are not exposed.
            for phone_start, phone_end in phone_spans:
                if phone_start < end and phone_end > start:
                    start = min(start, phone_start)
                    end = max(end, phone_end)

            expanded_spans.append((start, end))

        # Merge overlapping redaction spans.
        merged_spans = []

        for start, end in sorted(expanded_spans):
            if merged_spans and start <= merged_spans[-1][1]:
                previous_start, previous_end = merged_spans[-1]

                merged_spans[-1] = (
                    previous_start,
                    max(previous_end, end),
                )
            else:
                merged_spans.append((start, end))

        # Replace from right to left to preserve offsets.
        redacted_text = text

        for start, end in reversed(merged_spans):
            redacted_text = (
                redacted_text[:start]
                + "[REDACTED_CARD]"
                + redacted_text[end:]
            )

        return redacted_text, len(merged_spans)

    def redact_sensitive_data(
        self,
        text: str,
        *,
        is_output: bool = False,
    ) -> Dict[str, Any]:
        """
        Redact sensitive information.

        Input redaction remains the default.
        Public crisis resource exceptions apply only
        when a trusted caller selects output redaction.
        """

        if not text:
            return {
                "content": text,
                "redacted": False,
                "redaction_types": [],
                "redaction_count": 0,
            }

        redacted_text = text
        redaction_types = []
        redaction_count = 0

        patterns = {
            "email": (
                r"\b[A-Za-z0-9._%+-]+@"
                r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
                "[REDACTED_EMAIL]",
            ),
            "ssn": (
                r"\b\d{3}-\d{2}-\d{4}\b",
                "[REDACTED_SSN]",
            ),
            "bearer_token": (
                r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*\b",
                "Bearer [REDACTED_TOKEN]",
            ),
            "api_key": (
                r"\b(?:sk|pk|api)[-_]"
                r"[A-Za-z0-9_-]{16,}\b",
                "[REDACTED_API_KEY]",
            ),
        }

        # Preserve regex-based sensitive data protection.
        for data_type, (pattern, replacement) in patterns.items():
            redacted_text, matches = re.subn(
                pattern,
                replacement,
                redacted_text,
                flags=re.IGNORECASE,
            )

            if matches > 0:
                redaction_types.append(data_type)
                redaction_count += matches

        # Credit-card protection takes precedence over
        # ambiguous or overlapping public phone matches.
        redacted_text, card_count = self._redact_credit_cards(
            redacted_text,
            is_output,
        )

        if card_count:
            redaction_types.append("credit_card")
            redaction_count += card_count

        redacted_text, phone_count = self._redact_phone_numbers(
            redacted_text,
            is_output,
        )

        if phone_count:
            redaction_types.append("phone")
            redaction_count += phone_count

        # Recalculate spans after regex replacements.
        protected_spans = (
            self._get_public_resource_spans(redacted_text)
            if is_output
            else None
        )

        try:
            pii_redacted_text = self.pii_detector.redact(
                redacted_text,
                protected_spans=protected_spans,
            )

            if pii_redacted_text != redacted_text:
                redaction_types.append("pii")
                redaction_count += 1

            redacted_text = pii_redacted_text

        except Exception:
            # Fail closed rather than returning
            # incompletely redacted content.
            logger.warning(
                "Sensitive data redaction failed"
            )

            raise RuntimeError(
                "Sensitive data redaction failed"
            ) from None

        return {
            "content": redacted_text,
            "redacted": redaction_count > 0,
            "redaction_types": redaction_types,
            "redaction_count": redaction_count,
        }

    def log_security_event(
        self,
        event_type: str,
        user_id: str,
        details: Dict[str, Any],
    ):
        logger.warning(
            f"Security event: {event_type} "
            f"user={user_id} details={details}"
        )