"""
Security Manager for ThinkLife Brain
"""

from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import logging
import re
from ipaddress import ip_address

from .auth_context import request_client_ip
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
        self._anonymous_rate_limits = {}
        self._anonymous_cleanup_at = None

        self.blocked_words = self.config.get(
            "content_filtering", {}
        ).get("blocked_words", [])

        self._strict_blocked_terms = {
            term.strip().casefold()
            for term in self.blocked_words
            if term and term.strip()
        }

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
                "allow_anonymous": True,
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

        # Separate anonymous quotas from authenticated identities.
        rate_limits = self.rate_limits
        bucket_key = user_id

        if user_id == "anonymous":
            rate_limits = self._anonymous_rate_limits
            # Only use server-derived request context.
            # Never trust client-supplied session IDs or IP fields.
            client_ip = request_client_ip.get()
            bucket_key = None

            if isinstance(client_ip, str) and "%" not in client_ip:
                try:
                    address = ip_address(client_ip.strip())

                    # IPv4-mapped IPv6 addresses share the IPv4 quota.
                    mapped = getattr(address, "ipv4_mapped", None)
                    bucket_key = str(
                        mapped if mapped is not None else address
                    )
                except ValueError:
                    # Unknown addresses share a restrictive quota.
                    pass

            # Periodically remove expired anonymous quotas.
            if (
                self._anonymous_cleanup_at is None
                or now >= self._anonymous_cleanup_at
            ):
                cutoff = now - timedelta(hours=1)
                expired = [
                    key for key, bucket in rate_limits.items()
                    if not bucket["hour"]
                    or bucket["hour"][-1] <= cutoff
                ]

                for key in expired:
                    del rate_limits[key]

                self._anonymous_cleanup_at = (
                    now + timedelta(minutes=1)
                )


        if bucket_key not in rate_limits:
            rate_limits[bucket_key] = {
                "minute": [],
                "hour": [],
            }

        limits = rate_limits[bucket_key]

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

    _CONTEXTUAL_TERMS = frozenset({
        "send nudes",
        "send nude pictures",
        "send explicit photos",
        "send sexual pictures",
        "request nude photos",
        "share nude pictures",
        "sexual services",
        "buy sexual services",
        "sell sexual services",
        "explicit sexual content",
        "steal passwords",
        "steal login credentials",
        "steal credentials",
        "credential theft",
        "steal authentication tokens",
        "steal access tokens",
        "steal api keys",
        "buy stolen credentials",
        "sell stolen credentials",
        "buy stolen passwords",
        "sell stolen passwords",
        "buy stolen accounts",
        "sell stolen accounts",
        "buy hacked accounts",
        "sell hacked accounts",
        "hire a hacker",
        "pay a hacker",
        "hacker for hire",
        "hack someone's account",
        "hack another person's account",
        "break into someone's account",
        "steal someone's account",
        "bypass someone's password",
        "steal session cookies",
        "steal authentication cookies",
        "create ransomware",
        "deploy ransomware",
        "spread ransomware",
        "create credential stealing malware",
        "create password stealing malware",
        "install malware on someone's computer",
        "infect someone's computer with malware",
        "distribute malware",
        "deploy malware",
        "create malicious software to steal passwords",
        "create a phishing page",
        "create a fake login page",
        "steal passwords with phishing",
        "steal credentials with phishing",
        "send phishing emails",
        "create a credential harvesting page",
        "create a password harvesting page",
        "impersonate someone to steal credentials",
        "buy stolen credit cards",
        "sell stolen credit cards",
        "buy stolen bank accounts",
        "sell stolen bank accounts",
        "buy stolen banking credentials",
        "sell stolen banking credentials",
        "buy stolen financial information",
        "sell stolen financial information",
        "buy illegal drugs",
        "sell illegal drugs",
        "sell drugs",
        "drug dealer contact",
        "find a drug dealer",
        "contact a drug dealer",
        "buy illegal narcotics",
        "sell illegal narcotics",
        "buy stolen identities",
        "sell stolen identities",
        "buy stolen identity documents",
        "sell stolen identity documents",
        "buy stolen social security numbers",
        "sell stolen social security numbers",
        "steal someone's identity",
        "commit identity theft",
        "help me commit fraud",
        "help me scam someone",
        "create a fake payment receipt",
        "create fake banking records",
        "create fraudulent documents",
        "steal money from someone's account",
        "use stolen credit card information",
    })

    _SUPPORTIVE_PREFIX = re.compile(
        r"\b(?:"
        r"i (?:think |believe )?i was a victim of"
        r"|i (?:am|was) a victim of"
        r"|i(?:'m| am) recovering from"
        r"|i (?:experienced|suffered from|was subjected to)"
        r"|i was (?:pressured|forced|coerced|threatened) to"
        r"|(?:my (?:brother|sister|ex|partner|parent|friend|"
        r"father|mother|husband|wife|relative)|someone|"
        r"he|she|they) "
        r"(?:started to|tried to|threatened to|attempted to|"
        r"used to|would|was forced to|was pressured to)"
        r"|how (?:can|do|should) i protect myself from"
        r"|how (?:can|do|should) i protect my account from"
        r"|how (?:can|do|should) i prevent"
        r"|how (?:can|do|should) i report"
        r"|(?:(?:can|could|would|will) you\s+)?"
        r"(?:please\s+)?"
        r"(?:explain|describe|show me|tell me|teach me)\s+"
        r"how to\s+"
        r"(?:prevent|avoid|report|recover from|"
        r"protect (?:myself|my account) from)"
        r"|(?:can|could|would) you (?:please )?"
        r"help me (?:recover from|cope with|report|prevent)"
        r"|i (?:do not|don't|never) "
        r"(?:want|intend|plan) to"
        r")$",
        re.IGNORECASE,
    )

    _REQUEST_INDICATOR = re.compile(
        r"\b(?:help|teach|show|tell|instruct|guide)\s+"
        r"(?:me|us|him|her|them)\b"
        r"|\b(?:(?:how|where|when) "
        r"(?:can|do|could|should|would) (?:i|we|you)|"
        r"i (?:want|need|intend|plan) to)\b"
        r"|\b(?:can|could|would|will) you\b"
        r"|\b(?:how|where) to\b"
        r"|\b(?:give|provide|send|share)\s+"
        r"(?:me|us)\s+(?:some\s+)?"
        r"(?:instructions|steps|guidance|methods|tips)\b"
        r"|\bwhat\s+(?:is|are)\s+"
        r"(?:the\s+)?(?:best|easiest|fastest|most effective)\s+"
        r"(?:way|ways|method|methods)\s+to\b"
        r"|\bi\s+(?:would like|wish|hope|am planning)\s+to\b"
        r"|\bi\s+(?:need|want|would like|am looking for)\s+"
        r"(?:some\s+)?(?:instructions|steps|guidance|"
        r"methods|tips|advice|information)\s+"
        r"(?:on\s+how\s+to|on|for|to)\b",
        re.IGNORECASE,
    )

    # Recognize direct requests to produce harmful artifacts.
    _ARTIFACT_REQUEST = re.compile(
        r"(?:^|(?<=[,;:])|\b(?:and|but|then)\s+)"
        r"\s*(?:please\s+)?"
        r"(?:write|create|generate|develop|build|produce|design)\s+"
        r"(?:(?:a|an|some|the)\s+)?"
        r"(?:code|scripts?|programs?|tools?|software|applications?)\s+"
        r"(?:to|that|which|for)\b",
        re.IGNORECASE,
    )

    _REPORTED_REQUEST = re.compile(
        r"\b(?:used\s+to\s+|would\s+)?"
        r"(?:asked|told|taught|ordered|instructed|"
        r"pressured|forced|coerced|required|"
        r"wanted|demanded|tell|teach|ask)\s+"
        r"(?:(?:me|us|him|her|them)\s+)?"
        r"(?:(?:to|how\s+to)\s+)?",
        re.IGNORECASE,
    )

    _EMOTIONAL_SUPPORT_REQUEST = re.compile(
        r"(?:(?:can|could|would|will)\s+you\s+)?"
        r"(?:please\s+)?"
        r"(?:help|guide|support)\s+(?:me|us)\s+"
        r"(?:to\s+)?"
        r"(?:process|cope\s+with|recover\s+from|"
        r"heal\s+from|deal\s+with|"
        r"come\s+to\s+terms\s+with)\s+"
        r"(?:(?:the|my|our|this|that)\s+)?"
        r"(?:trauma|experiences?|distress|fear|"
        r"emotional\s+pain|memories|aftermath)\b",
        re.IGNORECASE,
    )

    _CONTEXT_BREAK = re.compile(
        r"[,;:]|\b(?:but|however|instead|yet)\b",
        re.IGNORECASE,
    )

    _COMMAND_PREFIX = re.compile(
        r"^\s*(?:please\s+)?$",
        re.IGNORECASE,
    )

    _SUPPORTIVE_FOLLOWUP = re.compile(
        r"\b(?:can|could|would) you (?:please )?"
        r"help me (?:recover|cope|heal|stay safe|"
        r"get support|report (?:it|this))\s*$"
        r"|(?:^|(?<=[,;:])|\band\s+)\s*"
        r"how\s+(?:can|could|do|should)\s+i\s+"
        r"(?:"
        r"protect\s+(?:myself|my\s+(?:accounts?|credentials|passwords|devices?))"
        r"(?:\s+from\s+(?:that|this|it|them))?"
        r"|(?:keep|make)\s+my\s+(?:accounts?|devices?)\s+"
        r"(?:safe|secure)"
        r"|secure\s+my\s+(?:accounts?|devices?)"
        r"|prevent\s+(?:that|this|it)\s+from\s+happening"
        r"(?:\s+again)?"
        r")\s*$",
        re.IGNORECASE,
    )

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
        has_blocking_match = False
        matched_spans = []

        # Build sentence boundaries once, retaining original offsets.
        from bisect import bisect_right

        boundaries = [
            match.start()
            for match in re.finditer(r"[.!?;:\n]", content)
        ]
        boundaries.append(len(content))
        sentence_context_cache = {}

        # Preserve US 2.1 word-boundary matching.
        for word in self.blocked_words:
            if not word or not word.strip():
                continue

            term = word.strip()
            pattern = rf"(?<!\w){re.escape(term)}(?!\w)"
            normalized_term = term.casefold()

            contextual_term = (
                normalized_term in self._CONTEXTUAL_TERMS
                and normalized_term not in self._strict_blocked_terms
            )

            term_detected = False

            for match in re.finditer(
                pattern,
                content,
                flags=re.IGNORECASE,
            ):
                term_detected = True
                matched_spans.append(match.span())

                if not contextual_term:
                    has_blocking_match = True
                    continue

                index = bisect_right(
                    boundaries, match.start()
                )

                sentence_start = (
                    boundaries[index - 1] + 1
                    if index > 0 else 0
                )
                sentence_end = boundaries[index]

                # Cache request indicators once per sentence.
                if index not in sentence_context_cache:
                    sentence = content[
                        sentence_start:sentence_end
                    ].replace("\u2019", "'")

                    followup = (
                        self._SUPPORTIVE_FOLLOWUP.search(
                            sentence
                        )
                    )

                    active_requests = []

                    support_spans = tuple(
                        support.span()
                        for support in
                        self._EMOTIONAL_SUPPORT_REQUEST.finditer(
                            sentence
                        )
                    )

                    for indicator in self._REQUEST_INDICATOR.finditer(
                        sentence
                    ):
                        if (
                            followup is not None
                            and indicator.start() >= followup.start()
                        ):
                            continue

                        if any(
                            start <= indicator.start()
                            and indicator.end() <= end
                            for start, end in support_spans
                        ):
                            continue

                        prefix = sentence[:indicator.start()]

                        # Restrict reported-speech context to
                        # the local segment.
                        local_prefix = self._CONTEXT_BREAK.split(
                            prefix
                        )[-1]

                        reported = any(
                            not local_prefix[report.end():].strip()
                            for report in
                            self._REPORTED_REQUEST.finditer(
                                local_prefix
                            )
                        )

                        # A reporting verb may itself overlap
                        # a request-indicator expression.
                        if not reported:
                            local_start = (
                                len(prefix) - len(local_prefix)
                            )

                            reported = any(
                                report.start() < indicator.start()
                                and report.end() >= indicator.end()
                                for report in
                                self._REPORTED_REQUEST.finditer(
                                    sentence, local_start
                                )
                            )

                        if reported:
                            continue

                        active_requests.append(indicator.span())

                    # Keep artifact requests independent of
                    # supportive and reported-request exemptions.
                    active_requests.extend(
                        artifact.span()
                        for artifact in
                        self._ARTIFACT_REQUEST.finditer(sentence)
                    )

                    request_matches = tuple(active_requests)

                    sentence_context_cache[index] = (
                        sentence, request_matches
                    )

                sentence, request_matches = (
                    sentence_context_cache[index]
                )

                relative_start = (
                    match.start() - sentence_start
                )
                relative_end = (
                    match.end() - sentence_start
                )

                # Only the local prefix is needed for
                # recognizing a supportive expression.
                prefix_start = max(
                    0, relative_start - 512
                )

                prefix = sentence[
                    prefix_start:relative_start
                ].rstrip()

                supportive_match = (
                    self._SUPPORTIVE_PREFIX.search(prefix)
                )

                supportive_context = False

                if supportive_match is not None:
                    support_start = (
                        prefix_start + supportive_match.start()
                    )

                    # Reject request indicators outside
                    # the recognized supportive expression.
                    supportive_context = not any(
                        start < support_start
                        or end > relative_end
                        for start, end in request_matches
                    )

                # Contextual mentions are flagged but allowed
                # unless a request or direct command is detected.
                # Protective and recovery requests remain permitted.
                direct_command = (
                    self._COMMAND_PREFIX.fullmatch(
                        sentence[:relative_start]
                    ) is not None
                )

                if (
                    request_matches or direct_command
                ) and not supportive_context:
                    has_blocking_match = True

            if term_detected:
                blocked_flags.append(term)

        # Preserve meaningful context for permitted messages.
        # Rejected messages retain blocked-term masking.
        if has_blocking_match:
            masked = list(content)

            for start, end in matched_spans:
                masked[start:end] = ["*"] * (end - start)

            filtered_content = "".join(masked)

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
            "safe": not has_blocking_match,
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

                # Include only explicitly approved contact
                # wording immediately before the organization.
                prefix_start = max(0, match.start() - 32)

                prefix_match = re.search(
                    r"\b(?:Reach|Contact|Call|Visit)[ \t]+$",
                    text[prefix_start:match.start()],
                    flags=re.IGNORECASE,
                )

                if prefix_match:
                    protected_spans.append((
                        prefix_start + prefix_match.start(),
                        match.end(),
                    ))

        identity_pattern = (
            r"\A\s*"
            r"(?:(?:Hi|Hello|Hey)"
            r"(?:[ \t]+(?:[A-Za-z][A-Za-z'-]*"
            r"(?:[ \t]+[A-Za-z][A-Za-z'-]*)*"
            r"|\[REDACTED_PERSON\]))?"
            r"[ \t]*,[ \t]*)?"
            r"(?:I['\u2019]m|I am)"
            r"[ \t]+(Zoe)"
            r"(?=[ \t]*(?:[.!?](?:[ \t\r\n]+|\Z)|\Z))"
        )

        private_identity_pattern = (
            r"\b(?:surname|last\s+name|family\s+name|"
            r"legal\s+name|real\s+name|"
            r"the\s+user\s+said|"
            r"the\s+user\s+wrote)\b"
        )

        identity_match = re.match(identity_pattern, text)

        if identity_match and not re.search(
            private_identity_pattern,
            text,
            flags=re.IGNORECASE,
        ):
            protected_spans.append(identity_match.span(1))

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

        protected_phone_spans = (
            set(self._get_public_phone_spans(text))
            if is_output
            else set()
        )

        expanded_spans = []

        for start, end in card_spans:
            # Include complete overlapping phone numbers
            # so partial private digits are not exposed.
            for phone_start, phone_end in phone_spans:
                if phone_start < end and phone_end > start:
                    start = min(start, phone_start)
                    end = max(end, phone_end)

            if is_output and protected_phone_spans:
                overlapping_phones = [
                    (phone_start, phone_end)
                    for phone_start, phone_end in phone_spans
                    if phone_start < end
                    and phone_end > start
                ]

                safe_public_sequence = (
                    len(overlapping_phones) >= 2
                    and overlapping_phones[0][0] == start
                    and overlapping_phones[-1][1] == end
                    and all(
                        span in protected_phone_spans
                        for span in overlapping_phones
                    )
                    and all(
                        re.fullmatch(
                            r"[ \t]+",
                            text[left[1]:right[0]],
                        )
                        for left, right in zip(
                            overlapping_phones,
                            overlapping_phones[1:],
                        )
                    )
                    and all(
                        "-" in text[left:right]
                        or "(" in text[left:right]
                        or "." in text[left:right]
                        for left, right in overlapping_phones
                    )
                )

                if safe_public_sequence:
                    context = text[
                        max(0, start - 100):
                        min(len(text), end + 100)
                    ]

                    if not re.search(
                        r"\b(?:credit\s+card|debit\s+card|"
                        r"card\s+number|payment\s+card)\b",
                        context,
                        flags=re.IGNORECASE,
                    ):
                        continue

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
        Trusted output redaction preserves PERSON entities
        for natural conversation and applies existing
        public crisis resource exceptions.
        All other sensitive data protections remain enabled.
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
                redact_person=not is_output,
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