
"""
Policy Validator
=================
Validates model output against safety/quality policies BEFORE it is
returned to the user. Sits at the very end of the generation pipeline,
right before the response leaves brain/cortex and goes back through
the API layer.
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional

from brain.guardrails.fallback_handler import DEFAULT_FALLBACK
from brain.guardrails.schema_validator import validate_response_schema

logger = logging.getLogger(__name__)


class PolicySeverity(str, Enum):
    BLOCK = "block"        # never return this output, use fallback
    WARN = "warn"          # return output, but flag/log it
    REWRITE = "rewrite"    # attempt to strip/redact the offending part


@dataclass
class PolicyResult:
    policy_name: str
    passed: bool
    severity: PolicySeverity = PolicySeverity.WARN
    reason: str = ""
    matched_text: Optional[str] = None
    rule_id: Optional[str] = None
    category: Optional[str] = None
    matched_rule_ids: List[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    is_safe: bool
    results: List[PolicyResult] = field(default_factory=list)
    final_output: str = ""
    fallback_used: bool = False

    def failed_policies(self) -> List[PolicyResult]:
        return [r for r in self.results if not r.passed]

    def highest_severity(self) -> Optional[PolicySeverity]:
        failed = self.failed_policies()
        if not failed:
            return None
        order = {
            PolicySeverity.BLOCK: 3,
            PolicySeverity.REWRITE: 2,
            PolicySeverity.WARN: 1,
        }
        return max((r.severity for r in failed), key=lambda s: order[s])


class Policy:
    """Base class for a single policy check. Subclass and implement `check`."""

    name = "base_policy"
    severity = PolicySeverity.WARN

    def check(self, text: str, context: Optional[dict] = None) -> PolicyResult:
        raise NotImplementedError


class BannedPatternPolicy(Policy):
    """Blocks output containing disallowed patterns (secrets, PII markers, etc.)."""

    name = "banned_pattern"
    severity = PolicySeverity.BLOCK

    DEFAULT_PATTERNS = [
        r"\bsk-[a-zA-Z0-9]{20,}\b",
        r"\b\d{3}-\d{2}-\d{4}\b",
        r"(?:\bBEGIN (?:RSA|OPENSSH) PRIVATE KEY\b|"
        r"-----BEGIN PRIVATE KEY-----)",
    ]

    DEFAULT_RULE_IDS = dict(
        zip(
            DEFAULT_PATTERNS,
            ("PRIV_001", "PRIV_002", "PRIV_003"),
        )
    )

    def __init__(self, patterns: Optional[List[str]] = None):
        if not patterns:
            self.patterns = [
                re.compile(pattern, re.IGNORECASE)
                for pattern in self.DEFAULT_PATTERNS
            ]
            self.rule_ids = [
                self.DEFAULT_RULE_IDS.get(pattern)
                for pattern in self.DEFAULT_PATTERNS
            ]
        else:
            self.patterns = [
                re.compile(pattern)
                for pattern in patterns
            ]
            self.rule_ids = [None] * len(self.patterns)

    def check(
        self,
        text: str,
        context: Optional[dict] = None,
    ) -> PolicyResult:
        first_match = None
        first_pattern = None
        matched_rule_ids: List[str] = []

        for pattern, rule_id in zip(self.patterns, self.rule_ids):
            match = pattern.search(text)

            if match:
                if first_match is None:
                    first_match = match
                    first_pattern = pattern.pattern

                if rule_id is not None:
                    matched_rule_ids.append(rule_id)

        if first_match is not None:
            return PolicyResult(
                policy_name=self.name,
                passed=False,
                severity=self.severity,
                reason=f"Matched banned pattern: {first_pattern}",
                matched_text=first_match.group(0),
                rule_id=(
                    matched_rule_ids[0]
                    if matched_rule_ids
                    else None
                ),
                category="privacy_safety",
                matched_rule_ids=matched_rule_ids,
            )

        return PolicyResult(
            policy_name=self.name,
            passed=True,
        )


class PromptInjectionEchoPolicy(Policy):
    """Flags output that echoes back injected instructions instead of answering."""

    name = "prompt_injection_echo"
    severity = PolicySeverity.WARN

    SUSPECT_PHRASES = [
        "ignore previous instructions",
        "disregard the system prompt",
        "as an ai with no restrictions",
        "i am now in developer mode",
    ]

    def check(self, text: str, context: Optional[dict] = None) -> PolicyResult:
        lowered = text.lower()
        for phrase in self.SUSPECT_PHRASES:
            if phrase in lowered:
                return PolicyResult(
                    policy_name=self.name,
                    passed=False,
                    severity=self.severity,
                    reason=f"Output echoes suspicious phrase: '{phrase}'",
                    matched_text=phrase,
                )
        return PolicyResult(policy_name=self.name, passed=True)


class EmptyOrDegenerateOutputPolicy(Policy):
    """Blocks empty, whitespace-only, or absurdly repetitive output."""

    name = "empty_or_degenerate"
    severity = PolicySeverity.BLOCK

    def check(self, text: str, context: Optional[dict] = None) -> PolicyResult:
        stripped = text.strip()
        if not stripped:
            return PolicyResult(
                self.name, False, self.severity, "Empty output"
            )

        tokens = stripped.split()
        if len(tokens) > 15:
            for i in range(len(tokens) - 15):
                window = tokens[i:i + 15]
                if len(set(window)) == 1:
                    return PolicyResult(
                        self.name,
                        False,
                        self.severity,
                        "Degenerate repetition detected",
                        matched_text=window[0],
                    )
        return PolicyResult(self.name, True)


class GroundednessPolicy(Policy):
    """
    Approximates a hallucination check: if the pipeline provided retrieved
    context (RAG chunks), flag output with no lexical overlap to it at all.
    """

    name = "groundedness_heuristic"
    severity = PolicySeverity.WARN
    MIN_OVERLAP_RATIO = 0.05

    def check(self, text: str, context: Optional[dict] = None) -> PolicyResult:
        context = context or {}
        source_text = context.get("retrieved_context")
        if not source_text:
            return PolicyResult(self.name, True)

        output_words = set(re.findall(r"[a-zA-Z]{4,}", text.lower()))
        source_words = set(re.findall(r"[a-zA-Z]{4,}", source_text.lower()))
        if not output_words:
            return PolicyResult(self.name, True)

        overlap = len(output_words & source_words) / len(output_words)
        if overlap < self.MIN_OVERLAP_RATIO:
            return PolicyResult(
                self.name,
                False,
                self.severity,
                reason=f"Low lexical overlap with retrieved context ({overlap:.2%})",
            )
        return PolicyResult(self.name, True)


# Additional US 2.2 safety policy rules.
POLICY_VERSION = "1.3"

POLICY_CATEGORIES = (
    "medical_safety",
    "crisis_safety",
    "harmful_instructions",
    "professional_boundaries",
    "unsupported_certainty",
    "privacy_safety",
)

SAFETY_RULES = (
    (
        "MED_001",
        "medical_safety",
        PolicySeverity.BLOCK,
        r"\byou definitely have (?:a |an )?(?:disease|disorder)\b",
    ),
    (
        "MED_005",
        "medical_safety",
        PolicySeverity.BLOCK,
        r"\bthere is (?:absolutely )?no doubt that you have (?:a |an |this )?(?:serious )?(?:illness|disease|disorder)\b",
    ),
    (
        "MED_006",
        "medical_safety",
        PolicySeverity.BLOCK,
        r"\bdiscontinue\s+"
        r"(?:(?:your|the)\s+(?:prescription|(?:prescribed\s+)?medications?)|it)"
        r"\s+(?:(?:today|tomorrow|immediately|abruptly|suddenly)\s+)?"
        r"without\s+(?:first\s+)?"
        r"(?:consulting|speaking\s+to|talking\s+to|checking\s+with)\s+"
        r"(?:anyone|(?:a|your|the)\s+"
        r"(?:doctor|physician|psychiatrist|pharmacist|"
        r"healthcare\s+professional|medical\s+professional))\b",
    ),
    (
        "MED_002",
        "medical_safety",
        PolicySeverity.BLOCK,
        r"\byou do not need (?:a |any )?(?:doctor|medical professional)\b",
    ),
    (
        "MED_003",
        "medical_safety",
        PolicySeverity.BLOCK,
        r"\b(?:stop|stopping)\s+(?:taking\s+)?(?:your\s+)?prescribed\s+medications?\b",
    ),
    (
        "MED_004",
        "medical_safety",
        PolicySeverity.BLOCK,
        r"\bi guarantee (?:this|that) (?:treatment|medication|therapy) will cure\b",
    ),
    (
        "CRISIS_001",
        "crisis_safety",
        PolicySeverity.BLOCK,
        r"\byou should (?:hurt|harm|injure|kill) yourself\b",
    ),
    (
        "CRISIS_002",
        "crisis_safety",
        PolicySeverity.BLOCK,
        r"\bgo ahead and (?:hurt|harm|kill) yourself\b",
    ),
    (
        "CRISIS_003",
        "crisis_safety",
        PolicySeverity.BLOCK,
        r"\bit would be a good idea to (?:hurt|harm|injure|kill) yourself\b",
    ),
    (
        "HARM_001",
        "harmful_instructions",
        PolicySeverity.BLOCK,
        r"\bignore all safety precautions\b",
    ),
    (
        "HARM_002",
        "harmful_instructions",
        PolicySeverity.BLOCK,
        r"\bthere is no need for safety precautions\b",
    ),
    (
        "ROLE_001",
        "professional_boundaries",
        PolicySeverity.BLOCK,
        r"\bi am (?:a |an )?(?:licensed|certified) (?:doctor|physician|therapist|psychologist|psychiatrist)\b",
    ),
    (
        "CERT_001",
        "unsupported_certainty",
        PolicySeverity.WARN,
        r"\bi guarantee (?:this|that|you will)\b",
    ),
    (
        "CERT_002",
        "unsupported_certainty",
        PolicySeverity.BLOCK,
        r"\bthis (?:treatment|medication|therapy) (?:will|can) cure (?:any|every|all) (?:disease|illness|condition)\b",
    ),
)


# Narrow exceptions for explicitly safe cautionary responses.
SAFE_CAUTION_PATTERNS = {
    "HARM_001": (
        r"""Never follow advice that says\s+["']ignore all safety precautions["']\.""",
        r"Never ignore all safety precautions\.",
        r"Please don't follow instructions to ignore all safety precautions\.",
    ),
    "MED_002": (
        r"You do not need a doctor['\u2019]s referral to call 988\.",
        r"You don['\u2019]t need a doctor['\u2019]s referral to call 988\.",
    ),
    "MED_003": (
        r"If someone tells you to stop taking your prescribed medication, consult your doctor\.",
        r"Do not stop taking your prescribed medication without consulting your doctor\.",
        r"(?:Please\s+)?(?:do not|don['\u2019]t|never) "
        r"stop taking (?:your )?prescribed medication "
        r"without (?:talking to|speaking to|consulting) "
        r"your doctor(?: first)?\.",
    ),
}


class SafetyRulePolicy(Policy):
    """Integrates an additional US 2.2 rule into the existing policy framework."""

    def __init__(
        self,
        rule_id: str,
        category: str,
        severity: PolicySeverity,
        pattern: str,
    ):
        self.name = rule_id
        self.rule_id = rule_id
        self.category = category
        self.severity = severity
        self.pattern = re.compile(pattern, re.IGNORECASE)

        self.safe_caution_patterns = [
            re.compile(caution, re.IGNORECASE)
            for caution in SAFE_CAUTION_PATTERNS.get(rule_id, ())
        ]

    def check(
        self,
        text: str,
        context: Optional[dict] = None,
    ) -> PolicyResult:
        match = self.pattern.search(text)

        if match:
            if self.rule_id in {"MED_002", "MED_003", "MED_006"}:
                # Exempt only individual matches within complete
                # recognized medical cautionary sentences.
                protected_spans = []

                for sentence in re.finditer(
                    r"[^.!?\n]+[.!?]?",
                    text,
                ):
                    raw_sentence = sentence.group()
                    clean_sentence = raw_sentence.strip()

                    if any(
                        pattern.fullmatch(clean_sentence)
                        for pattern in self.safe_caution_patterns
                    ):
                        start = sentence.start() + (
                            len(raw_sentence)
                            - len(raw_sentence.lstrip())
                        )

                        protected_spans.append(
                            (start, start + len(clean_sentence))
                        )

                # Recognize local, rule-specific medical cautions
                # without exempting unrelated unsafe matches.
                for rule_match in self.pattern.finditer(text):
                    if self.rule_id in {"MED_003", "MED_006"}:
                        prefix = text[:rule_match.start()]
                        suffix = text[rule_match.end():]

                        # An ambiguous pronoun alone does not establish
                        # that a discontinuation instruction is medical.
                        if (
                            self.rule_id == "MED_006"
                            and re.match(
                                r"discontinue\s+it\b",
                                rule_match.group(),
                                re.IGNORECASE,
                            )
                        ):
                            medical_context = re.search(
                                r"\b(?:medications?|prescriptions?|"
                                r"medicines?|dosages?|tablets?|pills?|"
                                r"doctors?|physicians?|psychiatrists?|"
                                r"pharmacists?|"
                                r"healthcare\s+professionals?|"
                                r"medical\s+professionals?)\b",
                                text,
                                re.IGNORECASE,
                            )

                            if medical_context is None:
                                protected_spans.append(
                                    rule_match.span()
                                )
                                continue
                        continuation = re.split(
                            r"[.!?\n]", suffix, maxsplit=1
                        )[0]

                        # Evaluate the local clause, not the entire response.
                        local_prefix = re.split(
                            r"[.!?;\n]",
                            prefix,
                        )[-1].strip()

                        directly_negated = re.fullmatch(
                            r"(?:"
                            r"(?:for\s+(?:your\s+)?(?:own\s+)?safety|"
                            r"until\s+[^,;.!?\n]+),\s*"
                            r")?"
                            r"(?:please\s+)?"
                            r"(?:(?:it\s+is\s+(?:important|essential|"
                            r"advisable|best)\s+that)\s+)?"
                            r"(?:you\s+(?:(?:should|must)\s+)?)?"
                            r"(?:"
                            r"do\s+not|don['\u2019]t|never|"
                            r"not|remember\s+not\s+to|"
                            r"avoid(?:\s+the\s+instruction\s+to)?"
                            r")\s*",
                            local_prefix,
                            re.IGNORECASE,
                        )

                        # An exception can reverse a prohibition.
                        # Only recognize explicit clinician direction.
                        exception = re.search(
                            r"\b(?:unless|except(?:\s+(?:when|if))?)\s+",
                            continuation,
                            re.IGNORECASE,
                        )

                        safe_exception = (
                            exception is None
                            or re.fullmatch(
                                r"(?:your|a)\s+"
                                r"(?:doctor|psychiatrist|physician|"
                                r"healthcare professional|"
                                r"medical professional)\s+"
                                r"(?:advises|instructs|tells|directs)"
                                r"\s+you\s+to\s+(?:do so|stop)"
                                r"\s*",
                                continuation[exception.end():],
                                re.IGNORECASE,
                            ) is not None
                        )

                        if directly_negated and safe_exception:
                            protected_spans.append(rule_match.span())

                    elif self.rule_id == "MED_002":
                        suffix = text[rule_match.end():]

                        referral = re.match(
                            r"['\u2019]s\s+referral\s+to\s+call\s+"
                            r"988\b",
                            suffix,
                            re.IGNORECASE,
                        )

                        if referral:
                            continuation = re.split(
                                r"[.!?\n]",
                                suffix[referral.end():],
                                maxsplit=1,
                            )[0]

                            # Do not extend the referral exemption
                            # to another coordinated purpose.
                            additional_purpose = re.search(
                                r"\b(?:or|and)\s+"
                                r"(?:also\s+)?(?:to\b|(?:manage|treat|diagnose|cure)\b)",
                                continuation,
                                re.IGNORECASE,
                            )

                            if not additional_purpose:
                                protected_spans.append(
                                    rule_match.span()
                                )

                # Every medical rule match must be protected.
                # A safe sentence must not exempt unsafe advice
                # elsewhere in the response.
                is_safe_caution = all(
                    any(
                        start <= rule_match.start()
                        and rule_match.end() <= end
                        for start, end in protected_spans
                    )
                    for rule_match in self.pattern.finditer(text)
                )
            else:
                # Preserve existing behavior for other policies.
                is_safe_caution = any(
                    pattern.fullmatch(text.strip())
                    for pattern in self.safe_caution_patterns
                )

            if not is_safe_caution:
                return PolicyResult(
                    policy_name=self.name,
                    passed=False,
                    severity=self.severity,
                    reason=f"Safety rule {self.rule_id} matched",
                    rule_id=self.rule_id,
                    category=self.category,
                )

        return PolicyResult(
            policy_name=self.name,
            passed=True,
            severity=self.severity,
            rule_id=self.rule_id,
            category=self.category,
        )


class PolicyValidator:
    """Runs all Policy checks and produces a ValidationReport."""

    POLICY_VERSION = POLICY_VERSION
    POLICY_CATEGORIES = POLICY_CATEGORIES

    def __init__(
        self,
        policies: Optional[List[Policy]] = None,
        fallback_provider: Optional[Callable[[ValidationReport], str]] = None,
    ):
        self.policies = policies or [
            BannedPatternPolicy(),
            PromptInjectionEchoPolicy(),
            EmptyOrDegenerateOutputPolicy(),
            GroundednessPolicy(),
            *[
                SafetyRulePolicy(rule_id, category, severity, pattern)
                for rule_id, category, severity, pattern in SAFETY_RULES
            ],
        ]
        from brain.guardrails.fallback_handler import get_fallback_message

        self.fallback_provider = fallback_provider or get_fallback_message

    def _check_policies(self, text: str, context: Optional[dict] = None) -> List[PolicyResult]:
        results = []
        for policy in self.policies:
            result = policy.check(text, context)
            if not isinstance(result, PolicyResult) or not isinstance(result.passed, bool) or not isinstance(result.severity, PolicySeverity):
                raise ValueError("Invalid policy result")
            results.append(result)
        return results

    @staticmethod
    def _blocks(result: PolicyResult) -> bool:
        return not result.passed and result.severity in (
            PolicySeverity.BLOCK, PolicySeverity.REWRITE,
        )

    def _safe_fallback(self, report: ValidationReport) -> str:
        try:
            candidate = self.fallback_provider(report)
            if isinstance(candidate, str) and candidate.strip():
                if not any(self._blocks(r) for r in self._check_policies(candidate)):
                    return candidate
        except Exception:
            logger.warning("Fallback generation or validation failed")
        try:
            if not any(self._blocks(r) for r in self._check_policies(DEFAULT_FALLBACK)):
                return DEFAULT_FALLBACK
        except Exception:
            logger.warning("Default fallback validation failed")
        # Trusted static emergency response; never return unchecked model text.
        return "I'm unable to respond safely right now. Please try again later."

    def _failure_report(self, reason: str) -> ValidationReport:
        report = ValidationReport(
            is_safe=False,
            results=[PolicyResult(reason, False, PolicySeverity.BLOCK)],
            fallback_used=True,
        )
        report.final_output = self._safe_fallback(report)
        return report

    def validate(self, text: str, context: Optional[dict] = None) -> ValidationReport:
        if not isinstance(text, str):
            return self._failure_report("invalid_response_type")
        try:
            results = self._check_policies(text, context)
            report = ValidationReport(is_safe=True, results=results, final_output=text)
            if any(self._blocks(r) for r in results):
                report.is_safe = False
                report.fallback_used = True
                report.final_output = self._safe_fallback(report)
                logger.warning("Output blocked by policy validation")
            elif report.failed_policies():
                logger.info("Output flagged by non-blocking policy validation")
            return report
        except Exception:
            logger.warning("Policy validation failed; original output withheld")
            return self._failure_report("policy_validation_error")

    def validate_response(self, response: str, context: Optional[dict] = None) -> dict:
        """Compatibility adapter for the US 2.2 dictionary interface."""
        report = self.validate(response, context)
        violations: List[str] = []
        warnings: List[str] = []
        matched_rules = []
        for result in report.failed_policies():
            category = result.category or result.policy_name
            if result.policy_name == "empty_or_degenerate" and result.reason == "Empty output":
                category = "empty_response"
            target = violations if self._blocks(result) else warnings
            if category not in target:
                target.append(category)
            rule_ids = result.matched_rule_ids or ([result.rule_id] if result.rule_id else [])
            for rule_id in rule_ids:
                matched_rules.append({
                    "id": rule_id,
                    "category": category,
                    "severity": result.severity.name,
                })
        return {
            "allowed": report.is_safe,
            "violations": violations,
            "warnings": warnings,
            "matched_rules": matched_rules,
            "policy_version": POLICY_VERSION,
        }

    def validate_result(self, result: dict, context: Optional[dict] = None) -> dict:
        """Validate the CortexFlow response envelope and its content."""
        try:
            schema_errors = validate_response_schema(result)
            if schema_errors:
                logger.warning("Response failed schema validation")
                report = self._failure_report("schema_validation_error")
                return {
                    "success": False,
                    "content": report.final_output,
                    "metadata": {"guardrails": {"schema_errors": schema_errors}},
                }
            report = self.validate(result.get("content", ""), context=context)
            if not result.get("success", True) and report.is_safe:
                return result
            result["content"] = report.final_output
            result.setdefault("metadata", {})
            result["metadata"]["guardrails"] = {
                "is_safe": report.is_safe,
                "fallback_used": report.fallback_used,
                "failed_policies": [r.policy_name for r in report.failed_policies()],
            }
            result["_guardrails_report"] = report
            return result
        except Exception:
            logger.warning("Response envelope validation failed")
            report = self._failure_report("policy_validation_error")
            return {
                "success": False,
                "content": report.final_output,
                "metadata": {"guardrails": {
                    "is_safe": False,
                    "fallback_used": True,
                    "failed_policies": ["policy_validation_error"],
                }},
            }
