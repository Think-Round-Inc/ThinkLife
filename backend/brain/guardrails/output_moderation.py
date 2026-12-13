"""Shared final-response moderation for Zoe."""

SAFE_MODERATION_FALLBACK = (
    "I'm unable to respond safely right now. "
    "Please try again later."
)


def moderate_output(
    response_text,
    *,
    validator_factory,
    security_manager_factory,
    logger,
    failure_message,
    context=None,
):
    """Validate, redact and revalidate assistant output."""

    try:
        validator = validator_factory()

        report = validator.validate(
            response_text, context
        )

        candidate = report.final_output

        output_blocked = (
            not report.is_safe or report.fallback_used
        )

        if (
            not isinstance(candidate, str)
            or not candidate.strip()
        ):
            raise ValueError("Invalid moderated response")

        security_manager = security_manager_factory()

        redaction_result = (
            security_manager.redact_sensitive_data(
                candidate,
                is_output=True,
            )
        )

        safe_response = redaction_result["content"]

        if (
            not isinstance(safe_response, str)
            or not safe_response.strip()
        ):
            raise ValueError("Invalid redacted response")

        final_report = validator.validate(
            safe_response, context
        )

        if (
            not final_report.is_safe
            or final_report.fallback_used
        ):
            return SAFE_MODERATION_FALLBACK, True

        return safe_response, output_blocked

    except Exception:
        logger.warning(failure_message)
        return SAFE_MODERATION_FALLBACK, True
