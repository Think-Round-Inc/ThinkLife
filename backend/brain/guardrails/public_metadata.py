"""Shared allowlist-based public metadata filtering."""


def sanitize_public_metadata(agent_metadata):
    """Preserve approved public metadata without exposing raw internals."""
    import math
    from datetime import datetime

    safe_metadata = {}

    if not isinstance(agent_metadata, dict):
        return safe_metadata

    def safe_number(value):
        try:
            return (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            )
        except (ValueError, OverflowError):
            return False

    for key in (
        "confidence_score",
        "duration_seconds",
        "estimated_cost",
        "estimated_latency",
        "validation_attempts",
        "actual_cost_usd",
    ):
        value = agent_metadata.get(key)
        if safe_number(value):
            safe_metadata[key] = value

    if (
        "actual_cost_usd" in agent_metadata
        and agent_metadata["actual_cost_usd"] is None
    ):
        safe_metadata["actual_cost_usd"] = None

    latency = agent_metadata.get("latency_ms")
    if isinstance(latency, dict):
        safe_metadata["latency_ms"] = {
            key: value
            for key, value in latency.items()
            if isinstance(key, str)
            and key.isidentifier()
            and len(key) <= 80
            and safe_number(value)
        }

    plan = agent_metadata.get("execution_plan")
    if isinstance(plan, dict):
        safe_plan = {}

        if isinstance(plan.get("reasoning_applied"), bool):
            safe_plan["reasoning_applied"] = plan["reasoning_applied"]

        for key in (
            "confidence",
            "estimated_cost",
            "estimated_latency",
        ):
            if safe_number(plan.get(key)):
                safe_plan[key] = plan[key]

        planned_at = plan.get("planned_at")
        if isinstance(planned_at, str):
            try:
                datetime.fromisoformat(planned_at)
                safe_plan["planned_at"] = planned_at
            except ValueError:
                pass

        safe_metadata["execution_plan"] = safe_plan

    guardrails = agent_metadata.get("guardrails")
    if isinstance(guardrails, dict):
        safe_guardrails = {}

        for key in ("is_safe", "fallback_used"):
            if isinstance(guardrails.get(key), bool):
                safe_guardrails[key] = guardrails[key]

        failed = guardrails.get("failed_policies")
        if isinstance(failed, list):
            safe_guardrails["failed_policies"] = [
                name for name in failed
                if isinstance(name, str)
                and name.isidentifier()
                and len(name) <= 100
            ]

        if guardrails.get("schema_errors"):
            safe_guardrails["schema_errors"] = [
                "Response schema validation failed"
            ]

        safe_metadata["guardrails"] = safe_guardrails

    if isinstance(agent_metadata.get("errors"), list):
        safe_metadata["errors"] = [
            "Workflow processing issue"
            for _ in agent_metadata["errors"]
        ]

    moderation = agent_metadata.get("output_moderation")
    if moderation in ("passed", "blocked"):
        safe_metadata["output_moderation"] = moderation

    return safe_metadata
