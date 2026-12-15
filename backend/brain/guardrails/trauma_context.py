"""Internal request-scoped response guidance context."""

from contextvars import ContextVar

trauma_guidance_required: ContextVar[bool] = ContextVar(
    "trauma_guidance_required",
    default=False,
)
