"""
Workflow checkpointing (US 1.1)

LangGraph saves the workflow state after every step to a checkpointer, keyed
by thread_id (= the execution id). If a run is interrupted (process restart,
crash in a node) it can be resumed from its last finished step instead of
starting over.

Settings (config/settings.py):
    WORKFLOW_CHECKPOINTER   memory (default, in-process) | sqlite
                            (backend/data/workflow_checkpoints.sqlite3, survives
                            restarts) | none
    WORKFLOW_CHECKPOINT_PATH            overrides the SQLite file location
    WORKFLOW_KEEP_COMPLETED_CHECKPOINTS keep checkpoints of finished runs
    WORKFLOW_CHECKPOINT_MAX_AGE_HOURS   delete older checkpoints on startup

Privacy: Zoe's prompt carries user context (e.g. ACE score) and `messages` is
part of the state. Checkpoints of finished runs are deleted at once; those of
failed or interrupted runs are kept so the run can be resumed, and deleted on
startup and then hourly once older than WORKFLOW_CHECKPOINT_MAX_AGE_HOURS
(default 24).
The file is git-ignored (*.sqlite3).
"""

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Tuple

from . import workflow_settings

logger = logging.getLogger(__name__)

_DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "workflow_checkpoints.sqlite3"


def keep_completed_checkpoints() -> bool:
    return bool(workflow_settings.current().workflow_keep_completed_checkpoints)


async def create_checkpointer(kind: Optional[str] = None, path: Optional[str] = None) -> Tuple[Optional[Any], Optional[Any]]:
    """
    Returns (checkpointer, closeable). `closeable` is the open DB connection
    for SQLite (close it on shutdown) and None otherwise.
    Falls back to the in-memory saver if the SQLite saver is not installed.
    """
    cfg = workflow_settings.current()
    kind = (kind or cfg.workflow_checkpointer or "memory").strip().lower()

    if kind in {"none", "off", "false", "0"}:
        logger.info("Workflow checkpointing disabled")
        return None, None

    if kind == "sqlite":
        try:
            import aiosqlite
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

            db_path = Path(path or cfg.workflow_checkpoint_path or _DEFAULT_PATH)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(str(db_path))
            saver = AsyncSqliteSaver(conn)
            await saver.setup()
            logger.info("Workflow checkpoints: SQLite at %s", db_path)
            return saver, conn
        except ImportError:
            logger.warning(
                "langgraph-checkpoint-sqlite / aiosqlite not installed; "
                "using in-memory workflow checkpoints (lost on restart)"
            )
        except Exception:
            logger.exception("Could not open SQLite checkpoint store; using in-memory checkpoints")

    if kind not in {"sqlite", "memory"}:
        logger.warning("Unknown WORKFLOW_CHECKPOINTER=%r; using in-memory checkpoints", kind)

    from langgraph.checkpoint.memory import InMemorySaver
    return InMemorySaver(), None


def _parse_ts(ts: Any) -> Optional[datetime]:
    if not isinstance(ts, str):
        return None
    try:
        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


async def prune_stale_checkpoints(checkpointer: Optional[Any], max_age_hours: Optional[float],
                                  now: Optional[datetime] = None) -> int:
    """
    Delete every run whose latest checkpoint is older than max_age_hours.
    Only failed or interrupted runs keep checkpoints, and they hold the
    prompt (user context), so they must not stay forever. Returns how many
    runs were deleted. max_age_hours of 0 or None turns this off.
    """
    if checkpointer is None or not max_age_hours or max_age_hours <= 0:
        return 0
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(hours=max_age_hours)

    latest: dict = {}
    async for item in checkpointer.alist(None):
        thread_id = (item.config or {}).get("configurable", {}).get("thread_id")
        ts = _parse_ts((item.checkpoint or {}).get("ts"))
        if thread_id is None or ts is None:
            continue
        if thread_id not in latest or ts > latest[thread_id]:
            latest[thread_id] = ts

    stale = [thread_id for thread_id, ts in latest.items() if ts < cutoff]
    for thread_id in stale:
        await checkpointer.adelete_thread(thread_id)
    if stale:
        logger.info("Deleted %d workflow checkpoint(s) older than %gh", len(stale), max_age_hours)
    return len(stale)
