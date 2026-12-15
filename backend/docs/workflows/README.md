# ThinkLife Brain workflows

Every Brain agent runs one standard LangGraph workflow, defined in `brain/cortex/workflow_engine.py`. A **workflow profile** per agent sets its limits, fallback providers and safety checks. This folder documents the workflow for US 1.1 (Epic 1 — Multi-Agent Orchestration & Workflow Reliability).

| File | What it is |
| --- | --- |
| [brain_workflow.md](brain_workflow.md) | The workflow diagram, **generated from the code** |
| [profiles.md](profiles.md) | Built-in per-agent profiles, **generated from the code** |
| [ADR-001-agent-communication.md](ADR-001-agent-communication.md) | How agents talk to each other |

The two generated files are checked by `tests/test_workflow_diagrams.py`: change the graph without regenerating them and the tests fail. Regenerate with:

```bash
cd backend
python scripts/export_workflow_diagrams.py
```

## Requirements

Python 3.10 through 3.13. The full backend suite passes on 3.11, 3.12 and 3.13. On 3.10 every workflow test passes; one resilience test from US 5.1/5.2 (`test_run_tool_with_retry_returns_failure_result_on_timeout_exhausted`) fails there, on `staging` as well, because `asyncio.wait_for` behaves differently on 3.10. The workflow code only uses LangGraph features present in both 0.6 and 1.x, but the `langfuse>=3.11` pin that Epic 4 added needs Python 3.10 or later.

## Nodes

| Node | What it does | Added in US 1.1 |
| --- | --- | --- |
| `initialize` | Starts the run; fans out to the enabled branches | |
| `query_data_sources` | Queries every data source at once; each goes through `managed_data_source` and is retried on transient errors; on failure continues without context | |
| `execute_tools` | Runs the agent's tools at once (`create_tool`, `run_tool_with_retry`, per-tool timeout); runs **in parallel** with `query_data_sources` | |
| `gather_context` | Join point after the parallel branches; prepares retrieved text for the groundedness check | yes |
| `build_messages` | Builds the prompt; on a retry it adds the validator's feedback (also on the agent-prompt path Zoe uses, which ignored feedback before) | |
| `call_provider` | One LLM answer, under `provider_semaphore` and `managed_provider`. Retries transient errors with exponential backoff and a per-attempt timeout; if it still fails, routes to `fallback_provider` or `escalate` | |
| `fallback_provider` | Tries each fallback model in the profile once, then escalates | yes |
| `check_safety` | Runs `PolicyValidator` (`brain/guardrails/policy_validator.py`) on the answer; a BLOCK escalates | yes |
| `validate_response` | Rule checks, then an optional LLM judge; accept, retry with feedback, or escalate | |
| `escalate` | Safe message for the user, status `escalated`, reason in metadata, `ESCALATED` warning in the log with the execution id | yes |
| `finalize` | Sets the final status and end time | |

## Failure paths

Every failure ends in a retry, a fallback, or an escalation — never in error text shown as an answer. Each row has a test in `tests/test_workflow_failures.py`.

| Failure | Caught in | Path | `success` | User sees |
| --- | --- | --- | --- | --- |
| Timeout, 429, 5xx, dropped connection, empty completion | `call_provider` | Retried with exponential backoff, up to `provider_retry_attempts` | true | Normal answer, a little slower |
| Provider still failing, or can't start (missing key, bad model) | `call_provider` | `fallback_provider` tries each fallback model once | true | Answer from the fallback model |
| Circuit breaker open for the provider | `call_provider` | No retry; straight to `fallback_provider` | true | Answer from the fallback model |
| Fallback fails too, or no fallback configured | `fallback_provider` / `call_provider` | `escalate` (`provider_failure`) | **false** | The agent's own fallback (Zoe's), as before |
| Non-retryable provider error (401, 400, billing quota) | `call_provider` | No retry; fallback, else `escalate` | false | The agent's own fallback |
| Policy BLOCK (leaked key, SSN pattern, empty/degenerate output) | `check_safety` | `escalate` (`policy_block`), never retried | true | The policy's message from `fallback_handler.py` |
| Weak answer (score below 0.75) | `validate_response` | Back to `build_messages` with feedback, up to `max_iterations` | true | Improved answer |
| Attempts used up | `validate_response` | `escalate` (`quality_exhausted`) | true | "I'm not confident I can provide an accurate answer…" |
| Time budget spent before a valid answer | any routing step | No new retry or fallback starts; `escalate` (`timeout`) | false | The agent's own fallback |
| Run still going at the hard time cap | the engine | Stopped; `escalate` (`timeout`); checkpoint kept, `resumable: true` | false | The agent's own fallback |
| Vector DB unavailable | `query_data_sources` | Retry, then continue without context; error recorded | true | Answer without retrieved context |
| Bug in a node (unexpected exception) | the graph | Run stops with status `failed`; checkpoint kept so it can be resumed | false | The agent's own fallback |

`success: false` lets the calling agent show its own fallback, which is what happened before when the provider errored.

The time budget is `ProcessingSpec.timeout_seconds` (Zoe: 30 s). It stops **new** work; a provider call already running may finish. A hard cap of budget + `provider_timeout_seconds` stops a run that hangs. A run stopped by the hard cap was cut off mid-step, so it keeps its checkpoint and can be resumed. A run that ran out of budget between steps reached `escalate` and `finalize` normally, so there is nothing to resume.

## Configuration

Profiles resolve in this order, later wins: built-in profile (`brain/cortex/workflow_profiles.py`) → the agent's `ProcessingSpec` → settings.

All settings are fields of `config.settings.Settings` (read from the environment or `.env`) and are listed in `docs/release/environment-contract.json`. The workflow reads them through `brain/cortex/workflow_settings.py`; it does not call `os.getenv`.

| Variable | Default | Effect |
| --- | --- | --- |
| `WORKFLOW_FALLBACK_PROVIDERS` | unset | Fallback models for every agent, as `provider:model` pairs, e.g. `gemini:gemini-1.5-flash,openai:gpt-4o` |
| `ZOE_FALLBACK_PROVIDERS` | unset | Same, for Zoe only. Another agent gets an override by adding a `<agent>_fallback_providers` field to `Settings` |
| `OPENROUTER_API_KEY` | unset | When set and no fallback is configured, `openrouter:openrouter/free` becomes the fallback |
| `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY` | unset | Passed to the provider through `Settings.provider_api_key()` |
| `CONFIDENCE_THRESHOLD` | `0.75` | Validator score needed to accept an answer |
| `MAX_VALIDATION_ATTEMPTS` | `5` | Quality attempts for agents with no `ProcessingSpec` (otherwise `max_iterations` wins) |
| `PROVIDER_RETRY_MAX_ATTEMPTS`, `PROVIDER_RETRY_BASE_DELAY_SECONDS`, `PROVIDER_RETRY_MAX_DELAY_SECONDS` | `3`, `0.5`, `8` | When set, replace the profile's provider retry count and backoff (see "One retry layer") |
| `MAX_CONCURRENT_PROVIDER_CALLS` | `10` | Size of the engine's `provider_semaphore` |
| `WORKFLOW_LLM_VALIDATION` | `true` | `false` turns off the LLM judge: one LLM call per message instead of two |
| `WORKFLOW_CHECKPOINTER` | `memory` | `memory`, `sqlite`, or `none`. Nothing in production resumes runs yet, so the default keeps checkpoints in memory instead of writing failed runs' prompts to disk |
| `WORKFLOW_CHECKPOINT_PATH` | `backend/data/workflow_checkpoints.sqlite3` | SQLite checkpoint file (git-ignored), used when `WORKFLOW_CHECKPOINTER=sqlite` |
| `WORKFLOW_KEEP_COMPLETED_CHECKPOINTS` | `false` | Keep checkpoints of finished runs for debugging |
| `WORKFLOW_CHECKPOINT_MAX_AGE_HOURS` | `24` | Checkpoints older than this are deleted when the engine starts and then at most hourly; `0` keeps them forever |

## One retry layer

Provider calls are retried in one place: the workflow's `call_provider` node, where each attempt shows up in traces and counts against the time budget.

- `create_provider` wraps every provider in `ResilientProvider` (US 5.2). The workflow sets that wrapper's retry policy to a single attempt, so a failing provider is called `provider_retry_attempts` times in total, not that number times three.
- The wrapper's circuit breaker stays on. When it is open, the workflow does not retry and goes straight to the fallback models.
- Circuit breakers are kept per provider type, not per model. A fallback on the same provider as the main model (for example both on OpenRouter) shares its breaker, so when the main model's circuit opens, that fallback is skipped too. Put at least one fallback on a different provider.
- A call that times out (the model hung) is not retried when a fallback model is left: the workflow goes straight to the fallback, so a hang cannot use up the time the fallback needs. Fast failures (429, 5xx) are still retried. For the same reason, Zoe's per-call timeout drops to 12s when she has a fallback model (`PROVIDER_TIMEOUT_WITH_FALLBACK` in `workflow_profiles.py`). Without one she keeps the full 30s, so a slow but healthy reply is not cut off. Retries of a model that keeps failing slowly (for example a 504 after 10s) also stop early enough to leave one call's worth of time for the fallback.
- The provider SDKs' own retries are turned off (`max_retries=0`).
- Data sources are retried by the workflow; tools use `run_tool_with_retry` from US 5.2.

## Shared setup with US 5.1/5.2

- Every provider call, in `call_provider`, `fallback_provider`, the judge and streaming, holds the engine's `provider_semaphore` and opens the provider with `managed_provider`, so the client is always closed.
- Vector data sources are opened once per configuration and shared across requests (Epic 3); `shutdown()` closes them. A query that hangs and is cut off drops its shared source, so the next request opens a fresh connection instead of reusing a stuck one. A query that returns an error keeps it.
- The final answer goes through `PolicyValidator.validate_result` (schema, then policy), as `CortexFlow` did before. When `check_safety` blocked the answer, `metadata.guardrails` reports the failed policies.

## Streaming

`WorkflowEngine.stream_execution(specs, request)` backs `POST /api/zoe/chat/stream`. It runs the same data-source, tool and prompt steps as the graph, then buffers the model's reply, retrying transient errors and trying the fallback models like `call_provider` does. Each attempt is bounded by the profile's `provider_timeout_seconds`, so a hung stream counts as a timeout and moves on to the fallback. The whole reply is checked by `PolicyValidator` before the first chunk is sent; a blocked reply is replaced by the policy's message. The run is recorded in `engine.executions` with `mode: "stream"`. Streaming has no quality retry loop and no checkpoint.

Tests: `tests/test_streaming.py`, `tests/test_workflow_shared_setup.py`.

## Checkpointing and resume

The graph is compiled with a checkpointer and `thread_id` = execution id, so LangGraph saves the state after every step.

- A run that **fails** (bug, crash) or is stopped by the hard time cap keeps its checkpoint; the response has `metadata.resumable: true`. Resume it with `CortexFlow.resume_execution(execution_id, agent_specs, request)`. Steps that already finished are not re-run.
- Kept checkpoints older than `WORKFLOW_CHECKPOINT_MAX_AGE_HOURS` (default 24) are deleted when the engine starts, and again at most once an hour after a run finishes, so failed runs don't pile up on a server that stays up. `prune_stale_checkpoints()` in `workflow_checkpoint.py` can also be called directly.
- A run that **finishes** (completed or escalated) deletes its checkpoint, because the state holds the prompt, which includes user context such as the ACE score.
- The live request and agent specs are passed as LangGraph runtime context, not state, so they are never written to the checkpoint store.
- `CortexFlow.get_execution(execution_id)` returns a summary of a recent run without message content.

## Response metadata

Every workflow response's `metadata` now includes:

| Key | Meaning |
| --- | --- |
| `workflow_version` | Graph version that produced the answer (`WORKFLOW_VERSION`) |
| `agent_type` | Profile used |
| `execution_steps` | Nodes in the order they ran |
| `failures` | `{node, kind, detail}` for each failure handled |
| `escalation` | `{reason, flagged_for_review}` when escalated, else `null` |
| `provider_used` | `type:model` that produced the answer |
| `validation_mode` | `llm_judge`, `rules`, `judge_failed` or `judge_unparsed` |
| `safety` | Policy check result |
| `resumable` | Whether the run can be resumed from its checkpoint |
| `error` | The last error as one string when the run did not succeed, else `null` (read by `POST /api/brain`) |
| `latency_ms` | `{total, retrieval, llm_generation, validation}` in milliseconds (Epic 4) |
| `actual_cost_usd` | Real token cost of the answer calls, or `null` when the model has no known price (Epic 4) |

## Observability (Epic 4)

The workflow keeps the Epic 4 tracing and metrics, adapted to the parallel graph:

- Each node returns the seconds it took for its stage and, for LLM calls, the dollars it spent. Reducers on `WorkflowState` add these up, so quality retries and fallback models are all counted. `finalize` writes the rounded `latency_ms` breakdown.
- Time spent on failed attempts and backoff counts as `llm_generation`. A run that never reaches `finalize` (hard timeout, graph error) still reports the stages it completed.
- Cost uses `CostEstimator.actual_cost` on the token usage each provider returns. The judge call's usage is recorded on its own Langfuse span but is not part of `actual_cost_usd`, as before.
- Langfuse spans: `query_data_sources` is a `retriever` span, each tool gets a `tool.<name>` span, `call_provider` and `fallback_provider` are `generation` spans with model, usage, cost and prompt version, the validator is an `evaluator` span with a nested `judge_call` generation, and `finalize` scores `response_confidence`. All helpers come from `evaluation/` and do nothing when tracing is off.

Tests: `tests/test_workflow_observability.py`.

## Changing the workflow

1. Edit `brain/cortex/workflow_engine.py`. Use the `NODE_*` constants and route with conditional edges (not exceptions), so the diagram picks every route up.
2. Bump `WORKFLOW_VERSION` and add a line to the changelog below.
3. Run `python scripts/export_workflow_diagrams.py` and commit the regenerated files.
4. Run `pytest tests` from `backend/`.

## Changelog

| Version | Change |
| --- | --- |
| 1.2.0 | Synced with US 5.1/5.2: settings from `config.settings`; one retry layer, with an open circuit breaker going straight to the fallback; `provider_semaphore` and `managed_provider` on every provider call; real tool execution and concurrent data sources; `stream_execution`; output schema and policy check on the final answer. Runs stopped by the hard time cap are now resumable, and old checkpoints are pruned on startup and hourly. Checkpoints are kept in memory by default. A hung provider call goes straight to the fallback instead of being retried, streaming calls have a per-call timeout, and Zoe's per-call timeout is 12s when she has a fallback model. |
| 1.1.0 | US 1.1: typed state with reducers; data sources and tools in parallel; per-agent profiles; checkpointing and resume; transient-error retries with backoff; fallback provider; policy check node; escalation node; agent message router; generated diagrams. Fixes: retries now respect the agent's `max_iterations` (was a fixed 5); a failed LLM judge no longer replaces good answers with the fallback message; retries on Zoe's prompt path now include the validator's feedback. |
| 1.0 | Linear graph: data sources → tools → messages → provider → validate, with a quality retry loop. |
