# US1.2: Structured Agent Reasoning Patterns

**Epic:** User Story 1.2
**Author:** Feifan Li  
**Branch:** `Feifan` 
**PR:** 

## User story

As a product owner, I want structured agent reasoning patterns so that responses are consistent and policy-aligned.

## Summary of changes

* Evaluated and documented Plan-and-Execute, ReAct and Self-Ask, including reproducible offline comparisons. Zoe uses Plan-and-Execute by default; the other two are server-configured, bounded retrieval patterns.
* Introduced an immutable, versioned `ReasoningTemplate` (`thinklife.reasoning.v1`) that separates the current request, agent persona, policy instructions, conversation history and contextual evidence.
* Implemented short-term memory (five complete recent turns) and contextual memory (up to two relevant older user statements), scoped by session, user and application. ZoeService and ZoeAgent share one conversation store.
* Composed a reusable LangChain Expression Language (LCEL) response chain and integrated it into the existing LangGraph workflow, retaining the existing Cortex execution strategies and provider interfaces.
* Added request validation and mandatory pre-generation checks, including synchronous/asynchronous custom hooks. Retained output guardrails and bounded quality retries; failed drafts and fallback responses are not saved to history.

## Files touched

Paths are relative to the repository root. This implementation changes 21 files and adds 6; no files are deleted.

| File | Change | Why |
| --- | --- | --- |
| `backend/brain/specs/reasoning_specs.py` | Changed | Define supported reasoning patterns and the immutable response template. |
| `backend/brain/specs/workflow_specs.py` | Changed | Add pattern selection and required-evidence settings to `ProcessingSpec`. |
| `backend/brain/specs/__init__.py` | Changed | Export the new reasoning types. |
| `backend/brain/cortex/evidence.py` | New | Implement bounded pattern-specific retrieval and explicitly configured tool execution. |
| `backend/brain/cortex/memory.py` | New | Select recent conversation pairs, relevant older statements, preferences and safe excerpts. |
| `backend/brain/cortex/generation.py` | New | Implement request checks, pre-generation hooks, shared LCEL prompt and provider adapter. |
| `backend/brain/cortex/workflow_engine.py` | Changed | Orchestrate preparation, generation, policy validation, quality review and bounded retries. |
| `backend/brain/cortex/cortex.py` | Changed | Route existing execution strategies through the common workflow and preserve result metadata. |
| `backend/agents/zoe/conversation_manager.py` | Changed | Scope and bound conversation storage; prevent stale in-flight writes after clearing. |
| `backend/agents/zoe/helpers.py` | Changed | Construct user context consistently for Zoe requests. |
| `backend/agents/zoe/zoe_core.py` | Changed | Prepare persona/context using scoped conversation history. |
| `backend/agents/zoe/zoe_service.py` | Changed | Share the plugin's ZoeCore and expose scoped history operations. |
| `backend/plugins/zoe_agent.py` | Changed | Configure reasoning and retrieval; commit one accepted conversation turn. |
| `backend/main.py` | Changed | Align chat routes and history/delete routes with owner, session and application scope. |
| `backend/brain/data_sources/vector_db.py` | Changed | Use explicitly selected Chroma collections and supported retrieval configuration. |
| `backend/brain/tools/tavily_search.py` | Changed | Run synchronous search SDK work off the async event loop. |
| `backend/requirements.txt` | Changed | Declare the direct `langchain-core` dependency. |
| `backend/tests/test_us12_reasoning.py` | New | Test patterns, templates, retrieval, LCEL, hooks, retries and provider handling. |
| `backend/tests/test_us12_zoe.py` | New | Test Zoe routes, shared history, isolation, configuration and failed-response handling. |
| `pytest.ini` | New | Configure the backend import path for repository-root tests. |
| `backend/README.md` | Changed | Link US1.2 architecture and test instructions. |
| `backend/docs/LANGCHAIN_AGENT_PATTERNS_THINKLIFE.md` | Changed | Document the three patterns, decision matrix and offline call counts. |
| `backend/docs/CORTEX_REASONING_ARCHITECTURE.md` | Changed | Explain the relationship between execution strategy and reasoning pattern. |
| `backend/docs/WORKFLOW_ENGINE.md` | Changed | Document the shared response, memory and validation contracts. |
| `backend/docs/CONFIDENCE_SCORING.md` | Changed | Explain the quality threshold, retry policy and failure behavior. |
| `backend/docs/ZOE_PLUGIN_ARCHITECTURE.md` | Changed | Document Zoe's shared store and workflow integration. |
| `scripts/release_common.py` | Changed | Include dynamically selected provider credential references in release environment inventory. |

## Pseudocode

### Chat entry and conversation persistence

```text
FUNCTION chat(request):
    Resolve owner from authenticated context or guest identifier
    Resolve session and application; apply existing API restrictions
    Call ZoeService.process_message
    IF domain redirect is required:
        RETURN canned redirect without storing a turn
    Build BrainRequest and call ZoeAgent.process_request
    Build server-controlled AgentExecutionSpec and read scoped history if enabled
    Capture conversation handle if memory is enabled
    result = CortexFlow.process_agent_request(specs, request)
    IF result succeeds AND confidence >= 0.75 AND output is safe AND no fallback:
        Format response using ZoeCore
        IF memory is enabled AND conversation handle is still current:
            Commit user message and formatted response together
        RETURN accepted response and metadata
    ELSE:
        RETURN safe fallback and failure metadata; do not store a turn
```

### Evidence collection and reasoning patterns

```text
FUNCTION collect_sources(specs, objective):
    Initialize only enabled, approved vector sources
    budget = MIN(max_iterations, 3)
    IF pattern == PLAN_AND_EXECUTE:
        Retrieve excerpts using the configured query or current objective
    ELSE IF no approved source is available:
        BLOCK generation
    ELSE IF pattern == REACT:
        FOR each round up to budget:
            Ask planner for lookup(query) or finish, using previous observations
            IF finish or a repeated query: BREAK
            Validate action and query; reject unsupported actions
            Retrieve excerpts and append observations
    ELSE IF pattern == SELF_ASK:
        Ask planner for distinct, bounded subquestions
        Validate the subquestions
        Retrieve each question; keep its first usable excerpt when available
    Close sources
    RETURN collected evidence
```

### Memory projection and response template

```text
FUNCTION build_template(request, specs, evidence, retry):
    IF conversation memory is enabled:
        Select safe, complete user/assistant pairs from stored history
        Keep latest five pairs; truncate each message to 1200 characters
        IF context enhancement is enabled:
            Rank older user statements by lexical overlap with current request
            Keep at most two distinct matches, preferring newer ties
    IF context enhancement is enabled:
        Select allowed language and communication-style preferences
        Keep at most five distinct safe excerpts of up to 1200 characters each
    RETURN immutable ReasoningTemplate with current request as objective
```

### Shared workflow and validation hooks

```text
FUNCTION execute_plan(plan, request):
    Validate request, session consistency, pattern and execution limits
    Run workflow under configured timeout
    Prepare approved evidence and explicitly configured tools once
    FOR attempt up to MIN(max_iterations, 5):
        template = build_template(request, specs, evidence, retry=attempt > 1)
        Run mandatory pre-generation checks and registered hooks
        IF a check denies or raises an error: RETURN safe failure
        Run LCEL: validate -> prompt -> provider-message adapter -> model
        Apply existing output PolicyValidator to candidate answer
        IF output is blocked: RETURN policy fallback without quality scoring
        Review answer quality and calculate confidence
        IF quality passes AND confidence >= 0.75:
            RETURN accepted answer and execution metadata
        Discard rejected draft; retry using the same evidence
    RETURN safe failure after exhaustion
    ON exception or timeout: RETURN safe failure
```

The LangGraph path and sequential fallback use the same workflow nodes. A failed graph is not replayed through the fallback executor. Zoe allows two generation attempts within a 30-second workflow timeout. The quality formula remains `0.5 * 0.3 + (judge_score / 100) * 0.7`; an integer judge score of at least 86 is needed to reach 0.75.

## Setup

* Packages added: `langchain-core>=0.3,<2`. Install `pytest` for local testing.
* Config flags:
  * `reasoning_pattern`: `plan_and_execute` (default), `react`, or `self_ask`.
  * `enable_conversation_memory`: `True`.
  * `enable_context_enhancement`: `True`.
  * `require_evidence`: `False`.
  * `vector_collection`: `zoe_knowledge`.
  * `max_iterations`: `2`.
  * `timeout_seconds`: `30.0`.
  * `enable_safety_checks`: `True`.
  * `eval`: `True`.
* Migrations or seed data: None. ReAct and Self-Ask require an existing configured vector collection.

## How to run

From the repository root, using the existing Python environment:

```bash
python -m pip install -r backend/requirements.txt pytest
```

Start the backend with the existing application configuration:

```bash
cd backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Run US1.2 tests from the repository root:

```bash
python -m pytest -q backend/tests/test_us12_reasoning.py backend/tests/test_us12_zoe.py
```

Run backend regression tests:

```bash
python -m pytest -q backend/tests
```

Recorded test results:
* US1.2 tests: 95 passed.
* Backend regression tests: 109 passed.

Offline tests do not require API keys or a running backend server.

## Acceptance criteria mapping

Test names below are in `backend/tests/test_us12_reasoning.py` or `backend/tests/test_us12_zoe.py`. Done means implemented and verified by the recorded offline suite, not deployed or validated against live model output.

| Task or criterion (from the epic) | Implemented in | Proof | Status |
| --- | --- | --- | --- |
| Evaluate and document ReAct, Plan-and-Execute, Self-Ask agent types | `backend/docs/LANGCHAIN_AGENT_PATTERNS_THINKLIFE.md`; `evidence.py` | Decision matrix and offline model-call comparison; `test_real_vector_adapter_with_offline_documents`, `test_react_observes_then_finishes`, `test_self_ask_extracts_then_synthesizes`, `test_react_hard_bound` | Done |
| Standardize agent reasoning template | `reasoning_specs.py`; `memory.build_template`; `generation.py` | `test_shared_template_preserves_roles_and_bounds_history` | Done |
| Implement memory strategy (short-term + contextual memory) | `memory.py`; `conversation_manager.py`; `zoe_service.py`; `zoe_agent.py` | `test_contextual_recall_and_limits`, `test_public_endpoints_share_one_history_and_clear_it`, `test_user_application_and_session_are_independent`, `test_memory_expiry_eviction_and_clear_in_flight` | Done |
| Integrate chain composition best practices in LangChain | `generation.generation_chain`; `workflow_engine.py` | `test_shared_template_preserves_roles_and_bounds_history`, `test_cortex_strategies_share_gates`, `test_provider_failure_closes_and_redacts` | Done |
| Add validation hooks before final response generation | `generation.validate_request`; `generation.generation_chain`; `workflow_engine.py` | `test_input_denied_before_external_calls`, `test_hook_rejection_or_error_never_calls_provider`, `test_hooks_run_before_every_attempt_and_retrieval_is_not_repeated`, `test_blocked_draft_cannot_reach_judge_or_memory` | Done |

## Dependencies and conflicts

* Depends on: existing CortexFlow, AgentExecutionSpec, LangGraph workflow, provider registry, Zoe plugin, vector data source and guardrails in the Feifan baseline. Formal prerequisite story IDs are not confirmed.
* Blocks: No confirmed downstream story IDs.
* Shared files also edited by other stories: `scripts/release_common.py` (US6.2 release governance). Review concurrent changes to `backend/main.py`, `backend/requirements.txt`, Cortex/specification files and Zoe integration files; other overlapping story IDs have not been verified.
* Suggested merge order: preserve the existing US6.2 baseline, integrate US1.2 with the target integration branch, resolve shared-file changes without discarding teammates' work, then rerun story tests, full regression and the release environment contract check before requesting review. The actual cross-story merge order must be confirmed with the integrator.

## Known limitations

* Memory is process-local, limited to 256 sessions and 50 messages per session, with 30-minute idle expiry. Restarts clear it; multiple workers do not share history. 
* Contextual recall uses lexical overlap (including Chinese character pairs), not semantic embedding search; it can miss paraphrases.
* Guardrails and quality scores do not establish factual accuracy or eliminate all prompt injection and privacy risks. Guest identifiers separate sessions but are not authentication credentials.
