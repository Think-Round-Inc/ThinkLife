# US1.2 · Response generation and validation

The active paths are `/api/chat` and `/api/zoe/chat`. Both reach ZoeService, ZoeAgent, CortexFlow and WorkflowEngine. Other plugins that supply `AgentExecutionSpec` to `CortexFlow.process_agent_request` use the same workflow. Zoe's domain checks and the API's existing ACE restrictions still run upstream.

## Execution order

```mermaid
flowchart TD
    A["Request checks"] -->|Pass| B["Gather approved evidence once"]
    A -->|Deny| F["Safe fallback"]
    B --> C["Build reasoning template"]
    C --> D{"Pre-generation checks"}
    D -->|Deny or error| F
    D -->|Pass| E["Generate draft"]
    E --> G{"Output policy"}
    G -->|Block| F
    G -->|Pass or warning| H{"Quality review"}
    H -->|Low score and budget left| C
    H -->|Exhausted or invalid| F
    H -->|Pass| I["Finalize and commit one turn"]
```

LangGraph uses four nodes, `prepare`, `generate`, `validate_response` and `finalize`. The sequential fallback calls the same functions. A graph error ends the request safely. The engine never replays a failed graph through a second executor.

## One response template

`brain/specs/reasoning_specs.py` defines the immutable `ReasoningTemplate` version `thinklife.reasoning.v1`. The workflow builds it on each attempt. The contract separates the job to do from the data available for doing it.

| Field | Source and treatment |
| --- | --- |
| `pattern` | Server-selected enum. Maps to a fixed synthesis instruction. |
| `objective` | The canonical `BrainRequest.message` is placed last. A stale plugin `current_message` cannot replace it. |
| `persona` | Plugin system prompt, combined with common safety and answer instructions. Maximum 16,000 characters. |
| `history` | Up to five complete user/assistant pairs. Only those two roles are allowed. |
| `recall` | Up to two relevant older user statements, with duplicates removed. |
| `preferences` | Language and communication style only. |
| `evidence` | Up to five distinct text excerpts, each at most 1,200 characters. Raw result metadata and error text are excluded. |
| `require_evidence` | A server switch that makes at least one usable excerpt mandatory. |
| `retry` | Selects fixed improvement guidance. Rejected drafts and free-form reviewer feedback stay out of the next prompt. |

The LCEL chain in `brain/cortex/generation.py` uses `RunnableLambda(validate) | ChatPromptTemplate | RunnableLambda(_provider_messages) | RunnableLambda(generate)`. The workflow awaits `chain.ainvoke(template)`. History uses a messages placeholder. A separate user-level JSON message labels contextual data as untrusted. Provider adapters see standard system, user and assistant roles. Resources close in `finally` blocks or an async exit stack. Generation stays non-streaming so the policy check can review the full draft.

## Memory boundaries

ZoeService shares the plugin's ZoeCore. The plugin commits one complete pair after a successful review and Zoe's final formatting. A redirect, refusal by a hook, unavailable provider, rejected draft or fallback adds no pair. Clearing or evicting a conversation invalidates its in-flight writes.

- The process-local key is the session ID, owner and application. Up to 256 sessions remain resident. At most 50 messages are kept per session. Each stored message is limited to 10,000 characters. Idle entries expire after 30 minutes and are removed on the next store access. The least recently used session is evicted when capacity is reached.
- Recent history contributes at most 10 messages of 1,200 characters each. Older user statements are ranked by distinct overlapping terms. Chinese text uses adjacent character pairs. A tie favors the newest statement. This is lexical recall, so paraphrases can be missed.
- Preferences and document excerpts are rebuilt per request. The template excludes raw profile fields, account identifiers, tokens and numeric ACE scores. The existing domain safety logic may still choose a more supportive persona. Text volunteered in a message remains conversational data. Pattern filters cannot detect every personal detail.
- `enable_conversation_memory=False` disables Zoe history reads and writes, including recall. `enable_context_enhancement=False` leaves only recent conversation and the current request alongside the system instructions. It disables retrieval, tool execution, older recall and preferences. ReAct and Self-Ask require enhancement.
- A restart clears memory. Multiple workers each have their own store. A shared store would need matching ownership, expiry, clear and pending-write semantics before scaling a conversation across workers.

Both history routes use the same owner and application as the chat routes. For a guest who supplied `user_id`, include the same query parameter on `GET /api/zoe/sessions/{id}/history` and `DELETE /api/zoe/sessions/{id}`. For the healing room include `application=healing-rooms`. Defaults are `anonymous` and `chatbot`. A middleware account ID takes precedence over a guest ID. Guest identifiers separate conversations but do not prove identity. Treat session IDs as private and enforce authenticated ownership before exposing private history through a public deployment.

## Gates and failure behavior

| Point | Check | Failure behavior |
| --- | --- | --- |
| Before retrieval | User and rate checks in Cortex, then nonempty input, 10,000-character bound, configured pattern, session alignment and positive budget. The input gate also rejects known banned, degenerate and instruction-echo patterns. | No generation. Invalid input reaches neither vector search nor the planner. |
| During context assembly | Discard unsafe pairs, untrusted roles, unsafe excerpts and raw result metadata. Verify planner actions before querying. | Unsafe data is omitted. Invalid planner actions terminate the request. |
| Before each final answer call | Validate the persona, objective and evidence requirement. Run all registered hooks in order. | A denial, exception or non-true return prevents the answer provider call. No raw prompt fallback exists. |
| Before scoring | Apply `PolicyValidator` with the retrieved text. | BLOCK returns the policy fallback immediately. WARN records the policy name. Blocked drafts never reach the quality model. |
| Before delivery | Apply basic quality rules plus a strict numeric model review. | Low scores retry within budget. Malformed scores, exceptions, timeouts and exhaustion return a safe failure. |

A custom gate accepts the immutable template and returns a boolean or an awaitable boolean. For example, this optional server policy requires two distinct excerpts for a comparison. Register it at startup before handling traffic.

```python
from brain.cortex import get_workflow_engine
from brain.specs import ReasoningPattern, ReasoningTemplate

def comparison_gate(template: ReasoningTemplate) -> bool:
    return template.pattern != ReasoningPattern.SELF_ASK or len(template.evidence) >= 2

engine = get_workflow_engine()
engine.pre_generation_hooks = (*engine.pre_generation_hooks, comparison_gate)
```

These hooks run before each final answer attempt, after optional planning and retrieval. The earlier request gate protects those preliminary calls. Built-in policy checks apply on all strategies.

### Quality threshold and retries

The reviewer receives the request, last exchange, evidence and candidate answer as data. It must return one line matching `SCORE: N`, where N is an integer from 0 to 100. The existing weighted quality score is `0.5 × 0.3 + (N / 100) × 0.7`. The acceptance threshold of 0.75 therefore requires N of at least 86. A score of 85 yields 0.745 and a score of 86 yields 0.752. The score guides retry decisions. It cannot establish that an answer is factually correct.

An agent gets at most `min(max_iterations, 5)` generation attempts. Zoe sets two attempts and a 30-second workflow timeout. Its optional search rounds are bounded separately. The timeout cancels awaited operations. Already running synchronous SDK work in a worker thread can finish later.

### Response contract

Successful calls preserve `success`, `content`, `execution_id`, `status`, `confidence` and `metadata`. An optional retrieval failure may produce `completed_with_errors` with a validated answer. A blocked or exhausted call returns `success=false` with safe text. The legacy API maps the text to `response`. Domain redirects remain separate canned responses.

Inspect `metadata.reasoning` for pattern, version and counts, `metadata.guardrails` for the verdict, fallback flag and failed policy names, and `metadata.execution_steps` for stage order. The workflow retains only status and confidence for the last 256 executions. Cortex and workflow Langfuse decorators suppress input and output capture. Review any independently configured provider or LangChain telemetry separately before using sensitive data.
