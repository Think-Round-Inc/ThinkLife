# Cortex planning and reasoning

## Where a request goes

A plugin supplies a `BrainRequest` and `AgentExecutionSpec` to `CortexFlow.process_agent_request`. Cortex checks the configured provider, enabled tools, authentication, rate limits and configured blocked words. The existing optimization strategy creates an `ExecutionPlan`. The workflow then gathers evidence, applies the shared template, runs pre-generation hooks, calls the provider and checks the draft.

See [US1.2 pattern selection](LANGCHAIN_AGENT_PATTERNS_THINKLIFE.md) and the [workflow contract](WORKFLOW_ENGINE.md) for the runtime sequence.

## Two independent settings

| Execution strategy | What Cortex does |
| --- | --- |
| `direct` | Builds a plan with the plugin's original specifications. Skips the optional optimizer. |
| `reasoned` | Requests optimized specifications, confidence, estimates and notes from `ReasoningEngine.optimize_execution_specs`. |
| `adaptive` | Uses the optimizer result when it meets `reasoning_threshold` and otherwise keeps the plugin specifications. |

The Feifan optimizer uses heuristics. Its current nominal planning confidence is 0.75. Cortex still checks reasoned and adaptive plans for an available provider, model, sensible estimates and a minimum planning confidence when optimization was applied. An unchanged specification is allowed. An optimizer exception may select a direct plan. The workflow's input and response checks still apply.

The agent selects a separate `reasoning_pattern` on `ProcessingSpec`. The default `plan_and_execute` follows the specified sources. The opt-in `react` and `self_ask` patterns are implemented in `brain/cortex/evidence.py`. They use strict JSON decisions scoped to vector lookup. Legacy free-text decision helpers in `reasoning_engine.py` are outside the US1.2 execution path.

## Example for a plugin

```python
from brain.specs import AgentExecutionSpec, ProcessingSpec, ProviderSpec, ReasoningPattern

specs = AgentExecutionSpec(
    provider=ProviderSpec(provider_type="openai", model="gpt-4o-mini"),
    processing=ProcessingSpec(
        execution_strategy="adaptive",
        reasoning_pattern=ReasoningPattern.PLAN_AND_EXECUTE,
        max_iterations=2,
        timeout_seconds=30.0,
    ),
    agent_metadata={"messages_context": {"system_prompt": "You are a helpful companion."}},
)
```

Pass the specs and a typed request to `await cortex.process_agent_request(specs, request)`. Plugins can supply trusted prior turns in `messages_context.conversation_history`. The generic fallback uses `RequestContext.conversation_history`. Only one history source is projected. The plugin owns conversation storage and must scope any supplied history to its caller.

## Reading a result

- `execution_plan.reasoning_applied` reports optimizer use. `execution_plan.confidence` belongs to planning.
- `metadata.reasoning.pattern` identifies the evidence strategy. The remaining fields give the template version and memory counts.
- `metadata.confidence_score` records the final draft quality score. Use `success` and `metadata.guardrails` to determine whether an answer was accepted.
- Existing cost and latency estimates are planning estimates. Optional planner and retry calls can change actual usage.
