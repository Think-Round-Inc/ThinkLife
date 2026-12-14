# US1.2 · Choosing a reasoning pattern for ThinkLife

**Decision.** Use a fixed Plan-and-Execute workflow for Zoe's ordinary conversation. A follow-up such as “Can we keep talking about my walk?” needs recent context and a safe answer. An additional planning model call gives that turn another opportunity to fail. Use bounded ReAct when a search result should change the next lookup. Use extractive Self-Ask for a question with several independently searchable parts.

## What changed on Feifan

The base revision was `5ae99f26835a1ce538a92dafb4f649cfa3fbfa0f`. Cortex already built an `ExecutionPlan` and LangGraph ran it. The original tool node returned placeholder text, message construction differed for plugins and generic agents, and low-quality output could be marked validated after exhausting retries. ZoeService and ZoeAgent kept separate histories. US1.2 keeps Cortex's plan interface and runs one response contract through both execution paths.

## Decision matrix

| Pattern | How it works in this implementation | A good fit | Main risk and limit |
| --- | --- | --- | --- |
| **Plan-and-Execute** | Cortex supplies an explicit plan. The executor reads enabled sources, prepares context, generates and validates. | Routine conversation, known retrieval paths and tasks with predictable checks. | A fixed plan may miss a useful follow-up. A required source can be enforced with `require_evidence`. |
| **ReAct** | An optional planner selects one vector lookup or finishes. The next decision sees the returned excerpts. | A first search reveals a narrower resource name or a useful follow-up term. | Each decision costs a model call. Only lookup and finish are allowed. Repeated queries stop the loop. |
| **Self-Ask** | One planner request produces distinct subquestions. The best available excerpt for each becomes an extractive subanswer for final synthesis. | Comparing two resources or combining separately indexed facts. | Decomposition can miss a dependency. Retrieval rank alone cannot establish truth. Missing excerpts contribute no evidence. |

The optional modes operate within an agent's approved vector sources. They cannot select providers, change filters, invoke arbitrary functions or configure web searches. Their decisions stay within the request. There is no requirement to generate or expose a private reasoning transcript.

## Reproducible comparison

The following are call counts for the checked-in offline scenarios, with a successful first answer. The table excludes embedding requests, SDK retries and fixed tools. These counts measure orchestration overhead. They do not measure latency, billing, clinical outcomes or answer accuracy.

| Scenario in `tests/test_us12_reasoning.py` | Planning calls | Retrieval queries | Answer calls | Quality calls | Total model calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| `test_real_vector_adapter_with_offline_documents` | 0 | 1 | 1 | 1 | 2 |
| `test_react_observes_then_finishes` | 2 | 1 | 1 | 1 | 4 |
| `test_self_ask_extracts_then_synthesizes` | 1 | 2 | 1 | 1 | 3 |

A quality retry rebuilds and validates the response template. It reuses the gathered evidence. It adds one generation call and at most one quality call, with no second retrieval or tool execution. A policy block skips the judge.

## Configure a pattern

The two settings answer different questions.

| Setting | Values | Effect |
| --- | --- | --- |
| `ProcessingSpec.execution_strategy` | `direct`, `reasoned`, `adaptive` | Chooses whether Cortex runs its existing specification optimizer. |
| `ProcessingSpec.reasoning_pattern` | `plan_and_execute`, `react`, `self_ask` | Chooses the evidence gathering and synthesis behavior inside the selected plan. |

Zoe retains `direct` with `plan_and_execute`. Its optimizer flag `execution_plan.reasoning_applied` can therefore be false while `metadata.reasoning.pattern` is `plan_and_execute`. Every strategy still goes through the validation gates.

Set an option on the server when constructing the service. The HTTP body cannot select a pattern, supply system messages or disable checks.

```python
from agents.zoe import ZoeService

default_service = ZoeService()
research_service = ZoeService(agent_settings={
    "reasoning_pattern": "react",
    "require_evidence": True,
})
comparison_service = ZoeService(agent_settings={
    "reasoning_pattern": "self_ask",
    "require_evidence": True,
})
```

Call `await service.initialize()` for the selected service before use and `await service.shutdown()` at application shutdown. The two optional patterns need an initialized vector source. The default path can serve conversational requests when the index is unavailable. For knowledge-dependent use, enable `require_evidence` to stop answer generation when no usable excerpt survives. An excerpt can still be irrelevant or incomplete.

The server selects the index directory through `ZOE_VECTOR_DB_PATH`. Zoe requests `zoe_knowledge` explicitly. If an existing, approved index was built under Chroma’s older default name, specify `ZoeService(agent_settings={"vector_collection": "langchain"})`. The reader never silently substitutes another collection for a requested one.

### Example decisions

A ReAct planner may emit `{"action":"lookup","query":"quiet group activities"}` followed by `{"action":"finish"}`. A Self-Ask planner may emit `{"questions":["When does the art group meet?","Is registration required?"]}`. The workflow rejects unexpected actions, extra fields, empty queries, duplicate subquestions and over-budget lists. The query limit is 300 characters. The plan can use up to `min(max_iterations, 3)` lookup rounds. Each round queries each enabled vector source at most once.

A fixed tool is a separate server decision. Only an enabled, registered tool with an explicit `ToolSpec.required_params["query"]` runs. Zoe declares no tools. Never put private chat data into a search tool's configuration.

## How to review it

From the repository root after installing the backend dependencies and pytest, run the following.

```bash
python -m pytest -q backend/tests/test_us12_reasoning.py -k "react or self_ask or real_vector_adapter"
python -m pytest -q backend/tests/test_us12_zoe.py
```

Review [the workflow and validation contract](WORKFLOW_ENGINE.md) and [Cortex planning](CORTEX_REASONING_ARCHITECTURE.md) for integration details. The older PDF, HTML and RTF prototype exports in this directory describe the pre-US1.2 architecture.

## Design references

- [Yao et al., ReAct](https://arxiv.org/abs/2210.03629) describes interleaving decisions and observations.
- [LangChain, Plan-and-Execute Agents](https://www.langchain.com/blog/planning-agents) describes separating planning from execution.
- [Press et al., Measuring and Narrowing the Compositionality Gap in Language Models](https://arxiv.org/abs/2210.03350) introduces Self-Ask with follow-up questions and retrieval.
- [LangChain RunnableSequence](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence) and [short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory) cover composition and thread-local context.
