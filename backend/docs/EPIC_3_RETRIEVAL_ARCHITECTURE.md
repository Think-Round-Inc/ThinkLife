# Epic 3: Retrieval & Knowledge Accuracy Improvements

**Project:** ThinkLife — Zoe AI Companion
**User stories:** US3.1 — Contextually Accurate Answers; US3.2 — Scalable Retrieval Architecture
**Scope:** Backend knowledge ingestion, retrieval, evaluation and scaling experiments
**Document type:** Backend implementation and integration reference

## 1. Overview and objectives

Epic 3 improves how Zoe prepares knowledge and retrieves relevant passages. The implementation combines dense semantic retrieval, BM25 keyword ranking and reciprocal rank fusion (RRF), with native ChromaDB metadata filtering. Local persistent ChromaDB is the default; an optional primary/read-replica topology supports scaling experiments. Indexing is separated from retrieval, and reusable vector sources retain a bounded LRU cache across requests.

| Area | Story | Implementation |
|---|---|---|
| Knowledge preparation | US3.1 | Source-specific collections, overlapping chunks, metadata and corrected empathy ingestion |
| Retrieval | US3.1 | Configurable embeddings, dense/BM25/RRF ranking, native filters and 65-query evaluation |
| Scaling | US3.2 | Local and replica modes, source-based partitioning, explicit synchronization and versioned collections |
| Performance | US3.2 | Persistent source lifecycle, LRU cache, incremental indexing and concurrency benchmarks |

The replica topology is application-managed, not native automatic database replication. Read requests retry another verified replica on failure; the topology supports single-host read distribution and read-replica failover.

## Story 3.1 — Knowledge preparation and retrieval

### 2. Knowledge sources, chunking and metadata

Paths below are relative to `backend/`.

| Input | Indexed content | Collection base | Observed records |
|---|---|---|---:|
| `data/context.txt` | Overlapping context passages | `zoe_context` | 55 |
| `data/knowledge_base.json` | Questions paired with answer chunks | `zoe_knowledge_shard` | 88 |
| `data/empathetic_dialogues_train.csv` | Emotion, situation, dialogue and agent response | `zoe_empathy` | 70 |
| **Total** | | | **213** |

Context and knowledge answers use fixed 300-character chunks with 50-character overlap. Empathy examples are assembled individually. The default maximum is 500 empathy examples and the indexing batch size is 25. Chunk size and overlap are builder constants, not environment overrides. Metadata includes `source_type`, `source_key`, `parent_id`, and source-specific fields such as `category` and `emotion`. Deterministic IDs derived from source keys support incremental comparisons.

The empathy ingestion pipeline extracts agent responses from the `response` column of `empathetic_dialogues_train.csv` and indexes them alongside the corresponding situation and dialogue context. In the original corpus benchmark, response completeness was verified across all 70 empathy documents on the primary instance and both read replicas.

| Instance | Indexed empathy documents | Nonempty agent responses | Missing/empty |
|---|---:|---:|---:|
| Primary (8020) | 70 | 70 | 0 |
| Read replica 1 (8022) | 70 | 70 | 0 |
| Read replica 2 (8023) | 70 | 70 | 0 |
| Total physical records | 210 | 210 | 0 |

Response completeness reached 100% across all three instances, confirming populated agent response fields for all 70 logical examples. This metric measures field completeness rather than clinical quality.

### 3. Empathetic dialogue dataset preparation and licensing

The empathetic dialogue dataset was prepared to improve Zoe's ability to understand emotional context and provide empathetic, supportive and contextually appropriate responses.

The dialogue examples were manually paraphrased, adapted and supplemented with newly authored content to align with Zoe's conversational style and emotional support requirements. The dataset was further refined with the objective of addressing applicable licensing and usage restrictions.

**Current dataset references and licensing:**

- [EmpatheticDialogues — Meta/Facebook AI Research](https://github.com/facebookresearch/EmpatheticDialogues)
  - **License:** CC BY-NC 4.0.

- [DailyDialog](https://aclanthology.org/I17-1099/)
  - **Reported license:** CC BY-NC-SA 4.0.

The original dataset creators are acknowledged for their contributions. The adapted dialogue content is intended for non-commercial research and development purposes, subject to the applicable source licensing, attribution and usage requirements.

### 4. Configurable embedding architecture

Indexing and retrieval share `brain/data_sources/embedding_config.py`, replacing the hardcoded MiniLM configuration. The provider and model are configurable independently of the chat LLM.

| Provider | Default model | Dimensions for listed model | Validation |
|---|---|---:|---|
| `openrouter` (default) | `openai/text-embedding-3-small` | 1536 | API and retrieval tested |
| `openai` | `text-embedding-3-small` | 1536 | Supported; direct API not independently tested |
| `huggingface` | `sentence-transformers/all-MiniLM-L6-v2` | 384 | Local and replica retrieval tested |

The index manifest records generation ID, embedding provider, model and dimensions. Retrieval rejects incompatible manifests; incremental indexing falls back to a full rebuild when the previous embedding identity is incompatible. Changing the provider or model requires a compatible index and source initialization. There is no silent provider fallback. OpenRouter/OpenAI require their corresponding API keys; Hugging Face loads optional dependencies only when selected.

### 5. MiniLM vs. text-embedding-3-small evaluation

MiniLM was initially chosen to explore compact vectors and local inference without embedding API calls. The comparative evaluation uses 213 records and the same 65-query harness (`brain/data_sources/evaluation_queries.json`) for both models and both storage modes. Dense-only retrieval is the baseline within the updated implementation, not a rerun of the historical staging application. Hit@k and MRR@5 measure retrieval relevance against expected evaluation matches, rather than generated-answer correctness. Filtered evaluation uses expected source metadata; compliance is not an authorization test.

**Historical retrieval quality (original corpus and source-level context matching; identical aggregate results between local and replica modes for each model)**

| Mode | Model | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---:|---:|---:|---:|
| Dense | text-embedding-3-small | 93.8% | 98.5% | 98.5% | 0.962 |
| Dense | MiniLM | 92.3% | 93.8% | 95.4% | 0.932 |
| Unfiltered hybrid | text-embedding-3-small | 86.2% | 95.4% | 96.9% | 0.911 |
| Unfiltered hybrid | MiniLM | 84.6% | 95.4% | 96.9% | 0.898 |
| Filtered hybrid | text-embedding-3-small | 86.2% | 95.4% | 95.4% | 0.908 |
| Filtered hybrid | MiniLM | 86.2% | 95.4% | 96.9% | 0.908 |

All four configurations achieved 100% metadata compliance in filtered retrieval.

**Retrieval latency (ms; average / P95)**

| Mode | OpenRouter local | OpenRouter replica | MiniLM local | MiniLM replica |
|---|---:|---:|---:|---:|
| Dense | 376.41 / 438.78 | 627.05 / 715.70 | 33.76 / 41.77 | 284.01 / 341.92 |
| Unfiltered hybrid | 346.67 / 384.68 | 606.14 / 690.20 | 35.15 / 53.87 | 288.42 / 320.50 |
| Filtered hybrid | 340.69 / 407.67 | 405.82 / 479.60 | 26.53 / 35.61 | 126.79 / 161.96 |

| Full indexing duration | Local | Replica |
|---|---:|---:|
| OpenRouter | 13.77 s | 31.70 s |
| MiniLM | 29.28 s | 42.19 s |

MiniLM reduced average latency by 89.86–92.21% locally and 52.42–68.76% in replica mode. OpenRouter achieved stronger dense ranking and faster observed full indexing. Hybrid ranking did not universally improve Hit@k or MRR over dense-only retrieval. The results support retaining hybrid retrieval as a configurable complementary strategy rather than claiming a universal accuracy gain.

**Decision:** OpenRouter remains the default for integration consistency and reduced explicit local ML dependencies. MiniLM remains optional for latency-sensitive local inference. Local persistent ChromaDB is the default storage mode. The results are single-environment measurements and include external API latency for OpenRouter.

**Passage-level evaluation:** The ten context questions now use `expected_source_keys` to match relevant passages rather than accepting any chunk with the shared `context` parent ID. The other 55 questions retain parent-key matching. Results from the earlier source-level context harness are not directly comparable.

**Current local retrieval evaluation:** OpenRouter, 1536 dimensions, 213 documents, 65 questions.

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg / P95 (ms) |
|---|---:|---:|---:|---:|---:|
| Dense | 92.3% | 98.5% | 98.5% | 0.954 | 375.84 / 491.02 |
| Unfiltered hybrid | 86.2% | 95.4% | 96.9% | 0.911 | 356.37 / 438.81 |
| Filtered hybrid | 86.2% | 95.4% | 95.4% | 0.908 | 393.90 / 1055.39 |

Filtered metadata compliance was 65/65 (100%); health reported 213 indexed and 213 BM25 documents. Full local indexing completed in 7.87 s and published generation `00fe3d97cefb475db79ef1bd06102d25`. The table reports current local retrieval measurements; the earlier replica and MiniLM results are historical benchmarks.

### 6. Dense, BM25 and RRF hybrid retrieval

`brain/data_sources/vector_db.py` supports dense nearest-neighbor search, sparse BM25 ranking and hybrid retrieval (default). Hybrid retrieval fuses ranked candidates using RRF with rank offset 60: each ranking contributes `1 / (60 + rank)` to a document's score. Default result count is 5 and candidate count is 20 (at least k). BM25 is built from the loaded document snapshot. Results include content, metadata, source, score and document ID.

### 7. Native ChromaDB metadata filtering

Filters supplied through the query argument or context are passed to dense ChromaDB queries as `where`, rather than only removing candidates after retrieval. Source constraints can narrow the eligible collections. Sparse candidates and returned metadata are also checked against the filter. Supported conditions include equality, inequality, membership and logical combinations. Filter values participate in the cache key to prevent cross-filter result reuse.

```mermaid
flowchart TD
    A[Zoe retrieval request] --> B[Reusable vector source]
    B --> C[Check active index generation]
    C --> D[Refresh sparse snapshot and invalidate cache if changed]
    D --> E{Cache hit?}
    E -->|Yes| F[Return cached copy]
    E -->|No| G[Select eligible collections and client]
    G --> H[Dense search with native where]
    G --> I[BM25 with metadata constraints]
    H --> J[RRF for hybrid mode]
    I --> J
    J --> K[Top k results and cache copy]
```

Dense-only and sparse-only modes bypass fusion. Version refresh precedes cache lookup; missing indexes, manifests or required embedding credentials produce graceful empty retrieval results. Incompatible or invalid manifests are rejected, and unexpected retrieval failures remain errors rather than silently serving an incompatible index. Manifest checks use file metadata (path, modification time, size and inode) to avoid repeated parsing; blocking checks are offloaded from the event loop.

## Story 3.2 — Scaling and cache behavior

### 8. Local and replica deployment modes

| Mode | Client | Storage | Purpose |
|---|---|---|---|
| `local` (default) | `PersistentClient` | `backend/chroma_db/` by default | Local development and standard retrieval without Chroma servers |
| `replica` (opt-in) | `HttpClient` | Primary and configured read replicas | Explicit replication and read-routing experiments |

Zoe's `DataSourceSpec` passes the appropriate mode and connection settings. Local mode requires a compatible built index. Replica mode requires reachable configured servers and a compatible generation; it does not silently switch to a different local index on failure. Available replicas are discovered at initialization, with failures logged. Dense queries rotate among verified replicas and retry remaining verified clients on failure. The builder and retrieval processes must share the mode-specific manifest on the same host.

### 9. ChromaDB scaling patterns and sharding evaluation

The study compared source-separated collections, a shared collection with metadata restrictions, and hash-partitioned collections. These are single-host partitioning strategies, not independent distributed production shards.

**Method:** 1,065 records created by expanding the 213-record corpus with synthetic duplicates and unique IDs; 65 queries repeated twice per strategy/workload; concurrency 5; precomputed query embeddings; dense retrieval only; application LRU and BM25 excluded. Each workload contains 130 queries.

| Strategy | Build time (s) | Index docs/s | Unfiltered avg / P95 (ms) | Unfiltered QPS | Filtered avg / P95 (ms) | Filtered QPS |
|---|---:|---:|---:|---:|---:|---:|
| Collection-based | 2.877 | 370.18 | 86.78 / 145.32 | 56.61 | 34.66 / 78.17 | 136.94 |
| Metadata-based | 3.198 | 333.07 | 32.05 / 70.50 | 150.07 | 35.36 / 65.88 | 134.94 |
| Hash-based | 3.949 | 269.66 | 88.62 / 144.78 | 54.99 | 96.30 / 154.63 | 50.98 |

All strategies achieved source Hit@5 of 98.46% unfiltered and 100% filtered, with zero empty results and 100% filtered metadata compliance. Source Hit@5 checks source category, not exact semantic relevance. Collection-based distribution was 275/440/350; hash distribution was 382/330/353, reducing the max–min record spread from 165 to 52. Balanced record counts do not establish balanced query traffic.

**Decision:** Retain source-separated collections for source-aware routing, independent collection management and strong filtered throughput. Metadata-based retrieval was fastest unfiltered and had lower filtered P95; hash partitioning balanced record counts but incurred higher query overhead in this study. The benchmark evaluates single-host partitioning performance.

### 10. Primary and read-replica architecture

```mermaid
flowchart TD
    A[Context / knowledge / empathy sources] --> B[Index builder + shared embeddings]
    B --> C[Primary 8020: new generation]
    C --> D[Read replica 1: 8022]
    C --> E[Read replica 2: 8023]
    D --> F[Verify generation and publish manifest]
    E --> F
    C --> F
    G[Reusable Zoe vector source] --> H[Round-robin read routing]
    F -. Active generation .-> G
    H --> D
    H --> E
```

| Service | Host port | Persistent directory under backend | Role |
|---|---:|---|---|
| `chroma-primary` | 8020 | `replication_data/primary` | Index writes |
| `chroma-read-1` | 8022 | `replication_data/read1` | Read replica |
| `chroma-read-2` | 8023 | `replication_data/read2` | Read replica |

The replication architecture consists of three ChromaDB instances running the pinned `chromadb/chroma:1.5.9` image. The primary instance handles index writes, while the two read replicas serve retrieval requests. The index builder explicitly synchronizes and verifies each new generation before making it available for retrieval. Starting the containers alone does not synchronize the indexed data.

| Replication pattern considered | Role / trade-off | Decision |
|---|---|---|
| Primary-secondary | Separate write and standby roles; requires promotion and synchronization management | No separate standby in active topology |
| Primary with read replicas | Distribute reads across synchronized copies; extra storage and sync cost | Implemented and benchmarked |
| Snapshot/restore | Point-in-time recovery, not live read routing | Not part of active topology |

Only the implemented read-replica pattern was benchmarked here; alternative patterns are architectural comparisons.

**Live read failover:** In an isolated single-host topology (ports 8120, 8122 and 8123), both read replicas were initialized, caching was disabled and baseline retrieval succeeded. Read replica 8122 was then stopped. Three subsequent queries each returned five documents; the logs confirmed a failed request to 8122 and retry through the remaining replica. The stopped container was restarted afterward. This validates runtime read-replica failure recovery within the single-host topology; primary promotion is outside the tested scope.

### 11. Versioned collections and incremental indexing

The builder creates new collections named `<base>_<generation>` rather than deleting active collections. It verifies primary contents, copies new collections to both configured read replicas, compares record signatures (IDs, documents, metadata and embedding values), and atomically publishes the manifest only after successful verification. Publication history is stored in the manifest. The retention target is three published generations (active plus two previous). Normal online rebuilds retain older generations to protect in-flight readers. With all retrieval readers stopped, `--prune-offline` enables deletion of older recorded generations during a rebuild. Untracked historical generations are not automatically removed. Failed builds attempt cleanup of unpublished collections without deleting the active generation; cleanup failures are logged. A stale build lock produces a descriptive error with manual recovery guidance; remove it only after confirming no builder is active.

Incremental indexing compares deterministic IDs, text and metadata against a compatible previous generation. Unchanged vectors are copied; changed/new records are embedded; removed records are excluded. A new generation is still built and verified. Full, batch and incremental modes support non-interactive CLI flags for automation.

| OpenRouter indexing experiment | Records | Duration |
|---|---:|---:|
| Full local | 213 | 13.77 s |
| Full replica (primary + two copies) | 213 | 31.70 s |
| Incremental local, unchanged corpus | 213 | 15.83 s |

Incremental indexing was 2.06 s slower (14.96%) in this run. Copying, comparison and verification introduce overhead; embedding reuse counts and API savings were not measured. The versioned design avoids deliberately deleting active collections during synchronization, but zero downtime under live traffic was not measured.

### 12. Persistent vector-source lifecycle and LRU caching

`WorkflowEngine` maintains a registry of initialized vector sources keyed by source configuration. A lock coordinates acquisition; the source is reused instead of created and closed for each request. A 30-second failure cooldown avoids repeated startup attempts and embedding calls for the same configuration. Expected retrieval unavailability permits workflow execution without retrieved knowledge; unexpected initialization errors remain visible. Shutdown closes registered sources. The implementation assumes active requests are drained before shutdown.

The source retains its embedding client, BM25 snapshot and in-memory `cachetools.LRUCache`. Cache capacity defaults to 1,000 entries. Keys include query text, k, candidate count, mode and serialized metadata filter. Cached results are deep-copied; least-recently-used entries are evicted at capacity. Version changes trigger sparse-index refresh and cache invalidation before retrieval. The cache is process-local, not a distributed cache.

| Controlled live cache test | Observed result |
|---|---:|
| Average uncached latency (3 misses) | 574.08 ms |
| Average cached latency (2 hits) | 0.29 ms |
| Observed reduction | 99.95% |
| Test hit rate | 40% |

A subsequent live replica cache test in the isolated integration environment (earlier integration benchmark) recorded three misses averaging 413.82 ms and two hits averaging 0.455 ms, a 99.89% reduction with a controlled 40% hit rate. All five queries returned five documents.

The benchmark results demonstrate the retrieval latency benefits of persistent vector-source reuse and LRU caching. These measurements represent component-level retrieval performance rather than end-to-end chat latency or production cache-hit rates.

### 13. Concurrency and replication benchmarks

**Historical concurrency method (original corpus):** OpenRouter embeddings, 213 records, 65 queries per configuration, concurrency 1 and 5, LRU disabled. Measurements include embedding API latency and direct retrieval execution, not full chat sessions.

| Deployment | Concurrency | QPS | Avg (ms) | P95 (ms) | P99 (ms) | Empty/failed |
|---|---:|---:|---:|---:|---:|---:|
| Local | 1 | 3.36 | 297.91 | 390.90 | 446.24 | 0 |
| Local | 5 | 14.94 | 328.64 | 466.05 | 891.64 | 0 |
| Single replica | 1 | 1.69 | 592.77 | 680.83 | 1119.84 | 0 |
| Single replica | 5 | 7.71 | 633.99 | 871.13 | 1272.24 | 0 |
| Two replicas | 1 | 1.76 | 568.20 | 632.60 | 689.33 | 0 |
| Two replicas | 5 | 8.20 | 599.77 | 729.15 | 1276.58 | 0 |

Two replicas at concurrency 5 improved throughput by 6.36%, reduced average latency by 5.40% and P95 by 16.30% compared with one replica; P99 increased slightly (0.34%). Round-robin routing distributed 33/32 queries across the two replicas at concurrency 5. Local mode achieved the highest absolute throughput; replication did not outperform local storage in this small single-host workload.

**Historical replication consistency:** The OpenRouter replica generation was checked against both read replicas. All six collection/replica comparisons reported exact matches.

| Collection | Primary count | Replica 8022 count / check ms | Replica 8023 count / check ms |
|---|---:|---:|---:|
| Context | 55 | 55 / 304.01 | 55 / 255.68 |
| Knowledge | 88 | 88 / 303.08 | 88 / 302.53 |
| Empathy | 70 | 70 / 317.74 | 70 / 306.36 |
| Total records | 213 | 213 | 213 |

The replication topology maintains 213 logical records and 639 physical active records across three instances. The six consistency checks averaged 298.23 ms, representing collection consistency-check duration rather than query latency or synchronization duration. These results represent point-in-time consistency verification.

**Current replica rebuild:** The isolated integration topology used primary port 8120 and read ports 8122 and 8123. All three primary collections and all six replica content checks passed (55 context, 88 knowledge and 70 empathy records per instance). Generation `503c8a3a5acb476eb054d3e7ba144908` was published in 68.05 s.

| Collection | Replica 8122 sync + validation (s) | Replica 8123 sync + validation (s) |
|---|---:|---:|
| Context | 6.91 | 6.49 |
| Knowledge | 6.61 | 7.21 |
| Empathy | 6.48 | 6.20 |

Both builds used three-generation retention configuration with offline pruning disabled.

## Runtime dependencies and integration

### 14. Runtime dependencies and optional ML packages

`requirements.txt` includes `rank-bm25` and `cachetools` alongside ChromaDB pinned to `1.5.9`, matching the Docker image, and the existing LangChain dependencies. The unused `langchain-chroma` wrapper is not required; retrieval uses the native ChromaDB client. `requirements-local.txt` includes the standard requirements plus `sentence-transformers` and `langchain-huggingface`. PyTorch is a transitive dependency of the local ML stack. The shared embedding factory imports Hugging Face only for the `huggingface` provider and reports installation guidance if unavailable.

### 15. Environment configuration and release governance

| Variable | Default / purpose |
|---|---|
| `EMBEDDING_PROVIDER` | `openrouter` |
| `EMBEDDING_MODEL` | Provider-specific default when unset |
| `OPENROUTER_API_KEY` / `OPENAI_API_KEY` | Required for selected cloud provider; never commit real keys |
| `ZOE_VECTOR_DB_PATH` | `chroma_db` (backend-relative by default; absolute paths supported) |
| `CHROMA_COLLECTION_NAME` | `zoe_knowledge` (legacy compatibility; managed collection bases are fixed) |
| `ZOE_CHROMA_MODE` | `local`; set `replica` to opt in |
| `ZOE_CHROMA_HOST` | `localhost` |
| `ZOE_CHROMA_PRIMARY_PORT` | `8020` |
| `ZOE_CHROMA_READ1_PORT` / `ZOE_CHROMA_READ2_PORT` | `8022` / `8023` |
| `ZOE_CHROMA_READ_PORTS` | Optional comma-separated override of read ports |
| `ZOE_INDEX_VERSION_FILE` | `agents/zoe/data/index_version.txt` (mode suffix appended) |
| `ZOE_RETRIEVAL_CACHE_ENABLED` | `true` |
| `ZOE_RETRIEVAL_CACHE_SIZE` | `1000` |
| `BATCH_INDEX_SIZE` | `25` |
| `MAX_EMPATHY_EXAMPLES` | `500` |
| `CONTEXT_TXT_PATH` / `KNOWLEDGE_JSON_PATH` / `EMPATHY_CSV_PATH` | Source file paths listed in section 2 |

The centralized `backend/config/settings.py` provides retrieval settings and embedding credentials to the builder, vector source and Zoe agent. `ZOE_VECTOR_DB_PATH` replaces the obsolete `CHROMA_DB_DIR` environment variable; migrate existing local configurations accordingly. Legacy paths ending in `.sqlite3` resolve to their parent directory; this does not migrate an old index. The `.env.example` and `docs/release/environment-contract.json` files define the environment configuration for Epic 3 in alignment with the project's centralized configuration and release governance standards. The configuration supports embedding provider selection, local and replica deployment modes, index-version management and retrieval caching. Independent embedding model experiments use separate index directories and manifest paths to maintain embedding compatibility. Generated `backend/chroma_db/`, `backend/replication_data/` and `index_version.txt.*` artifacts are excluded by the root `.gitignore`. Replica mode requires a shared local manifest and is limited to a single host.

### 16. Files changed and integration dependencies

| Path | Responsibility |
|---|---|
| `backend/brain/data_sources/vector_db.py` | Dense/BM25/RRF, filters, routing, refresh and cache |
| `backend/brain/data_sources/embedding_config.py` | Shared provider factory and manifest compatibility |
| `backend/agents/zoe/utils/knowledge_index_builder.py` | Ingestion, versioned indexing, synchronization and CLI |
| `backend/brain/cortex/workflow_engine.py` | Persistent vector-source registry and shutdown |
| `backend/plugins/zoe_agent.py` | Mode-aware data-source configuration |
| `backend/requirements.txt`, `backend/requirements-local.txt` | Standard and optional dependencies |
| `backend/.env.example`, `docs/release/environment-contract.json` | Configuration and governance |
| `backend/docker-compose.replication.yml` | Pinned primary/read-replica topology |
| `backend/brain/data_sources/evaluation_queries.json` | 65-query evaluation cases |
| `backend/config/settings.py` | Centralized runtime configuration |
| `backend/tests/test_lru_cache.py` | Mocked and live cache/filter/refresh tests |
| `backend/tests/test_lifecycle.py`, `backend/tests/test_no_openai_key.py` | Shared source lifecycle and graceful unavailability |
| `backend/tests/test_index_builder.py`, `backend/tests/test_retrieval_evaluation.py` | Generation management and evaluation matching |
| `backend/data/empathetic_dialogues_train.csv` | Empathetic dialogue examples |
| `backend/sharding.py`, `backend/replication.py` | Standalone research scripts |
| `.gitignore` | Generated storage and manifest exclusions |
| `backend/docs/EPIC_3_RETRIEVAL_ARCHITECTURE.md` | Architecture and evaluation reference |

Epic 3 integrates with the existing Cortex workflow, Zoe agent configuration, shared provider interfaces, resilience mechanisms, guardrails and evaluation framework. The implementation integrates retrieval configuration with the centralized settings architecture while preserving existing shared component functionality and maintaining consistency with the project's release governance standards.

#### Dedicated regression test coverage

Dedicated test suites provide independent validation of index lifecycle management and retrieval evaluation correctness. Separating these responsibilities from the existing runtime, caching and workflow tests improves modularity, test isolation and maintainability.

- **`test_index_builder.py`** — Provides focused coverage for index generation retention, failed-build cleanup, active collection protection, offline pruning and build-lock handling. Index construction and publication are tested separately from runtime retrieval and caching.
- **`test_retrieval_evaluation.py`** — Provides focused coverage for passage-level context matching and parent-level knowledge and empathy matching. Evaluation logic is tested independently of live embedding services and retrieval infrastructure.

This separation enables targeted regression testing, simplifies failure identification and supports independent maintenance of the indexing and evaluation components.

## Implementation summary and future enhancements

### 17. US3.1 and US3.2 delivery status

| Story | Implemented capabilities | Evidence |
|---|---|---|
| US3.1 | Knowledge ingestion, corrected empathy responses, shared embeddings, hybrid ranking, native filtering and comparative evaluation | 213 records, 65-query harness, 100% filtered metadata compliance, 70/70 populated empathy responses per replica instance |
| US3.2 | Local/replica modes, sharding research, versioned replication, incremental indexing, persistent source reuse and LRU | Three-strategy partitioning study, six consistency checks, concurrency 1/5 measurements, cache and lifecycle verification |
| Cross-cutting | CLI automation, dependency separation, image pinning, environment contract and pytest coverage | 189 backend tests passed (one live test deselected and passed separately); two HTTPX deprecation warnings; dependency check passed; three pinned containers |


**Integration validation:** Backend regression testing on the earlier integrated baseline completed with 189 passing tests in 97.60 seconds, with the live cache test deselected and subsequently passed separately. Following the dataset updates, the dedicated index builder, retrieval evaluation and LRU cache test suites passed all 25 tests in 49.11 seconds. Local and replica index builds, local retrieval evaluation, dependency verification and environment contract validation completed successfully.

### 18. Future enhancements

- Workload-aware selection between local and replica deployment modes.
- Dynamic replica scaling, adaptive read routing and concurrency management.
- Continuous replica synchronization, health monitoring, recovery and primary failover mechanisms.
- Reader-aware online generation retention and cleanup policies.
- Scheduled or event-driven incremental indexing.
- Larger-scale and multi-node performance evaluations.
- Extended end-to-end retrieval and regression coverage.
