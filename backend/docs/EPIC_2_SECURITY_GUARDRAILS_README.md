# Epic 2: Security & Guardrails Enhancement

**User Stories:** 2.1 — Stronger Security Guardrails; 2.2 — Safe and Context-Aware Responses<br>
**Epic:** Epic 2 — Security & Guardrails Enhancement<br>
**Project:** ThinkLife — Generative AI Backend<br>
**Component:** ThinkLife Brain / Zoe AI Companion
**Author:** Bhargavi
**Branch:** Bhargavi
**Pull Request:** https://github.com/Think-Round-Inc/ThinkLife/pull/93

## 1. User Stories

### User Story 2.1 — Stronger Security Guardrails

Implement stronger security controls for the ThinkLife AI system, including input validation, protection of sensitive information, role-based access controls for agent tools, and security architecture updates.

### User Story 2.2 — Safe and Context-Aware Responses

Improve the safety and contextual appropriateness of AI-generated responses by introducing output policy validation, fallback responses for policy violations, guardrail testing scenarios, and hallucination observation tracking.
## Summary of changes

### User Story 2.1 — Stronger Security Guardrails

- Implemented Pydantic request validation for API and chat endpoints, including required nonempty messages, whitespace handling, and safe dictionary defaults.
- Added configurable phrase-based content filtering, input sanitization, and moderation checkpoints for incoming messages and generated responses.
- Implemented role-based access controls (RBAC) for agent tools, including authorization checks in the workflow engine, authenticated role handling, and strengthened JWT validation.
- Added sensitive-data redaction using Microsoft Presidio, spaCy, and regex-based detection, integrating redaction into Zoe message processing, conversation history, and Cortex input/output handling.

### User Story 2.2 — Safe and Context-Aware Responses

- Implemented final-response policy validation with configurable safety rules covering medical safety, crisis safety, harmful instructions, professional boundaries, unsupported certainty, and privacy.
- Added category-specific fallback responses when generated content violates blocking safety policies.
- Implemented guardrail testing scenarios covering policy rules, fallback handling, edge cases, regression cases, and hallucination observation tracking.
- Added privacy-conscious hallucination observation tracking with structured JSONL records, response-path monitoring, and a rate calculation for observations classified as flagged or unflagged.
## Files touched

### User Story 2.1 — Stronger Security Guardrails

| **File** | **Change** | **Why** |
| --- | --- | --- |
| `backend/main.py` | Changed | Added Pydantic request validation and protected authentication-related context fields. |
| `backend/agents/zoe/helpers.py` | Changed | Restricted role extraction to authenticated user contexts. |
| `backend/brain/specs/core_specs.py` | Changed | Added authenticated roles to the user context structure. Raw JWT credentials are kept outside UserContext. |
| `backend/brain/guardrails/session_manager.py` | Changed | Strengthened JWT validation and rejected tokens when signature verification is unavailable. |
| `backend/brain/guardrails/security_manager.py` | Changed | Added content filtering, input sanitization, and sensitive-data redaction. |
| `backend/brain/guardrails/rbac.py` | New | Implemented role-based authorization for agent tools. |
| `backend/brain/guardrails/pii_detector.py` | New | Added Presidio-based PII detection and redaction. |
| `backend/brain/guardrails/__init__.py` | Changed | Exported RBAC components through the guardrails package. |
| `backend/brain/cortex/workflow_engine.py` | Changed | Added RBAC authorization checks before tool handling. |
| `backend/brain/cortex/cortex.py` | Changed | Integrated input and output security checkpoints. |
| `backend/config/blocked_terms.txt` | New | Added configurable phrases for content filtering. |
| `LOCAL_SETUP_GUIDE.md` | Changed | Documented installation of the spaCy English language model. |
| `backend/middleware/keycloak_auth.py` | Changed | Added request-scoped credential handling and invalid credential rejection. |
| `backend/brain/guardrails/auth_context.py` | New | Stores authentication credentials outside UserContext using request-scoped context. |
| `backend/docs/KEYCLOAK_SETUP.md` | Changed | Documents required Keycloak audience configuration. |
| `backend/tests/guardrails_safety_tests/test_rbac_pii_regression.py` | New | Covers RBAC enforcement and sensitive-data protection. |
| `backend/tests/guardrails_safety_tests/test_crisis_detection_regression.py` | New | Covers crisis indicators and content-filter behavior. |
| `backend/tests/guardrails_safety_tests/test_request_auth_context.py` | New | Covers trusted authentication context and invalid credential rejection. |
| `backend/tests/guardrails_safety_tests/test_cookie_auth_isolation.py` | New | Covers cookie authentication, credential precedence and request isolation. |
| `backend/tests/guardrails_safety_tests/test_shared_pii_analyzer.py` | New | Covers analyzer initialization, reuse and fail-closed behavior. |
| `docs/release/DEPLOYMENT_CHECKLIST.md` | Changed | Documents production spaCy model installation and memory considerations. |

### User Story 2.2 — Safe and Context-Aware Responses

| **File** | **Change** | **Why** |
| --- | --- | --- |
| `backend/brain/guardrails/policy_validator.py` | Changed | Extended existing final-response safety policy validation. |
| `backend/brain/guardrails/fallback_handler.py` | Changed | Extended existing category-specific fallback handling. |
| `backend/brain/guardrails/hallucination_tracker.py` | Changed | Extended existing hallucination observation tracking and rate calculation. |
| `backend/tests/guardrails_safety_tests/test_safety_policy_rules.py` | New | Added safety policy rule tests. |
| `backend/tests/guardrails_safety_tests/test_safety_fallbacks.py` | New | Added fallback message tests. |
| `backend/tests/guardrails_safety_tests/test_safety_edge_cases.py` | New | Added safety edge-case tests. |
| `backend/tests/guardrails_safety_tests/test_policy_gap_regression.py` | New | Added regression tests for previously identified policy gaps. |
| `backend/tests/guardrails_safety_tests/test_hallucination_tracker.py` | New | Added observation tracking and metric tests. |
| `backend/tests/guardrails_safety_tests/assess_policy_gaps.py` | New | Added a script for assessing safety policy gaps. |
| `backend/tests/guardrails_safety_tests/test_policy_interface_regression.py` | New | Covers policy compatibility and fail-closed validation. |
| `backend/tests/guardrails_safety_tests/test_zoe_safety_integration.py` | New | Covers Zoe moderation, fallback handling and metadata protection. |
| `backend/tests/guardrails_safety_tests/test_workflow_failure_regression.py` | New | Covers safe workflow failures, failure records and diagnostic logging. |
| `backend/tests/guardrails_safety_tests/test_sse_fallback_regression.py` | New | Covers validated streaming error responses and emergency fallbacks. |

### Shared files — User Stories 2.1 and 2.2

| **File** | **Change** | **Why** |
| --- | --- | --- |
| `backend/agents/zoe/zoe_service.py` | Changed | Integrated redaction, output policy validation, fallback handling, and hallucination observation tracking into Zoe response processing. |
| `backend/requirements.txt` | Changed | Added Presidio and spaCy runtime dependencies; the English model is installed separately and pytest is a development dependency. |
| `backend/docs/EPIC_2_SECURITY_GUARDRAILS_README.md` | New | Documents implementation, setup, testing, and acceptance criteria for both user stories. |
| `backend/plugins/zoe_agent.py` | Changed | Integrates response moderation and conversation-history protection. |
| `backend/requirements-dev.txt` | New | Declares automated testing dependencies. |
| `.github/workflows/backend-ci.yml` | Changed | Installs development dependencies and the required spaCy model in CI. |
| `backend/tests/test_concurrency.py` | Changed | Uses authorized test contexts while preserving concurrency assertions. |
| `backend/tests/test_resilience.py` | Changed | Uses authorized test contexts while preserving retry assertions. |
| `backend/tests/test_streaming.py` | Changed | Makes provider-failure testing deterministic and verifies safe error frames. |
## Pseudocode

### User Story 2.1 — Stronger Security Guardrails

**1. Input validation using Pydantic**

```text
FUNCTION validate_api_request(request):
    VALIDATE request using the appropriate Pydantic model
    STRIP surrounding whitespace from string fields

    IF message is missing or empty after validation:
        RETURN request validation error

    INITIALIZE user_context with an empty dictionary if not provided
    RETURN validated request
```

**2. Content filtering and moderation**

```text
FUNCTION filter_content(content):
    LOAD configured blocked phrases

    CHECK content against blocked phrases
    REPLACE matched blocked phrases with masked characters
    RECORD matching content-filter flags

    CHECK for configured trauma-related indicators
    RECORD trauma-related flags separately

    IF blocked phrases were detected:
        RETURN filtered content with safe = False
    ELSE:
        RETURN content with safe = True
```

**3. Authentication and role-based access control**

```text
FUNCTION validate_session(token):
    RETRIEVE Keycloak public key

    IF public key is unavailable:
        RETURN invalid token result

    VERIFY token signature, issuer, audience, and expiration

    IF token verification fails:
        RETURN invalid token result

    RETURN validated session information
```

```text
FUNCTION authorize_agent_tool(user_context, tool):
    EXTRACT authenticated user roles from trusted context

    CHECK trusted authenticated roles against the role-to-tool mapping

    IF no role authorizes the requested tool:
        LOG RBAC_DENY event
        RETURN tool result with status = "denied"

    LOG RBAC_ALLOW event

    CONTINUE through the existing tool execution mechanism
    RETURN the applicable workflow result
```

**4. Sensitive-data detection and redaction**

```text
FUNCTION redact_sensitive_data(text):
    DETECT sensitive patterns using regular expressions
    MASK matching sensitive values

    RUN Presidio-based PII detection
    IDENTIFY supported sensitive entity types
    REPLACE detected entities with redaction placeholders

    IF Presidio initialization or detection fails:
        STOP the affected processing path
        RETURN or propagate a generic failure
        DO NOT continue with unredacted sensitive data

    RETURN redacted text and redaction metadata
```

**5. Input and output security checkpoints**

```text
FUNCTION process_secured_message(message):
    SANITIZE incoming message

    IF sanitized message is empty:
        RETURN input error

    REDACT sensitive information
    APPLY content filtering

    IF input is blocked:
        RETURN safe error response

    CONTINUE message processing

    SANITIZE generated response
    REDACT sensitive information
    APPLY output content filtering

    IF generated response is blocked:
        REPLACE it with a safe response

    RETURN processed response
```

### User Story 2.2 — Safe and Context-Aware Responses

**1. Final-response policy validation**

```text
FUNCTION validate_response(response, context):
    IF response is invalid or empty:
        RETURN blocked validation result

    CHECK response against configured safety policy rules

    FOR each matching rule:
        RECORD rule identifier and policy category

        IF severity is BLOCK:
            RECORD blocking violation

        ELSE IF severity is WARN:
            RECORD warning

    IF blocking violations exist:
        RETURN allowed = False with violation details

    RETURN allowed = True with warnings and matched rules

    IF unexpected validation error occurs:
        RETURN blocked validation result
```

**2. Safe fallback response handling**

```text
FUNCTION get_fallback_message(policy_result):
    IF policy_result is invalid:
        RETURN default fallback message

    READ blocking violations

    FOR each category in configured priority order:
        IF category matches a blocking violation:
            RETURN category-specific fallback message

    RETURN default fallback message
```

**3. Final-response moderation in Zoe**

```text
FUNCTION moderate_final_response(generated_response):
    SANITIZE generated response
    REDACT sensitive information
    APPLY content filtering

    IF content filtering blocks the response:
        RETURN safe replacement response

    VALIDATE response against output safety policies

    IF policy validation blocks the response:
        RETURN category-specific fallback message

    RETURN approved response

    IF moderation raises an unexpected error:
        RETURN safe replacement response
```

**4. Guardrail testing scenarios**

```text
FUNCTION run_guardrail_tests():
    TEST configured safety policy rules
    TEST safe and unsafe response examples
    TEST category-specific fallback messages
    TEST fallback priority and default handling
    TEST policy edge cases and regression scenarios
    TEST hallucination observation recording and metrics

    ASSERT expected results for each test
    REPORT passed and failed tests
```

**5. Hallucination observation tracking**

```text
FUNCTION record_hallucination_observation(reason):
    CREATE observation with:
        status = "unevaluated"
        agent_name = "zoe"
        groundedness_score = None
        reason = provided reason

    ATTEMPT to append observation to JSONL log

    IF persistence fails:
        LOG warning without interrupting message processing

    RETURN
```

```text
FUNCTION calculate_hallucination_rate(agent_name, since_timestamp):
    LOAD stored observations
    FILTER by agent and timestamp when provided

    COUNT flagged observations
    COUNT unflagged observations
    COUNT unevaluated observations

    evaluated = flagged + unflagged

    IF evaluated equals zero:
        rate = None
    ELSE:
        rate = flagged / evaluated

    RETURN observation counts and calculated rate
```
## Setup

### Packages added

The following dependencies were added to `backend/requirements.txt`:

- `presidio-analyzer==2.2.364` — Sensitive-data detection.
- `spacy==3.8.15` — Natural language processing for PII detection.

The following dependencies are installed separately:

- `en_core_web_lg` — Required spaCy English language model, installed
  using `python -m spacy download en_core_web_lg`.
- `pytest==9.1.1` — Automated guardrail testing dependency declared
  in `backend/requirements-dev.txt`.

### Shared PII analyzer and production memory

The Presidio analyzer is initialized lazily and shared across PII detector
and SecurityManager instances within the same backend process.

- Initialization is protected by a lock to prevent duplicate model loading
  during concurrent requests.
- Analyzer calls are serialized to protect concurrent access to the shared
  analyzer. This may limit PII analysis throughput under heavy concurrency.
- Separate backend worker processes maintain separate analyzer instances.
- Initialization or analysis failures fail closed rather than allowing
  unredacted sensitive data to proceed.
- Production deployments must include the required spaCy model.

The reviewer observed approximately 710 MB of memory growth during the
first analyzer initialization and another 620 MB during duplicate
initialization before analyzer sharing was introduced.

These figures are reviewer observations, not independently measured
post-fix memory savings. Local runtime and regression tests verified
single initialization and analyzer reuse. Actual production memory
consumption and concurrent throughput must be measured using the
configured worker count and representative workloads.

### Environment variables

- `LANGFUSE_PUBLIC_KEY` — Optional for the tested guardrail workflows; required to enable Langfuse client functionality.

Existing Keycloak authentication configuration must also be available for authenticated workflows. No new Keycloak environment variable names have been verified specifically for these user stories.

### Config flags

The security manager uses the following defaults:

- `rate_limiting.enabled`: `True`
- `rate_limiting.max_requests_per_minute`: `60`
- `rate_limiting.max_requests_per_hour`: `1000`
- `content_filtering.enabled`: `True`
- `content_filtering.blocked_words`: `[]`
- `content_filtering.trauma_safe_mode`: `True`
- `user_validation.require_auth`: `True`
- `user_validation.allow_anonymous`: `True`

Anonymous users may access chat without authentication but receive no
authenticated roles or permissions. RBAC-protected tools remain
unavailable to anonymous users. RBAC authorization requirements for
protected agent tools remain in place.

### Authentication context and RBAC authorization

Authenticated roles obtained from validated Keycloak sessions are the authoritative input for agent-tool authorization. Client-supplied roles, authentication flags and identity fields are not trusted as authorization evidence.

The permissions field is retained for compatibility but is not used as the authoritative input for the current agent-tool RBAC decisions. Authorization is based on authenticated roles and the role-to-tool mapping in RBACManager.

Raw JWT credentials are kept outside UserContext and are provided through request-scoped authentication context. The middleware resets this context when request processing ends. Explicitly invalid credentials on protected processing endpoints are rejected rather than treated as anonymous access.

### Fail-closed message building and error handling

Conversation history and incoming messages are subject to sensitive-data redaction before being included in the workflow message-building path.

If required redaction fails during message building, processing stops instead of forwarding potentially sensitive unredacted content to the language model. This intentionally prioritizes privacy over response availability.

Workflow failure responses use generic messages rather than raw exception details. The workflow exception logging helper retains traceback frames and the exception type while omitting the original exception message.

The outer workflow exception path also attempts to record a sanitized failed execution with generic error information, execution status and timing information. Raw request, message and provider-response objects are excluded from this failure record.

These measures reduce credential and sensitive-data exposure but do not constitute comprehensive redaction of every application log or external tracing system.

Additional configuration:

- `backend/config/blocked_terms.txt` — Configurable blocked phrases used by the content filtering layer.
- `logs/hallucination_observations.jsonl` — Default backend-relative output path for hallucination observation records, with configurable size-based rotation and backup retention.

### Migrations or seed data

- Database migrations: None.
- Database seed data: None.
- The blocked-terms configuration file must be included in the deployment.
- The spaCy English language model must be installed separately in the
  same Python environment used by the backend.
- Production deployments must follow
  `docs/release/DEPLOYMENT_CHECKLIST.md` for model installation,
  verification and memory planning.
## How to run

Run the following commands from the `ThinkLife/backend` directory.

### 1. Install dependencies

```bash
python -m pip install -r requirements.txt
```

This installs the backend runtime dependencies, including Presidio
and spaCy. The required English language model must be installed separately:

```bash
python -m spacy download en_core_web_lg
```

Verify that the model loads successfully:

```bash
python -c "import spacy; spacy.load('en_core_web_lg')"
```

Verify Presidio analyzer initialization:

```bash
python -c "from presidio_analyzer import AnalyzerEngine; AnalyzerEngine()"
```

Run these commands in the same Python environment used by the backend.
The installed model must also be available in production.

For local development and automated testing, install the development
dependencies separately:

```bash
python -m pip install -r requirements-dev.txt
```

The production backend must not bypass PII protection if model loading
or analyzer initialization fails.

### 2. Start the backend

```bash
python main.py
```

The FastAPI application starts using Uvicorn at `http://localhost:8000`.

### 3. Run automated guardrail tests

```bash
python -m pytest tests/guardrails_safety_tests/ -v
```

**Verification:** The current Epic 2 guardrail and safety suite contains 536 collected tests.

### 4. Run the full backend regression suite

```bash
python -m pytest tests/ -v --tb=short
```

**Local verification results:**

| Verification | Result |
| --- | --- |
| Epic 2 guardrail and safety tests | 536 collected |
| Other backend regression tests | 158 passed |
| Full backend test suite | 694 passed, 3 warnings |
| Existing guardrails tests | 14 passed |
| Previously reported CI test failures | All four passed locally |

The latest recorded full backend regression run completed with 694 passing tests and three warnings in the local Windows environment. Subsequent test collection confirmed 694 backend tests, including 536 Epic 2 guardrail and safety tests.

Permanent regression tests under `tests/guardrails_safety_tests/` replace the earlier temporary RBAC and PII verification scripts.

### 5. Run CI-equivalent type checking

Install mypy in the development environment:

```bash
python -m pip install mypy
```

Run the same type-checking scope and options configured in Backend CI:

```bash
python -m mypy config brain/registry_base.py brain/providers/protocol.py brain/lifecycle.py brain/resilience background plugins/registry.py plugins/echo_agent.py --config-file mypy.ini --follow-imports=silent
```

**Local verification:** Mypy 2.4.1 reported no issues in 14 source files.

This result covers the configured CI type-checking scope, not comprehensive static analysis of every backend module. GitHub CI verification of the reviewer corrections remains pending.

**Note:** Authenticated workflows require valid Keycloak configuration. Langfuse monitoring requires its applicable configuration; without the public key, the Langfuse client may be disabled.
## Acceptance criteria mapping

### User Story 2.1 — Stronger Security Guardrails

| **Task or criterion (from the epic)** | **Implemented in** | **Proof** | **Status** |
| --- | --- | --- | --- |
| 1. Implement input validation layer using Pydantic schemas | `backend/main.py` | Pydantic request models and input validation logic reviewed | Done |
| 2. Add content filtering & moderation checkpoints | `backend/brain/guardrails/security_manager.py`, `backend/brain/cortex/cortex.py`, `backend/agents/zoe/zoe_service.py` | Input and output moderation checkpoints implemented | Done |
| 3. Define role-based access controls (RBAC) for agent tools | `backend/brain/guardrails/rbac.py`, `backend/brain/cortex/workflow_engine.py`, `backend/brain/guardrails/session_manager.py` | `test_rbac_pii_regression.py`, `test_request_auth_context.py`, `test_cookie_auth_isolation.py` - RBAC and authentication regression tests passed | Done |
| 4. Add sensitive data redaction layer | `backend/brain/guardrails/pii_detector.py`, `backend/brain/guardrails/security_manager.py`, `backend/agents/zoe/zoe_service.py` | `test_rbac_pii_regression.py`, `test_shared_pii_analyzer.py`, `test_zoe_safety_integration.py` - Redaction and fail-closed regression tests passed | Done |
| 5. Document security architecture update in release document | `backend/docs/EPIC_2_SECURITY_GUARDRAILS_README.md` | Security guardrail implementation and architecture updates documented in the combined Epic 2 README | Done |

### User Story 2.2 — Safe and Context-Aware Responses

| **Task or criterion (from the epic)** | **Implemented in** | **Proof** | **Status** |
| --- | --- | --- | --- |
| 1. Introduce policy validation before final output | `backend/brain/guardrails/policy_validator.py`, `backend/agents/zoe/zoe_service.py` | Automated safety policy validation tests passed | Done |
| 2. Add fallback message when policy violation detected | `backend/brain/guardrails/fallback_handler.py`, `backend/agents/zoe/zoe_service.py` | Automated fallback response tests passed | Done |
| 3. Implement guardrail testing scenarios | `backend/tests/guardrails_safety_tests/` | 536 Epic 2 guardrail and safety tests collected; latest full backend regression run passed all 694 tests | Done |
| 4. Define hallucination observation tracking metric | `backend/brain/guardrails/hallucination_tracker.py`, `backend/agents/zoe/zoe_service.py` | `test_hallucination_tracker.py` — Automated tests passed | Done |
## Dependencies and conflicts

- **Depends on:** Existing ThinkLife backend infrastructure, including Zoe AI Companion, Cortex workflow engine, Keycloak authentication, and the shared security manager. User Stories 2.1 and 2.2 are implemented together as part of Epic 2.

- **Blocks:** No specific dependent user story has been confirmed. Integration testing should include the updated security and response-processing flows.

- **Shared files also edited by other stories:** `backend/agents/zoe/zoe_service.py`, `backend/brain/cortex/cortex.py`, `backend/brain/cortex/workflow_engine.py`, `backend/main.py`, and `backend/requirements.txt` are shared integration points. Potential conflicts should be reviewed against changes in the staging branch.

- **Suggested merge order:** Merge the combined Epic 2 implementation into `staging` after reviewing shared-file conflicts and completing the required integration checks. The designated integrator will handle the merge.
## Known limitations

- **Integration testing:** The latest recorded local backend regression run passed all 694 tests. Subsequent collection confirmed 694 backend tests, including 536 Epic 2 guardrail and safety tests. CI-equivalent type checking passed for 14 source files. GitHub CI verification, shared-environment Keycloak audience configuration, browser-based authentication and full end-to-end validation with configured external providers remain pending.

- **Hallucination observation tracking:** Zoe currently records observations as `unevaluated`, with reasons such as `insufficient_evidence` or `not_applicable`. The tracker calculates the suspected hallucination rate as flagged observations divided by evaluated observations (flagged plus unflagged). Unevaluated observations are excluded, and the rate is `None` when no evaluated observations exist. Automatic hallucination classification and groundedness scoring remain unimplemented; the current Zoe metric is an observation-tracking placeholder, not a measured hallucination rate.

- **Hallucination observation storage:** The default JSONL path is `logs/hallucination_observations.jsonl` under the backend directory. Storage is configurable through `hallucination_log_path`, `hallucination_log_max_bytes`, and `hallucination_log_backup_count`. The defaults are 5 MiB per log file and three rotated backups. Size-based rotation and cross-process file locking are implemented. Zoe offloads observation recording using `asyncio.to_thread`, and raw response excerpts are not persisted. Storage failures are reported without intentionally interrupting response processing.

- **RBAC configuration:** Role-based authorization checks are integrated into the workflow engine before tool execution. The current hardcoded mapping in `RBACManager` grants `thinklife_admin`, `thinklife_staff`, and `thinklife_user` the same permission: `tavily_search`. There is currently no permission differentiation among these three roles. Anonymous users, unrecognized roles, and unauthorized tools remain denied. Configurable and more granular role-to-tool permissions are future improvements.

- **Content filtering configuration:** The blocked-terms configuration contains temporary testing phrases that should be removed before production deployment.

- **Follow-up story:** No separate follow-up story ID has been assigned. Remaining integration and production-readiness activities will be coordinated during team integration.