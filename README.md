# QE Agent — ChatDev Architecture for Quality Engineering

> Automated QA lifecycle powered by **communicative LLM agents** following the
> ChatDev architecture (arXiv:2307.07924, Qian et al., ACL 2024).
> Every handoff in the pipeline is a structured bilateral dialogue between two agents —
> not a function call.

---

## Table of Contents

1. [What This Is](#1-what-this-is)
2. [Core Concepts](#2-core-concepts)
3. [System Architecture](#3-system-architecture)
4. [Chat Chain — Phase & Subtask Map](#4-chat-chain--phase--subtask-map)
5. [Dialogue Loop — How Two Agents Reach Consensus](#5-dialogue-loop--how-two-agents-reach-consensus)
6. [LangGraph State Machine](#6-langgraph-state-machine)
7. [Phase Bridge — Context Propagation](#7-phase-bridge--context-propagation)
8. [Agent Flow — Per-Phase Detail](#8-agent-flow--per-phase-detail)
9. [Module Descriptions](#9-module-descriptions)
10. [Tool Registry](#10-tool-registry)
11. [Data Flow — End to End](#11-data-flow--end-to-end)
12. [Database Schema](#12-database-schema)
13. [Prerequisites & Software Versions](#13-prerequisites--software-versions)
14. [Setup & Configuration](#14-setup--configuration)
15. [Running the System](#15-running-the-system)
16. [API Reference](#16-api-reference)
17. [Extending the System](#17-extending-the-system)
18. [Verification Checklist](#18-verification-checklist)

---

## 1. What This Is

The QE Agent automates the full quality engineering lifecycle:

```
Jira ticket / PR opened
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│                    QE CHAT CHAIN                          │
│                                                           │
│  Phase 1: PLANNING  →  Phase 2: TEST GENERATION          │
│                                 │                         │
│  Phase 3: EXECUTION  ←──────────┘                        │
│       │                                                   │
│       ├── All passed → DONE                               │
│       └── Failures  → Phase 4: DEFECT DETECTION          │
└───────────────────────────────────────────────────────────┘
        │
        ▼
Jira updated with test plan, results, and bug tickets
```

**What makes it different from a simple pipeline:**
Every transition between phases is a *structured conversation* between two specialised
agents (Instructor + Assistant) that iterate until they agree on a deliverable.
No agent calls another like a function — they talk.

---

## 2. Core Concepts

### 2.1 The ChatDev Formula

```
Chat Chain C  = <P1, P2, ..., Pn>          Sequential phases
Phase Pi      = <T1, T2, ..., Tm>          Sequential subtasks per phase
Subtask Tj    = τ(C(I, A))                 Dialogue → extract solution
Dialogue C    = <I→A, A↝I> ↺              Loop until consensus
```

### 2.2 Three Pillars

```
┌─────────────────────────────────────────────────────────────────┐
│  PILLAR 1 — CHAT CHAIN                                          │
│  Workflow divided into Phases → Subtasks.                       │
│  Each Subtask is solved by exactly two agents in dialogue.      │
├─────────────────────────────────────────────────────────────────┤
│  PILLAR 2 — AGENTIZATION                                        │
│  Every agent has a locked system prompt preventing:             │
│  • Role flipping  • Instruction loops  • Fake replies           │
├─────────────────────────────────────────────────────────────────┤
│  PILLAR 3 — COMMUNICATIVE DEHALLUCINATION                       │
│  Assistant must assess completeness before producing output:    │
│  • If info missing → ask ONE clarifying question                │
│  • If info complete → produce full deliverable                  │
│  • Never produce partial/fabricated output                      │
└─────────────────────────────────────────────────────────────────┘
```

### 2.3 Consensus Definition

`<CAMEL_TASK_DONE>` signal alone is **not** consensus.
Consensus requires ALL three:

```
consensus = TASK_DONE_SIGNAL ∈ assistant_response
          ∧ artifact_present(assistant_response)     ← code block or structured doc
          ∧ ¬instructor_requesting_corrections()
```

---

## 3. System Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                            QE AGENT SYSTEM                                   │
│                                                                              │
│   ┌─────────────┐    webhook     ┌──────────────────────────────────────┐   │
│   │    JIRA     │ ─────POST────▶ │         FastAPI  (main.py)           │   │
│   │  Automation │                │   POST /webhook/jira                 │   │
│   └─────────────┘                │   GET  /runs/{ticket}                │   │
│                                  └──────────────┬───────────────────────┘   │
│                                                 │ BackgroundTask             │
│                                                 ▼                            │
│                                  ┌──────────────────────────────────────┐   │
│                                  │      QEChatChain  (LangGraph)        │   │
│                                  │                                      │   │
│                                  │  StateGraph with 11 nodes            │   │
│                                  │  ┌─────────────────────────────┐     │   │
│                                  │  │  QEAgentState (TypedDict)   │     │   │
│                                  │  │  • ticket_id / branch_name  │     │   │
│                                  │  │  • solutions: dict[str,     │     │   │
│                                  │  │      SubtaskSolution]        │     │   │
│                                  │  │  • current_context: str     │     │   │
│                                  │  │  • execution_results: dict  │     │   │
│                                  │  │  • defects_raised: list     │     │   │
│                                  │  └─────────────────────────────┘     │   │
│                                  └──────────────┬───────────────────────┘   │
│                                                 │                            │
│                   ┌─────────────────────────────┼──────────────────────┐    │
│                   │         Per-subtask          │                      │    │
│                   ▼                             ▼                      ▼    │
│         ┌──────────────────┐       ┌──────────────────┐   ┌──────────────┐ │
│         │  ChatDevSubtask  │       │   PhaseBridge    │   │ QEMemoryStore│ │
│         │                  │       │                  │   │              │ │
│         │  Instructor ───▶ │       │  Converts        │   │ PostgreSQL:  │ │
│         │       ↕ dialogue │       │  SubtaskSolution │   │  solutions   │ │
│         │  Assistant  ←─── │       │  → context block │   │  results     │ │
│         │                  │       │  for next task   │   │              │ │
│         │  τ → Solution    │       │  (carries        │   │ Milvus:      │ │
│         └──────────────────┘       │  key_decisions)  │   │  patterns    │ │
│                   │                └──────────────────┘   │  defects     │ │
│                   ▼                                        └──────────────┘ │
│         ┌──────────────────────────────────────────────────────────────┐    │
│         │                   TOOL LAYER                                  │    │
│         │  jira_fetcher  git_diff_fetcher  code_reader  ci_trigger     │    │
│         │  confluence_reader  milvus_pattern_search  log_reader  ...   │    │
│         └──────────────────────────────────────────────────────────────┘    │
│                   │                          │              │                │
│                   ▼                          ▼              ▼                │
│            ┌────────────┐           ┌─────────────┐  ┌──────────┐          │
│            │    JIRA    │           │   Git/CI    │  │  Milvus  │          │
│            │ Confluence │           │   GitHub    │  │ Postgres │          │
│            └────────────┘           └─────────────┘  └──────────┘          │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Chat Chain — Phase & Subtask Map

```
QE CHAT CHAIN
│
├── PHASE 1: PLANNING
│   │
│   ├── Subtask 1.1 — Requirements Analysis
│   │   ├── Instructor:  QA Architect
│   │   ├── Assistant:   Requirements Analyst
│   │   ├── Tools:       jira_fetcher, git_diff_fetcher, confluence_reader
│   │   └── Deliverable: Risk assessment + affected modules list
│   │
│   ├── Subtask 1.2 — Scope Definition
│   │   ├── Instructor:  QA Architect
│   │   ├── Assistant:   Dev Lead Agent
│   │   ├── Tools:       code_reader, confluence_reader, codebase_scanner
│   │   └── Deliverable: IN / OUT of scope + test boundaries
│   │
│   └── Subtask 1.3 — Test Strategy
│       ├── Instructor:  Test Manager
│       ├── Assistant:   QA Architect
│       ├── Tools:       jira_attacher
│       └── Deliverable: Test types, case counts, priority, exit criteria
│                        ↳ Attached to Jira ticket via jira_attacher()
│
├── PHASE 2: TEST GENERATION
│   │
│   ├── Subtask 2.1 — Backend Test Design
│   │   ├── Instructor:  Test Designer
│   │   ├── Assistant:   Backend Test Generator
│   │   ├── Tools:       code_reader, test_template_fetcher, milvus_pattern_search
│   │   └── Deliverable: pytest / JUnit 5 test files (no stubs)
│   │
│   ├── Subtask 2.2 — Frontend Test Design
│   │   ├── Instructor:  Test Designer
│   │   ├── Assistant:   Frontend Test Generator
│   │   ├── Tools:       code_reader, test_template_fetcher, milvus_pattern_search
│   │   └── Deliverable: Playwright / Cypress test files
│   │
│   ├── Subtask 2.3 — API Test Design
│   │   ├── Instructor:  Test Designer
│   │   ├── Assistant:   API Test Generator
│   │   ├── Tools:       openapi_spec_reader, test_template_fetcher, postman_template_fetcher
│   │   └── Deliverable: k6 scripts or Postman collection
│   │
│   └── Subtask 2.4 — Test Code Review
│       ├── Instructor:  Senior QA Reviewer
│       ├── Assistant:   Test Generator (review mode)
│       ├── Tools:       (LLM reasoning only)
│       └── Deliverable: Approved suite + review report + applied fixes
│
├── PHASE 3: EXECUTION
│   │
│   ├── Subtask 3.1 — Environment Validation
│   │   ├── Instructor:  Test Executor
│   │   ├── Assistant:   DevOps Agent
│   │   ├── Tools:       env_checker, service_health_checker
│   │   └── Deliverable: Environment readiness confirmation
│   │
│   └── Subtask 3.2 — Test Run and Collection
│       ├── Instructor:  Test Executor
│       ├── Assistant:   CI/CD Agent
│       ├── Tools:       ci_trigger, result_collector
│       └── Deliverable: Structured results (passed/failed/skipped + stack traces)
│
└── PHASE 4: DEFECT DETECTION  ← only if Phase 3 reports failures
    │
    ├── Subtask 4.1 — Failure Analysis
    │   ├── Instructor:  Defect Analyst
    │   ├── Assistant:   Log Reader Agent
    │   ├── Tools:       log_reader, code_reader, git_blame
    │   └── Deliverable: Root cause per failure (CODE_BUG / TEST_BUG / ENV_ISSUE / FLAKY)
    │
    └── Subtask 4.2 — Defect Resolution
        ├── Instructor:  Defect Analyst
        ├── Assistant:   Developer Agent
        ├── Tools:       jira_bug_creator, jira_comment_adder
        └── Deliverable: Jira bug tickets raised + QE summary comment on original ticket
```

---

## 5. Dialogue Loop — How Two Agents Reach Consensus

Each subtask follows this sequence diagram:

```
Instructor                              Assistant
    │                                       │
    │  (1) Opening instruction              │
    │  "Generate unit tests for             │
    │   PaymentService.refund()..."         │
    │──────────────────────────────────────▶│
    │                                       │
    │                                       │  [DEHALLUCINATION CHECK]
    │                                       │  "Do I have ALL info needed?"
    │                                       │  → NO: missing mock boundary info
    │                                       │
    │            (2) Clarification          │
    │◀──────────────────────────────────────│
    │  "Before I proceed: Should I mock     │
    │   StripeWebhookHandler as a           │
    │   separate dep or inline?"            │
    │                                       │
    │  (3) Clarification answer             │
    │  "Mock as separate. Webhooks          │
    │   are out of scope."                  │
    │──────────────────────────────────────▶│
    │                                       │
    │                                       │  [DEHALLUCINATION CHECK]
    │                                       │  "Do I have ALL info needed?"
    │                                       │  → YES: produce full deliverable
    │                                       │
    │            (4) Complete artifact      │
    │◀──────────────────────────────────────│
    │  ```java                              │
    │  @ExtendWith(MockitoExtension.class)  │
    │  class PaymentServiceRefundTest {     │
    │    @Mock StripeWebhookHandler wh;     │
    │    @Test void shouldRefund() {...}    │
    │    @Test void shouldHandleTimeout()   │
    │        { /* stub body */ }            │ ← STUB DETECTED
    │  }                                    │
    │  ```                                  │
    │  <CAMEL_TASK_DONE>                    │
    │                                       │
    │  [CONSENSUS CHECK]                    │
    │  ✓ task_done_signal = true           │
    │  ✓ has_artifact = true               │
    │  ✗ instructor_correcting?            │
    │  → FAIL: stub detected               │
    │                                       │
    │  (5) Specific correction feedback     │
    │  "shouldHandleTimeout() is a stub.   │
    │   Complete its body."                 │
    │──────────────────────────────────────▶│
    │                                       │
    │            (6) Fixed artifact         │
    │◀──────────────────────────────────────│
    │  [full implementation]                │
    │  <CAMEL_TASK_DONE>                    │
    │                                       │
    │  [CONSENSUS CHECK]                    │
    │  ✓ task_done_signal = true           │
    │  ✓ has_artifact = true               │
    │  ✓ instructor_correcting = false     │
    │  → CONSENSUS REACHED                 │
    │                                       │
    │       τ: Extract SubtaskSolution      │
    │  • artifact:       <final test code>  │
    │  • summary:        "5 unit tests..."  │
    │  • key_decisions:  ["Mocked webhook   │
    │                      handler"]        │
    │  • clarifications: ["Mock boundary   │
    │                      for webhook"]    │
    │                                       │
```

### Consensus Guard Logic

```python
def _consensus_reached(instructor_msg, assistant_msg) -> bool:
    has_signal    = "<CAMEL_TASK_DONE>" in assistant_msg
    has_artifact  = "```" in assistant_msg or len(assistant_msg) > 300
    still_fixing  = any(kw in instructor_msg.lower() for kw in
                        ["please fix", "is missing", "incomplete", "add the"])
    return has_signal and has_artifact and not still_fixing
```

---

## 6. LangGraph State Machine

```mermaid
stateDiagram-v2
    [*] --> requirements_analysis

    state "PHASE 1: PLANNING" as P1 {
        requirements_analysis --> scope_definition
        scope_definition --> test_strategy
    }

    state "PHASE 2: GENERATION" as P2 {
        test_strategy --> backend_tests
        backend_tests --> frontend_tests
        frontend_tests --> api_tests
        api_tests --> test_review
    }

    state "PHASE 3: EXECUTION" as P3 {
        test_review --> env_validation
        env_validation --> test_execution
    }

    state "PHASE 4: DEFECTS" as P4 {
        failure_analysis --> defect_resolution
    }

    test_execution --> failure_analysis : failed > 0
    test_execution --> [*] : failed == 0
    defect_resolution --> [*]
```

### State Shape

```
QEAgentState
├── ticket_id          str           Input from webhook
├── branch_name        str           Input from webhook
├── current_context    str           Updated after each subtask via PhaseBridge
├── solutions          dict          {"1.1_requirements_analysis": SubtaskSolution, ...}
├── execution_results  dict          {total, passed, failed, skipped, failed_tests}
├── defects_raised     list[str]     Jira ticket IDs created in Phase 4
├── auto_resolved      list[str]     Test names where auto-fix applied
├── completed_phases   list[str]     ["1.1", "1.2", ...] — audit trail
├── iteration_count    int
└── error              str | None
```

---

## 7. Phase Bridge — Context Propagation

The PhaseBridge is the mechanism that ensures downstream agents build on
prior decisions without re-deriving or contradicting them.

```
┌──────────────────────────────────────────────────┐
│  SubtaskSolution (from Subtask 2.1)              │
│                                                  │
│  subtask_name:  "2.1 Backend Test Design"        │
│  artifact:      <full JUnit 5 test code>         │
│  summary:       "5 unit tests generated..."      │
│  key_decisions: [                                │
│    "Mocked StripeWebhookHandler as separate dep" │
│    "Webhook side effects excluded from scope"    │
│    "Added idempotency test for double-refund"    │
│  ]                                               │
│  clarifications_requested: [                     │
│    "Mock boundary for StripeWebhookHandler"      │
│  ]                                               │
└────────────────────┬─────────────────────────────┘
                     │  PhaseBridge.build_context()
                     ▼
┌──────────────────────────────────────────────────┐
│  Opening context for Subtask 2.2                 │
│                                                  │
│  === CONTEXT FROM: 2.1 Backend Test Design ===   │
│                                                  │
│  WHAT WAS PRODUCED:                              │
│  [artifact excerpt]                              │
│                                                  │
│  SUMMARY:                                        │
│  5 unit tests generated for PaymentService...    │
│                                                  │
│  KEY DECISIONS (do not contradict):              │
│  - Mocked StripeWebhookHandler as separate dep   │
│  - Webhook side effects excluded from scope      │
│  - Added idempotency test for double-refund      │
│                                                  │
│  === YOUR TASK: 2.2 Frontend Test Design ===     │
└──────────────────────────────────────────────────┘
```

For Subtask 2.4 (Review), the bridge aggregates **all three** prior solutions:

```python
bridge.build_multi_context(
    solutions,
    next_subtask_name="2.4 Test Code Review",
    include_subtasks=["2.1_backend_tests", "2.2_frontend_tests", "2.3_api_tests"]
)
```

---

## 8. Agent Flow — Per-Phase Detail

### Phase 1 — Planning Agent Flow

```mermaid
sequenceDiagram
    participant W  as Webhook / Trigger
    participant QC as QEChatChain
    participant QAA as QA Architect (Instructor 1.1)
    participant RA  as Requirements Analyst (Assistant 1.1)
    participant J   as Jira API
    participant G   as Git API
    participant C   as Confluence

    W->>QC: ticket_id=PROJ-123, branch=feature/X
    QC->>QAA: Start 1.1 — Analyse requirements

    QAA->>RA: "Fetch ticket PROJ-123 and git diff for feature/X. Produce risk assessment."
    RA->>J: jira_fetcher("PROJ-123")
    J-->>RA: {summary, description, acceptance_criteria}
    RA->>G: git_diff_fetcher("feature/X")
    G-->>RA: {changed_files, diffs, commits}
    RA->>C: confluence_reader("ENG", "PaymentService architecture")
    C-->>RA: architecture docs
    RA-->>QAA: Risk assessment document + affected modules [CAMEL_TASK_DONE]

    Note over QAA,RA: τ extracts SubtaskSolution 1.1

    QC->>QC: PhaseBridge: build context for 1.2

    QAA->>RA: (now as Instructor 1.2 / Assistant 1.2 pair)
    Note over QAA,RA: Scope Definition dialogue

    QC->>QC: PhaseBridge: build context for 1.3

    Note over QAA,RA: Test Strategy dialogue
    RA->>J: jira_attacher("PROJ-123", strategy_doc, "test_strategy.md")
    J-->>RA: true
    RA-->>QAA: Strategy attached [CAMEL_TASK_DONE]
```

---

### Phase 2 — Test Generation Agent Flow

```mermaid
sequenceDiagram
    participant TD  as Test Designer (Instructor)
    participant BTG as Backend Test Generator (Assistant 2.1)
    participant FTG as Frontend Test Generator (Assistant 2.2)
    participant ATG as API Test Generator (Assistant 2.3)
    participant SQR as Senior QA Reviewer (Instructor 2.4)
    participant Mx  as Milvus
    participant FS  as File System (repo)

    TD->>BTG: "Generate unit tests for PaymentService.refund() — JUnit 5 + Mockito"

    BTG->>FS: code_reader("src/PaymentService.java")
    FS-->>BTG: source code
    BTG->>FS: test_template_fetcher("junit5")
    FS-->>BTG: template
    BTG->>Mx: milvus_pattern_search("payment refund unit test", "junit5")
    Mx-->>BTG: 3 similar patterns from history

    BTG-->>TD: [clarification] "Should I mock StripeWebhookHandler inline or as separate dep?"
    TD-->>BTG: "Mock as separate dep. Webhooks out of scope."

    BTG-->>TD: Complete JUnit 5 test file [CAMEL_TASK_DONE]
    TD-->>BTG: "shouldHandleTimeout() is a stub. Complete it."
    BTG-->>TD: Fixed test file [CAMEL_TASK_DONE]

    Note over TD,BTG: Consensus ✓  SubtaskSolution 2.1 stored

    TD->>FTG: "Generate Playwright tests for PaymentForm component"
    FTG->>FS: code_reader("src/components/PaymentForm.tsx")
    FTG->>Mx: milvus_pattern_search("payment form playwright", "playwright")
    FTG-->>TD: Complete Playwright spec [CAMEL_TASK_DONE]

    Note over TD,FTG: Consensus ✓  SubtaskSolution 2.2 stored

    TD->>ATG: "Generate k6 load tests for POST /api/v1/refunds"
    ATG->>FS: openapi_spec_reader()
    ATG-->>TD: k6 script with load thresholds [CAMEL_TASK_DONE]

    Note over TD,ATG: Consensus ✓  SubtaskSolution 2.3 stored

    SQR->>BTG: "Review all 3 test suites for flaky patterns, stubs, hardcoded values"
    BTG-->>SQR: Review report — 2 MAJOR issues found + fixes applied [CAMEL_TASK_DONE]
    SQR-->>BTG: "Approved. No blockers remaining."

    Note over SQR,BTG: Consensus ✓  SubtaskSolution 2.4 stored
```

---

### Phase 3 — Execution Agent Flow

```mermaid
sequenceDiagram
    participant TE  as Test Executor (Instructor)
    participant DA  as DevOps Agent (Assistant 3.1)
    participant CA  as CI/CD Agent (Assistant 3.2)
    participant CI  as GitHub Actions / Jenkins

    TE->>DA: "Validate staging environment before running tests"
    DA->>DA: env_checker("staging")
    DA->>DA: service_health_checker("http://staging-api:8080/health", "api-gateway")
    DA-->>TE: All 3 services healthy. READY [CAMEL_TASK_DONE]

    Note over TE,DA: Consensus ✓  SubtaskSolution 3.1 stored

    TE->>CA: "Trigger run-qe-tests.yml for branch feature/X. Collect results."
    CA->>CI: ci_trigger("run-qe-tests.yml", {branch: "feature/X"})
    CI-->>CA: run_id = "12345678"

    Note over CA,CI: Pipeline running...

    CA->>CI: result_collector("12345678")
    CI-->>CA: {total:47, passed:44, failed:3, skipped:0, failed_tests:[...]}

    CA-->>TE: Execution results: 3 failures [stack traces included] [CAMEL_TASK_DONE]

    Note over TE,CA: Consensus ✓  failed=3 → route to Phase 4
```

---

### Phase 4 — Defect Detection Agent Flow

```mermaid
sequenceDiagram
    participant DefA as Defect Analyst (Instructor)
    participant LRA  as Log Reader Agent (Assistant 4.1)
    participant DevA as Developer Agent (Assistant 4.2)
    participant CI   as GitHub Actions
    participant G    as Git
    participant J    as Jira

    DefA->>LRA: "Analyse 3 failed tests from run 12345678"

    LRA->>CI: log_reader("12345678", "ERROR")
    CI-->>LRA: 45 ERROR log lines
    LRA->>G: code_reader("src/PaymentService.java", 142, 160)
    G-->>LRA: source lines around error
    LRA->>G: git_blame("src/PaymentService.java", 155)
    G-->>LRA: {author: "dev@org.com", commit: "a3f9c2d", message: "Add partial refund"}

    LRA-->>DefA: Root cause analysis:
    Note right of LRA: Test 1: CODE_BUG — NullPointerException<br/>at PaymentService.java:155<br/>Commit a3f9c2d by dev@org.com<br/>Test 2: FLAKY — timing issue<br/>Test 3: TEST_BUG — wrong assertion

    Note over DefA,LRA: Consensus ✓  SubtaskSolution 4.1 stored

    DefA->>DevA: "File tickets for CODE_BUG. Note TEST_BUG for dev fix."

    DevA->>J: jira_bug_creator("NPE in PaymentService.refund() line 155", ..., "High", steps)
    J-->>DevA: "BUG-456"
    DevA->>J: jira_bug_creator("Flaky: refund_timeout test non-deterministic", ..., "Medium", steps)
    J-->>DevA: "BUG-457"
    DevA->>J: jira_comment_adder("PROJ-123", "QE Summary: 2 bugs filed: BUG-456, BUG-457...")
    J-->>DevA: true

    DevA-->>DefA: Tickets BUG-456, BUG-457 filed. Comment added. [CAMEL_TASK_DONE]

    Note over DefA,DevA: Consensus ✓  Chain complete
```

---

## 9. Module Descriptions

### `main.py` — API Entry Point

FastAPI application serving the Jira webhook and status endpoints. Runs the QE Chat Chain in a `BackgroundTask` so the webhook responds immediately (202 Accepted). Includes HMAC-SHA256 webhook signature verification.

```
Responsibilities:
  • Receive and validate Jira webhook payloads
  • Schedule QEChatChain.run() as a background task
  • Store final state in _run_results for status polling
  • Expose GET /runs/{ticket_id} for async status queries
  • Serve GET /graph as PNG state machine diagram
```

---

### `qe_agent/core/` — Core Engine

#### `chat_chain.py` — `QEChatChain`

The top-level LangGraph `StateGraph`. Registers all 11 subtask nodes, defines sequential edges for the chat chain, and the single conditional edge after execution. Each node is a thin wrapper that calls the corresponding phase function with `(state, llm, memory)`.

```
Key methods:
  __init__()         → builds LangGraph, instantiates LLM + memory
  _build_graph()     → registers nodes, edges, entry point, conditional routing
  _route_after_execution() → "has_failures" | "all_passed"
  run(ticket, branch) → invokes graph, returns final QEAgentState
  get_graph_png()    → returns PNG bytes of the state machine diagram
```

#### `subtask_dialogue.py` — `ChatDevSubtask`

The fundamental ChatDev unit implementing `Tj = τ(C(I, A))`. Builds two `AgentExecutor` instances (Instructor + Assistant), runs the dialogue loop, checks consensus after every assistant turn, and distils the dialogue into a `SubtaskSolution` via an LLM-powered extraction call.

```
Key methods:
  run(context)              → executes C(I,A) loop, returns SubtaskSolution
  _consensus_reached()      → checks signal + artifact + no pending corrections
  _contains_artifact()      → detects code blocks or substantial structured docs
  _extract_solution()       → calls LLM with_structured_output → SubtaskSolution
  _build_instructor_opening() → formats initial task with context block
  _build_instructor_review()  → formats review request with assistant response
```

```
Internal dialogue state:
  chat_history: list[BaseMessage]   — grows with each turn
  dialogue_history: list[dict]      — {role, content} for logging + extraction
```

#### `phase_bridge.py` — `PhaseBridge`

Converts a `SubtaskSolution` into the opening context string for the next subtask. Crucially passes `key_decisions` not just the artifact, so downstream agents cannot re-derive or contradict decisions already made.

```
Key methods:
  build_context(solution, next_name) → single-predecessor context block
  build_multi_context(solutions, name, keys) → multi-predecessor context
                                               (used by subtask 2.4 review)
```

#### `state.py` — Shared Types

Defines `SubtaskSolution` (dataclass) and `QEAgentState` (TypedDict for LangGraph). `SubtaskSolution` carries the full audit trail: artifact, summary, key_decisions, clarifications_requested, dialogue_turns, and the complete dialogue_history.

#### `memory.py` — `QEMemoryStore`

Facade over two backends:
- **`PostgresMemory`** — saves `SubtaskSolution` objects and execution results via SQLAlchemy. Used after every subtask completes.
- **`MilvusMemory`** — vector similarity search over historical test patterns and defects. Used by `milvus_pattern_search` tool in Phase 2.

---

### `qe_agent/agents/` — Agent Factory

#### `base.py` — `build_langchain_agent()` and `get_llm()`

`get_llm()` instantiates the configured LLM provider (Anthropic Claude or OpenAI GPT-4) from settings. `build_langchain_agent()` composes a LangChain `AgentExecutor` with:
- `ChatPromptTemplate` including system prompt, `chat_history` placeholder, human message, and `agent_scratchpad`
- `create_tool_calling_agent` for tool-enabled agents
- A lightweight `_NoToolExecutor` wrapper for agents with no tools (avoids tool-loop overhead)

```
Prompt template structure per agent:
  ("system",              role-locked system prompt from config/prompts.py)
  MessagesPlaceholder:    chat_history (running dialogue)
  ("human",              {input} — current instruction or review request)
  MessagesPlaceholder:    agent_scratchpad (tool call internals)
```

---

### `qe_agent/config/` — Configuration

#### `settings.py` — `Settings`

Pydantic `BaseSettings` model sourcing all configuration from environment variables / `.env` file. Includes settings for LLM provider, PostgreSQL, Milvus, Jira, Confluence, Git, CI/CD, and QE Agent behaviour. Retrieved via the cached `get_settings()` singleton.

#### `prompts.py` — System Prompts

All 14 role-locked system prompts as module-level string constants. Shared stability rules (`_INSTRUCTOR_STABILITY_RULES`, `_ASSISTANT_STABILITY_RULES`) are injected into each prompt via string interpolation. The mandatory dehallucination protocol is embedded in every assistant prompt.

```
Prompts defined:
  REQUIREMENTS_ANALYST_INSTRUCTOR / _ASSISTANT     (subtask 1.1)
  SCOPE_DEFINITION_INSTRUCTOR / _ASSISTANT         (subtask 1.2)
  TEST_STRATEGY_INSTRUCTOR / _ASSISTANT            (subtask 1.3)
  BACKEND_TEST_INSTRUCTOR / _ASSISTANT             (subtask 2.1)
  FRONTEND_TEST_INSTRUCTOR / _ASSISTANT            (subtask 2.2)
  API_TEST_INSTRUCTOR / _ASSISTANT                 (subtask 2.3)
  TEST_REVIEW_INSTRUCTOR / _ASSISTANT              (subtask 2.4)
  ENV_VALIDATION_INSTRUCTOR / _ASSISTANT           (subtask 3.1)
  TEST_EXECUTION_INSTRUCTOR / _ASSISTANT           (subtask 3.2)
  FAILURE_ANALYSIS_INSTRUCTOR / _ASSISTANT         (subtask 4.1)
  DEFECT_RESOLUTION_INSTRUCTOR / _ASSISTANT        (subtask 4.2)
  DIALOGUE_EXTRACTION_PROMPT                       (τ extraction)
```

---

### `qe_agent/tools/` — Tool Layer

#### `jira.py`

| Tool | Role | Description |
|---|---|---|
| `jira_fetcher` | Read | Fetch ticket summary, description, acceptance criteria, linked issues |
| `jira_attacher` | Write ✍ | Attach a document (test strategy) to a Jira ticket |
| `jira_bug_creator` | Write ✍ | Create a new Bug ticket with reproduction steps and severity |
| `jira_comment_adder` | Write ✍ | Post a QE summary comment on a ticket |

#### `git.py`

| Tool | Role | Description |
|---|---|---|
| `git_diff_fetcher` | Read | Changed files, unified diff, commit history for a branch vs main |
| `code_reader` | Read | Read source file with optional line range, prefixed with line numbers |
| `git_blame` | Read | Who last modified a specific line — commit hash, author, message |
| `codebase_scanner` | Read | Glob-pattern file discovery across the repo |

#### `confluence.py`

| Tool | Role | Description |
|---|---|---|
| `confluence_reader` | Read | CQL search + page content fetch, HTML stripped to text |
| `openapi_spec_reader` | Read | Auto-discover or read OpenAPI/Swagger spec from repo |

#### `ci.py`

| Tool | Role | Description |
|---|---|---|
| `env_checker` | Read | Check all required services for a named environment |
| `service_health_checker` | Read | Ping a single service health URL |
| `log_reader` | Read | Read CI run logs filtered by level (ERROR/WARN/INFO/ALL) |
| `ci_trigger` | Write ✍ | Dispatch GitHub Actions workflow or Jenkins job |
| `result_collector` | Read | Poll CI run until completion, parse test results |

Supports two CI providers via `CI_PROVIDER` env var: `github_actions` and `jenkins`.

#### `vector_store.py`

| Tool | Role | Description |
|---|---|---|
| `milvus_pattern_search` | Read | Semantic search for similar historical test patterns |
| `test_template_fetcher` | Read | Canonical test file template for a tech stack (pytest / junit5 / playwright / k6) |
| `postman_template_fetcher` | Read | Starter Postman collection v2.1 JSON structure |

#### `registry.py`

Defines `TOOL_REGISTRY` — a dict mapping each subtask key to `{"instructor": [...], "assistant": [...]}` tool lists. `get_tools(subtask_key, role)` is the single access point used by all phase functions. Enforces that write tools (Jira, CI trigger) are assistant-only.

---

### `qe_agent/phases/` — Phase Implementations

Each phase module contains one function per subtask. All functions share the same signature:

```python
def run_<subtask>(state: dict, llm, memory) -> dict:
    # 1. Build task_description from state context
    # 2. Instantiate ChatDevSubtask with prompts + tools
    # 3. Call subtask.run(state["current_context"])
    # 4. Persist solution via memory.save_solution()
    # 5. Update solutions dict in state
    # 6. Build next_context via PhaseBridge
    # 7. Return updated state dict
```

#### `planning.py`
- `run_requirements_analysis` — fetches Jira + git diff, produces risk matrix
- `run_scope_definition` — reads source + Confluence, defines test boundaries
- `run_test_strategy` — produces test plan document, attaches to Jira

#### `generation.py`
- `run_backend_tests` — generates pytest/JUnit 5 files from source + Milvus patterns
- `run_frontend_tests` — generates Playwright/Cypress from component files
- `run_api_tests` — generates k6/Postman from OpenAPI spec
- `run_test_review` — reviews all three suites, applies fixes for blockers

#### `execution.py`
- `run_env_validation` — health-checks all required services before test run
- `run_test_execution` — triggers CI pipeline, collects structured results
- `_parse_execution_results` — extracts `{total, passed, failed}` dict from artifact text

#### `defect_detection.py`
- `run_failure_analysis` — classifies each failure (CODE_BUG / TEST_BUG / ENV_ISSUE / FLAKY)
- `run_defect_resolution` — files Jira tickets for confirmed bugs, posts QE summary
- `_extract_ticket_ids` — regex-extracts Jira keys from resolution artifact

---

### `qe_agent/db/` — Persistence Layer

#### `models.py`

Three SQLAlchemy ORM models:

| Model | Purpose |
|---|---|
| `WorkflowRun` | One row per triggered QE chain invocation |
| `SubtaskSolutionRecord` | One row per completed subtask dialogue — stores artifact, decisions, full dialogue history |
| `ExecutionResultRecord` | One row per CI test run — stores pass/fail counts and failure details |

---

## 10. Tool Registry

Each tool is a `@tool`-decorated LangChain function. The registry enforces
**role-scoped access** — instructors generally have no write tools.

```
SUBTASK                     INSTRUCTOR TOOLS              ASSISTANT TOOLS
─────────────────────────────────────────────────────────────────────────────
1.1 Requirements Analysis   jira_fetcher                  jira_fetcher
                            git_diff_fetcher              git_diff_fetcher
                                                          confluence_reader

1.2 Scope Definition        jira_fetcher                  code_reader
                                                          confluence_reader
                                                          codebase_scanner

1.3 Test Strategy           (none)                        jira_attacher ✍

2.1 Backend Tests           (none)                        code_reader
                                                          test_template_fetcher
                                                          milvus_pattern_search

2.2 Frontend Tests          (none)                        code_reader
                                                          test_template_fetcher
                                                          milvus_pattern_search

2.3 API Tests               (none)                        openapi_spec_reader
                                                          test_template_fetcher
                                                          postman_template_fetcher

2.4 Test Review             (none)                        (LLM reasoning only)

3.1 Env Validation          (none)                        env_checker
                                                          service_health_checker

3.2 Test Execution          (none)                        ci_trigger ✍
                                                          result_collector

4.1 Failure Analysis        (none)                        log_reader
                                                          code_reader
                                                          git_blame

4.2 Defect Resolution       (none)                        jira_bug_creator ✍
                                                          jira_comment_adder ✍

✍ = write/mutation tool (assistant-only by design)
```

---

## 11. Data Flow — End to End

```mermaid
sequenceDiagram
    participant JW as Jira Webhook
    participant API as FastAPI
    participant QC as QEChatChain<br/>(LangGraph)
    participant SD as ChatDevSubtask
    participant PB as PhaseBridge
    participant DB as PostgreSQL
    participant MV as Milvus

    JW->>API: POST /webhook/jira<br/>{ticket_id, branch_name}
    API-->>JW: 202 Accepted
    API->>QC: run(ticket_id, branch_name) [background]

    loop For each subtask node in StateGraph
        QC->>SD: run(context_from_previous)
        Note over SD: Instructor opens dialogue<br/>Assistant responds (may clarify)<br/>Loop until consensus
        SD->>MV: milvus_pattern_search (Phase 2 only)
        MV-->>SD: similar test patterns
        SD-->>QC: SubtaskSolution{artifact, key_decisions}
        QC->>PB: build_context(solution, next_task)
        PB-->>QC: formatted context block
        QC->>DB: save_solution(ticket_id, solution)
    end

    Note over QC: After Phase 3 execution:
    alt failed > 0
        QC->>SD: run failure_analysis subtask
        QC->>SD: run defect_resolution subtask
        SD->>JW: jira_bug_creator (creates BUG tickets)
    else all passed
        Note over QC: Chain complete
    end

    QC->>JW: jira_comment_adder (QE summary)
    API->>API: store final state in _run_results
```

---

## 12. Database Schema

```
┌────────────────────────────────┐
│       qe_workflow_runs         │
├────────────────────────────────┤
│ id           INTEGER PK        │
│ ticket_id    VARCHAR(64) IDX   │
│ branch_name  VARCHAR(255)      │
│ status       VARCHAR(32)       │  running | completed | failed
│ started_at   TIMESTAMPTZ       │
│ completed_at TIMESTAMPTZ       │
│ error_message TEXT             │
│ defects_raised TEXT            │  JSON list of ticket IDs
│ phases_completed TEXT          │  JSON list of phase names
└───────────────┬────────────────┘
                │ 1:N
                ▼
┌────────────────────────────────┐
│   subtask_solution_records     │
├────────────────────────────────┤
│ id              INTEGER PK     │
│ run_id          FK → runs      │
│ ticket_id       VARCHAR(64)    │
│ subtask_name    VARCHAR(128)   │
│ solution_key    VARCHAR(64)    │  e.g. "2.1_backend_tests"
│ artifact        TEXT           │  test code / plan doc
│ summary         TEXT           │
│ key_decisions   TEXT           │  JSON list
│ clarifications  TEXT           │  JSON list
│ dialogue_turns  INTEGER        │
│ dialogue_history TEXT          │  JSON [{role, content}]
│ consensus_reached BOOLEAN      │
│ created_at      TIMESTAMPTZ    │
└────────────────────────────────┘
                │ 1:N (via run)
                ▼
┌────────────────────────────────┐
│   execution_result_records     │
├────────────────────────────────┤
│ id              INTEGER PK     │
│ run_id          FK → runs      │
│ ticket_id       VARCHAR(64)    │
│ ci_run_id       VARCHAR(128)   │  GitHub Actions / Jenkins run ID
│ total           INTEGER        │
│ passed          INTEGER        │
│ failed          INTEGER        │
│ skipped         INTEGER        │
│ failed_tests    TEXT           │  JSON [{name, error, stack_trace}]
│ duration_seconds INTEGER       │
│ created_at      TIMESTAMPTZ    │
└────────────────────────────────┘
```

### Milvus Collections

```
test_patterns collection
  Fields: embedding(float[1536]), description(str), code(str),
          tech_stack(str), source(str)
  Index:  COSINE / HNSW
  Filter: tech_stack == "pytest" | "junit5" | "playwright" | ...

historical_defects collection
  Fields: embedding(float[1536]), summary(str), root_cause(str),
          resolution(str), jira_id(str)
  Index:  COSINE / HNSW
```

---

## 13. Prerequisites & Software Versions

Everything required to install, run, and operate the QE Agent system.

---

### Runtime Platform

| Software | Minimum Version | Recommended | Notes |
|---|---|---|---|
| **Python** | 3.11 | 3.12 | Required for `TypedDict` + `dataclass` features used in state |
| **pip** | 23.0 | latest | `pip install --upgrade pip` before installing |
| **Docker Engine** | 24.0 | 27.x | Required to run Postgres and Milvus |
| **Docker Compose** | v2.20 | v2.29+ | v2 syntax (`docker compose`, not `docker-compose`) |
| **Git** | 2.40 | latest | Used by GitPython for diff and blame operations |

Verify your versions:

```bash
python3 --version          # Python 3.11.x or higher
pip3 --version             # pip 23.x or higher
docker --version           # Docker version 24.x or higher
docker compose version     # Docker Compose version v2.20 or higher
git --version              # git version 2.40 or higher
```

---

### Operating System Compatibility

| OS | Status | Notes |
|---|---|---|
| macOS 13 (Ventura) or later | ✅ Fully supported | Default dev platform |
| Ubuntu 22.04 LTS | ✅ Fully supported | Recommended for production |
| Ubuntu 24.04 LTS | ✅ Fully supported | |
| Debian 12 (Bookworm) | ✅ Fully supported | |
| Windows 11 (WSL2) | ⚠️ Supported via WSL2 | Run all commands inside WSL2 Ubuntu |
| Windows (native) | ❌ Not supported | GitPython and some tools require POSIX |

---

### System Packages

Install these system packages before the Python dependencies:

#### macOS

```bash
brew install python@3.12 git curl graphviz libpq

# If using PostgreSQL client tools directly
brew install postgresql@16
```

#### Ubuntu / Debian

```bash
sudo apt-get update && sudo apt-get install -y \
    python3.12 python3.12-venv python3-pip \
    git curl wget \
    graphviz \
    libpq-dev \
    gcc \
    build-essential
```

> `graphviz` is optional — only needed for `GET /graph` PNG diagram endpoint.
> `libpq-dev` and `gcc` are required to compile `psycopg2-binary`.

---

### Infrastructure Services

| Service | Version | Port | Purpose |
|---|---|---|---|
| **PostgreSQL** | 16 (Alpine) | 5432 | Stores solutions, execution results, workflow runs |
| **Milvus Standalone** | 2.4.9 | 19530 (gRPC), 9091 (HTTP) | Vector store for test patterns and historical defects |
| **etcd** | 3.5.14 | 2379 | Milvus metadata coordination |
| **MinIO** | RELEASE.2024-05-28 | 9000, 9001 | Milvus object storage |

All infrastructure services are defined in `docker-compose.yml` and start automatically:

```bash
docker compose up -d postgres etcd minio milvus
docker compose ps   # verify all services are healthy
```

Minimum host resources for all services:

| Resource | Minimum | Recommended |
|---|---|---|
| CPU | 4 cores | 8 cores |
| RAM | 8 GB | 16 GB |
| Disk | 20 GB free | 50 GB free |

---

### Python Package Versions

All packages are pinned in `requirements.txt`. Key dependencies:

| Package | Version | Purpose |
|---|---|---|
| **fastapi** | ≥ 0.111.0 | REST API and webhook server |
| **uvicorn[standard]** | ≥ 0.30.0 | ASGI server (includes websockets + httptools) |
| **pydantic** | ≥ 2.7.0 | Request/response validation, settings |
| **pydantic-settings** | ≥ 2.3.0 | `.env` file loading |
| **langchain** | ≥ 0.2.0 | Agent framework, tool calling |
| **langchain-core** | ≥ 0.2.0 | Base classes, messages, prompts |
| **langchain-community** | ≥ 0.2.0 | Community integrations |
| **langchain-anthropic** | ≥ 0.1.15 | Anthropic Claude integration |
| **langchain-openai** | ≥ 0.1.8 | OpenAI GPT-4 integration |
| **langgraph** | ≥ 0.1.5 | StateGraph orchestration (Chat Chain) |
| **anthropic** | ≥ 0.28.0 | Anthropic SDK |
| **openai** | ≥ 1.30.0 | OpenAI SDK |
| **sqlalchemy** | ≥ 2.0.30 | ORM for PostgreSQL |
| **alembic** | ≥ 1.13.1 | Database schema migrations |
| **asyncpg** | ≥ 0.29.0 | Async PostgreSQL driver |
| **psycopg2-binary** | ≥ 2.9.9 | Sync PostgreSQL driver |
| **pymilvus** | ≥ 2.4.3 | Milvus Python client |
| **atlassian-python-api** | ≥ 3.41.0 | Jira + Confluence REST client |
| **gitpython** | ≥ 3.1.43 | Git repo operations (diff, blame) |
| **httpx** | ≥ 0.27.0 | Async HTTP client (CI/CD API calls) |
| **requests** | ≥ 2.32.0 | Sync HTTP (fallback) |
| **python-dotenv** | ≥ 1.0.1 | `.env` file support |
| **tenacity** | ≥ 8.3.0 | Retry logic for flaky external calls |
| **structlog** | ≥ 24.2.0 | Structured logging |

Install all at once:

```bash
pip install -r requirements.txt
```

---

### LLM Provider Credentials

You need **one** of the following:

#### Option A — Anthropic Claude (Recommended)

1. Create account at [console.anthropic.com](https://console.anthropic.com)
2. Generate an API key under **API Keys**
3. Set in `.env`:
   ```
   LLM_PROVIDER=anthropic
   ANTHROPIC_API_KEY=sk-ant-api03-...
   LLM_MODEL=claude-sonnet-4-6
   ```

| Model | Use Case |
|---|---|
| `claude-sonnet-4-6` | Default — best balance of quality and speed |
| `claude-opus-4-6` | Maximum reasoning quality (slower, higher cost) |
| `claude-haiku-4-5-20251001` | Fast iteration / development testing |

#### Option B — OpenAI GPT-4

1. Create account at [platform.openai.com](https://platform.openai.com)
2. Generate an API key under **API Keys**
3. Set in `.env`:
   ```
   LLM_PROVIDER=openai
   OPENAI_API_KEY=sk-proj-...
   LLM_MODEL=gpt-4o
   ```

> **Note:** If using Anthropic as LLM provider but want Milvus vector search, you still need an `OPENAI_API_KEY` because the embedding model (`text-embedding-3-small`) is OpenAI-only. Set both keys if mixing providers.

---

### External Service Accounts

#### Jira (Required)

| Requirement | Details |
|---|---|
| Jira version | Jira Cloud (SaaS) or Jira Server ≥ 9.0 |
| Account type | Any Jira user with project access |
| API token | Generate at: [id.atlassian.com/manage-profile/security/api-tokens](https://id.atlassian.com/manage-profile/security/api-tokens) |
| Permissions needed | Read issues, Create issues (bugs), Add attachments, Add comments |

```bash
JIRA_SERVER=https://yourorg.atlassian.net
JIRA_USER=your.email@yourorg.com
JIRA_API_TOKEN=ATATT3xFfGF0...
JIRA_PROJECT_KEY=QA
```

#### Confluence (Optional — used in Subtasks 1.1 and 1.2)

| Requirement | Details |
|---|---|
| Confluence version | Confluence Cloud or Server ≥ 7.0 |
| API token | Same token as Jira if using Atlassian Cloud |
| Permissions needed | Read spaces and pages |

```bash
CONFLUENCE_SERVER=https://yourorg.atlassian.net
CONFLUENCE_USER=your.email@yourorg.com
CONFLUENCE_API_TOKEN=ATATT3xFfGF0...
CONFLUENCE_SPACE=ENG
```

#### GitHub (Required for CI/CD)

| Requirement | Details |
|---|---|
| GitHub version | GitHub.com (cloud) or GitHub Enterprise ≥ 3.8 |
| Token type | Personal Access Token (classic) or Fine-grained PAT |
| Scopes needed | `repo`, `actions:read`, `actions:write` |

```bash
GITHUB_TOKEN=ghp_...
GITHUB_REPO=your-org/your-repo
CI_PROVIDER=github_actions
```

#### Jenkins (Alternative CI — if not using GitHub Actions)

```bash
CI_PROVIDER=jenkins
JENKINS_URL=http://jenkins.yourorg.com:8080
JENKINS_USER=admin
JENKINS_TOKEN=your_api_token
```

#### Source Repository (Required)

The system reads source code via GitPython from a **local clone** of the repository:

```bash
GIT_REPO_PATH=/path/to/local/clone/of/your/repo
```

The host running QE Agent must have the target repository cloned and kept up to date.

---

### Optional Tools (for test execution consumers)

These are not installed by QE Agent itself but are required by the CI pipelines
that QE Agent triggers and whose results it collects:

| Tool | Version | Purpose |
|---|---|---|
| **pytest** | ≥ 8.0 | Python backend test runner |
| **pytest-cov** | ≥ 5.0 | Coverage reporting for pytest |
| **JUnit 5 / Maven** | JUnit 5.10 / Maven 3.9 | Java backend test runner |
| **Playwright** | ≥ 1.44 | Frontend E2E test runner (Node 18+) |
| **Cypress** | ≥ 13.0 | Alternative frontend runner (Node 18+) |
| **k6** | ≥ 0.51 | Performance / API load testing |
| **Node.js** | ≥ 18 LTS | Required by Playwright, Cypress, k6 |
| **Java** | ≥ 17 LTS | Required for JUnit 5 |

These must be available in the CI environment (Docker image or GitHub Actions runner).

---

### Quick Prerequisites Check Script

Run this to verify your local environment before starting:

```bash
#!/usr/bin/env bash
echo "=== QE Agent Prerequisites Check ==="

check() {
    local name=$1; local cmd=$2; local min=$3
    if result=$(eval "$cmd" 2>&1); then
        echo "✅  $name: $result"
    else
        echo "❌  $name: NOT FOUND — install $min or later"
    fi
}

check "Python"        "python3 --version"          "3.11"
check "pip"           "pip3 --version"             "23.0"
check "Docker"        "docker --version"           "24.0"
check "Docker Compose" "docker compose version"    "v2.20"
check "Git"           "git --version"              "2.40"
check "curl"          "curl --version | head -1"   "any"
check "graphviz"      "dot -V"                     "optional"

echo ""
echo "=== API Key Check ==="
[[ -n "$ANTHROPIC_API_KEY" ]] && echo "✅  ANTHROPIC_API_KEY set" || echo "⚠️   ANTHROPIC_API_KEY not set"
[[ -n "$OPENAI_API_KEY"    ]] && echo "✅  OPENAI_API_KEY set"    || echo "⚠️   OPENAI_API_KEY not set (needed for embeddings)"
[[ -n "$JIRA_API_TOKEN"    ]] && echo "✅  JIRA_API_TOKEN set"    || echo "❌  JIRA_API_TOKEN not set"
[[ -n "$GITHUB_TOKEN"      ]] && echo "✅  GITHUB_TOKEN set"      || echo "❌  GITHUB_TOKEN not set"
```

---

## 14. Setup & Configuration

### Step 1 — Clone and configure

```bash
git clone <repo-url>
cd qe_agent
cp .env.example .env
```

Edit `.env` with your values:

```bash
# Minimum required for basic operation
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...

JIRA_SERVER=https://yourorg.atlassian.net
JIRA_USER=you@yourorg.com
JIRA_API_TOKEN=your_token

GIT_REPO_PATH=/path/to/your/codebase

GITHUB_TOKEN=ghp_...
GITHUB_REPO=org/repo
```

### Step 1 — Clone and configure

```bash
git clone <repo-url>
cd qe_agent
cp .env.example .env
```

Edit `.env` with your values:

```bash
# Minimum required for basic operation
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...

JIRA_SERVER=https://yourorg.atlassian.net
JIRA_USER=you@yourorg.com
JIRA_API_TOKEN=your_token

GIT_REPO_PATH=/path/to/your/codebase

GITHUB_TOKEN=ghp_...
GITHUB_REPO=org/repo
```

### Step 2 — Start infrastructure

```bash
docker compose up -d postgres etcd minio milvus
# Wait for health checks to pass (~30s)
docker compose ps
```

### Step 3 — Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4 — Run the API

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Or run everything via Docker (API + all infrastructure):

```bash
docker compose up -d
docker compose logs -f qe_agent   # follow API logs
```

---

## 15. Running the System

### Via Jira Webhook

Configure a Jira Automation rule:
- **Trigger:** Issue transitioned to "Ready for QA" or PR opened
- **Action:** Send web request
  - URL: `https://your-qe-agent.com/webhook/jira`
  - Method: `POST`
  - Body:
    ```json
    {
      "ticket_id": "{{issue.key}}",
      "branch_name": "{{issue.fields.customfield_branch}}",
      "event_type": "status_changed"
    }
    ```

### Via curl (dev/testing)

```bash
# Trigger a QE chain
curl -X POST http://localhost:8000/webhook/jira \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "PROJ-123",
    "branch_name": "feature/payment-refund",
    "event_type": "pr_opened"
  }'

# Poll status
curl http://localhost:8000/runs/PROJ-123

# View the LangGraph state machine diagram
curl http://localhost:8000/graph --output graph.png && open graph.png
```

### Example Status Response

```json
{
  "ticket_id": "PROJ-123",
  "phases_completed": ["1.1", "1.2", "1.3", "2.1", "2.2", "2.3", "2.4", "3.1", "3.2", "4.1", "4.2"],
  "defects_raised": ["BUG-456", "BUG-457"],
  "execution_summary": {
    "total": 47,
    "passed": 44,
    "failed": 3,
    "skipped": 0
  },
  "error": null
}
```

---

## 16. API Reference

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/webhook/jira` | Trigger QE chain from Jira event |
| `GET`  | `/runs/{ticket_id}` | Poll run status and results |
| `GET`  | `/health` | Liveness check (returns LLM config) |
| `GET`  | `/graph` | PNG diagram of the LangGraph state machine |
| `GET`  | `/docs` | Swagger UI (auto-generated) |
| `GET`  | `/` | Service info |

### Webhook Payload Schema

```typescript
{
  ticket_id:    string   // Jira key, e.g. "PROJ-123"
  branch_name:  string   // e.g. "feature/PROJ-123-payment-refund"
  event_type:   string   // "issue_updated" | "pr_opened" | "status_changed"
  triggered_by: string?  // Optional: Jira user display name
}
```

---

## 17. Extending the System

### Adding a New Subtask

1. **Add a prompt pair** in [`qe_agent/config/prompts.py`](qe_agent/config/prompts.py):
   ```python
   MY_SUBTASK_INSTRUCTOR = f"""
   You are a [Role] acting as INSTRUCTOR...
   {_INSTRUCTOR_STABILITY_RULES}
   COMPLETION: "Output approved. {TASK_DONE_SIGNAL}"
   """
   MY_SUBTASK_ASSISTANT = f"""
   You are a [Role] acting as ASSISTANT...
   {_ASSISTANT_STABILITY_RULES}
   """
   ```

2. **Register tools** in [`qe_agent/tools/registry.py`](qe_agent/tools/registry.py):
   ```python
   "5.1_my_subtask": {
       "instructor": [],
       "assistant":  [code_reader, my_new_tool],
   }
   ```

3. **Create the phase function** in the appropriate phase file:
   ```python
   def run_my_subtask(state: dict, llm, memory) -> dict:
       subtask = ChatDevSubtask(
           subtask_name="5.1 My Subtask",
           instructor_system_prompt=MY_SUBTASK_INSTRUCTOR,
           assistant_system_prompt=MY_SUBTASK_ASSISTANT,
           task_description="...",
           instructor_tools=get_tools("5.1_my_subtask", "instructor"),
           assistant_tools=get_tools("5.1_my_subtask", "assistant"),
           llm=llm,
       )
       solution = subtask.run(state["current_context"])
       ...
   ```

4. **Wire into LangGraph** in [`qe_agent/core/chat_chain.py`](qe_agent/core/chat_chain.py):
   ```python
   workflow.add_node("my_subtask", self._node_my_subtask)
   workflow.add_edge("previous_node", "my_subtask")
   workflow.add_edge("my_subtask", "next_node")
   ```

### Adding a New Tool

```python
# qe_agent/tools/my_tools.py
from langchain_core.tools import tool

@tool
def my_tool(param: str) -> dict:
    """
    Clear docstring — the LLM uses this to decide when to call the tool.
    Be specific about what the tool does, what param means, and what it returns.
    """
    ...
```

Then import and add to the appropriate entries in `TOOL_REGISTRY`.

### Switching LLM Provider

```bash
# .env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-4o
```

No code changes needed — `get_llm()` in [`agents/base.py`](qe_agent/agents/base.py) handles both providers.

---

## 18. Verification Checklist

Before deploying, verify these behaviours from the spec:

- [ ] **Dehallucination fires:** Give the backend generator a vague instruction with missing context. Confirm it asks ONE clarifying question before producing output.
- [ ] **Stub rejection works:** If the assistant produces a test with an empty body, the instructor must reject it and request a complete implementation.
- [ ] **Key decisions propagate:** Decisions made in Subtask 2.1 (e.g. "mock StripeWebhookHandler") must appear in the opening context of Subtask 2.2.
- [ ] **Role stability holds:** Run 10 dialogue turns. The instructor must never write code. The assistant must never change requirements.
- [ ] **CAMEL_TASK_DONE is gated:** `<CAMEL_TASK_DONE>` only appears alongside a real code block — not a one-line "I'm done" message.
- [ ] **Conditional skip works:** Trigger a run where all tests pass. Confirm Subtask 4.1 and 4.2 are not executed.
- [ ] **Jira attachment fires:** After Subtask 1.3, the Jira ticket must have `test_strategy.md` attached.
- [ ] **Bug tickets are created:** A failing test with `CODE_BUG` classification must result in a new Jira ticket with reproduction steps.
- [ ] **Max turns fallback:** Set `max_turns=2` for testing. Confirm the chain continues with the best partial solution rather than crashing.
- [ ] **DB persistence:** After a run completes, query `subtask_solution_records` and confirm all 11 subtasks are stored with their dialogue history.

---

## References

- ChatDev paper: [arXiv:2307.07924](https://arxiv.org/abs/2307.07924) — Qian et al., ACL 2024
- LangGraph docs: [langchain-ai.github.io/langgraph](https://langchain-ai.github.io/langgraph)
- LangChain tool calling: [python.langchain.com](https://python.langchain.com)
- Milvus vector DB: [milvus.io/docs](https://milvus.io/docs)

---

*Built by Ganesh — Publicis Sapient*
*Architecture: ChatDev (Communicative Agents for Software Development)*
