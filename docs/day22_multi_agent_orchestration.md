# Day 22 - LangGraph Multi-Agent Orchestration

## Purpose
Day 22 coordinates RetailMind's support, order and inventory specialists into one workflow. The system can decompose a multi-part customer request, invoke the required capabilities, preserve shared state and produce one final answer with provenance.

## Specialists

### Support agent
Uses the Day-19 grounded RAG chain over the Day-18 FAISS knowledge base. It returns answer, passages, citations and citation audit.

### Order agent
Uses the deterministic Day-21 `RetailOperations.order_status()` lookup over Online Retail II. It reports historical recorded/cancelled status and invoice items, not live tracking.

### Inventory agent
Uses `RetailOperations.inventory_lookup()` with an exact stock code or description query. Quantities are historical net transaction quantities, not live available-to-promise stock.

## Graph architecture

```text
START
  ↓
Router
  ↓
Supervisor
  ├─ Support agent ────┐
  ├─ Order agent ──────┤
  └─ Inventory agent ──┘
          ↑             |
          └─ Supervisor-
                ↓
             Finalizer
                ↓
               END
```

Each specialist returns to the supervisor. The supervisor selects the next incomplete planned agent or finalization.

## Shared state
`RetailMindState` includes:

- messages;
- user request;
- route plan;
- completed agents;
- current agent;
- support result;
- order result;
- inventory result;
- final answer;
- errors;
- step count.

Structured results reduce context loss and make error handling explicit.

## Routing
A deterministic keyword router provides a stable fallback. An optional LLM router can produce a JSON list containing only `support`, `order`, and `inventory`. Invalid model output falls back to heuristics.

Routing examples:

- policy/FAQ -> support;
- invoice/order -> order;
- stock/availability -> inventory;
- multi-part request -> multiple agents.

## Supervisor
The supervisor checks route plan against completed agents. A maximum of eight orchestration steps prevents infinite cycles. Agents are executed sequentially in this learning implementation, which simplifies shared-state consistency and auditability.

## Finalization
The finalizer receives structured specialist evidence. Without an LLM, it concatenates clearly labeled deterministic sections. With an LLM, it is instructed to use only specialist outputs, preserve RAG citations, state historical-data limitations and avoid claiming unperformed actions.

## Checkpointing
`MemorySaver` stores graph state by thread ID within the current process. Production deployments should use durable checkpointing such as a database-backed LangGraph checkpointer and define retention/access policies.

## Error handling
A specialist error is appended to the state and marked complete so the graph can continue. Missing order/inventory records are valid tool results, not exceptions. Finalization must separate successful evidence from missing data or errors.

## Audit
Each completed workflow writes a JSONL record to:

```text
models/day22_orchestration_audit.jsonl
```

The record contains request, route plan, completed agents, specialist evidence and final answer.

## Run

```bash
python3 src/day22_multi_agent_orchestration.py
```

Prerequisites:

- trusted Day-18 vector store;
- Day-19 RAG configuration/LLM credentials;
- Online Retail II CSV;
- required LangGraph/LangChain packages and embedding model.

## Milestone test

```text
What is the damaged-item return policy,
what items are on invoice 536365,
and is stock code 85123A available?
```

Expected route: support, order, inventory, finalizer.

## Evaluation
Measure:

- routing accuracy;
- required-agent completion;
- unnecessary-agent-call rate;
- specialist result correctness;
- groundedness and citation preservation;
- missing-record behavior;
- workflow completion rate;
- latency and API cost;
- audit completeness.

## Production safeguards
This milestone remains read-only. Consequential actions require authenticated identity, authorization, explicit confirmation, idempotency, transactional APIs, durable checkpoints, retries/timeouts, least-privilege tool credentials and immutable audit logs.
