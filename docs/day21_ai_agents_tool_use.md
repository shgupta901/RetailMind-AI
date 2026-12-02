# Day 21 - Tool-Using Retail Operations Agent

## Purpose
Day 21 lets RetailMind perform read-only order and inventory lookups through LangChain tools. The LLM selects the correct function and supplies arguments, while deterministic Python tools own the transaction facts.

## Dataset
The project uses UCI Online Retail II, containing historical transactions with fields such as:

- invoice number;
- stock code;
- item description;
- quantity;
- invoice date;
- unit price;
- customer ID;
- country.

Common export column aliases are normalized.

## Data limitation
Online Retail II is not a live operational system. It does not provide carrier tracking, delivery state, warehouse available-to-promise inventory or real-time reservation data.

RetailMind therefore states:

- order status is historical recorded/cancelled transaction status;
- inventory is estimated historical net quantity;
- no result should be represented as live stock or shipment tracking.

This limitation is included in tool descriptions and outputs.

## Deterministic operations layer
`RetailOperations` builds two read-only views:

### Order lookup
Input:

```text
invoice_number
customer_id (optional)
```

Output includes historical status, invoice date, country, line items and calculated historical order value. Customer ID can provide a simple invoice-match check, but production systems require authenticated identity and authorization.

### Inventory lookup
Input:

```text
stock_code
or description_query
```

An exact stock code returns its product description and net historical transaction quantity. A description query performs token-overlap matching and returns up to five candidates.

## LangChain tools
The operations are exposed as:

```text
check_order_status
check_inventory
```

Tool docstrings specify intent, input expectations and limitations. The LLM uses provider function-calling to choose and populate tools.

## Agent loop
The implementation uses a bounded tool-calling loop:

```text
user question
-> LLM tool selection
-> deterministic tool execution
-> ToolMessage returned to LLM
-> optional additional tool
-> concise final answer
```

A maximum of six tool rounds prevents uncontrolled loops.

## Multi-tool support
A compound question may call both order and inventory tools. The audit log records:

- user question;
- final answer;
- tool name;
- tool arguments;
- raw tool output.

Audit file:

```text
models/day21_agent_audit.jsonl
```

## No-result behavior
Tools return `found=false` when no record matches. The system prompt prohibits invented results and asks the assistant to request only a useful missing identifier.

## LLM configuration
Use environment variables:

```bash
export LLM_PROVIDER=openai
export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-4o-mini"
```

or:

```bash
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY="..."
export ANTHROPIC_MODEL="claude-3-5-haiku-latest"
```

Never commit API keys.

## Day-19 RAG connection
Policy/product knowledge remains with Day-19 grounded RAG. Operational facts use Day-21 tools. A request can invoke both paths and present separate provenance.

## Run

```bash
python3 src/day21_tool_using_agent.py
```

Place the Online Retail II CSV at `data/online_retail_II.csv` and configure an LLM provider.

## Production safeguards
This increment is read-only. Adding mutations requires:

- authenticated identity;
- role/record-level authorization;
- confirmation before consequential action;
- idempotency keys;
- transactional APIs;
- timeouts/retries/circuit breakers;
- monitoring and immutable audit trails;
- protection against prompt injection in tool outputs;
- human escalation.

## Day 22 handoff
Day 22 can orchestrate specialized support, order and inventory agents into one workflow, while maintaining explicit routing, state, error handling and provenance.
