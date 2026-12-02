"""RetailMind AI - Day 21: tool-using order and inventory agent.

Libraries: LangChain agents/tools and an LLM API.
Dataset: local Online Retail II export cleaned into transaction records.

Expected CSV: data/online_retail_II.csv
Useful columns: Invoice, StockCode, Description, Quantity, InvoiceDate,
Price, Customer ID, Country. Column aliases are normalized by the loader.

This learning agent performs READ-ONLY lookups. It does not modify orders,
issue refunds, reserve stock, or place purchases.
"""

from pathlib import Path
import csv
import json
import os
import re
from collections import defaultdict
from datetime import datetime
from typing import Optional

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

DATA_PATH = "data/online_retail_II.csv"
AUDIT_PATH = "models/day21_agent_audit.jsonl"
MAX_TOOL_ROUNDS = 6


def normalize_row(row):
    aliases = {
        "invoice": ["Invoice", "InvoiceNo"],
        "stock_code": ["StockCode"],
        "description": ["Description"],
        "quantity": ["Quantity"],
        "invoice_date": ["InvoiceDate"],
        "price": ["Price", "UnitPrice"],
        "customer_id": ["Customer ID", "CustomerID"],
        "country": ["Country"],
    }
    def first(names, default=""):
        for name in names:
            if name in row and row[name] not in (None, ""):
                return str(row[name]).strip()
        return default
    invoice = first(aliases["invoice"])
    stock_code = first(aliases["stock_code"])
    description = first(aliases["description"])
    quantity = int(float(first(aliases["quantity"], "0")))
    price = float(first(aliases["price"], "0"))
    return {
        "invoice": invoice,
        "stock_code": stock_code,
        "description": description,
        "quantity": quantity,
        "invoice_date": first(aliases["invoice_date"]),
        "price": price,
        "customer_id": first(aliases["customer_id"]),
        "country": first(aliases["country"]),
        "is_cancelled": invoice.upper().startswith("C") or quantity < 0,
    }


def load_transactions(path=DATA_PATH, limit=None):
    records = []
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as file:
        reader = csv.DictReader(file)
        for index, row in enumerate(reader):
            if limit is not None and index >= limit:
                break
            record = normalize_row(row)
            if record["invoice"] and record["stock_code"]:
                records.append(record)
    if not records:
        raise ValueError("No valid Online Retail transactions were loaded.")
    return records


class RetailOperations:
    """In-memory read-only views over Online Retail II transactions."""
    def __init__(self, records):
        self.records = records
        self.orders = defaultdict(list)
        self.stock = defaultdict(int)
        self.descriptions = {}
        for row in records:
            self.orders[row["invoice"]].append(row)
            self.descriptions[row["stock_code"]] = row["description"]
            # Learning approximation: net historical quantity, not live ERP stock.
            self.stock[row["stock_code"]] += row["quantity"]

    def order_status(self, invoice_number, customer_id=None):
        invoice = str(invoice_number).strip()
        rows = self.orders.get(invoice, [])
        if not rows:
            return {"found": False, "message": "No order was found for that invoice number."}
        known_customers = {row["customer_id"] for row in rows if row["customer_id"]}
        if customer_id and known_customers and str(customer_id).strip() not in known_customers:
            return {"found": False, "message": "The invoice and customer ID did not match."}
        cancelled = all(row["is_cancelled"] for row in rows)
        order_date = rows[0]["invoice_date"]
        total = sum(row["quantity"] * row["price"] for row in rows)
        items = [
            {
                "stock_code": row["stock_code"], "description": row["description"],
                "quantity": row["quantity"], "unit_price": row["price"],
            }
            for row in rows[:20]
        ]
        return {
            "found": True,
            "invoice": invoice,
            "status": "cancelled/returned" if cancelled else "recorded",
            "invoice_date": order_date,
            "country": rows[0]["country"],
            "historical_order_value": round(total, 2),
            "items": items,
            "important_note": (
                "Online Retail II is historical transaction data. It does not contain "
                "live carrier tracking or delivery status."
            ),
        }

    def inventory_lookup(self, stock_code=None, description_query=None):
        if stock_code:
            code = str(stock_code).strip()
            if code not in self.descriptions:
                return {"found": False, "message": "No inventory item matched that stock code."}
            return {
                "found": True, "stock_code": code,
                "description": self.descriptions[code],
                "estimated_net_quantity": self.stock[code],
                "important_note": (
                    "This quantity is derived from historical transactions and is not "
                    "a live warehouse available-to-promise value."
                ),
            }
        query = str(description_query or "").strip().lower()
        if not query:
            return {"found": False, "message": "Provide a stock code or product description."}
        terms = set(re.findall(r"[a-z0-9]+", query))
        matches = []
        for code, description in self.descriptions.items():
            haystack = set(re.findall(r"[a-z0-9]+", description.lower()))
            score = len(terms & haystack)
            if score:
                matches.append({
                    "stock_code": code, "description": description,
                    "estimated_net_quantity": self.stock[code], "match_score": score,
                })
        matches.sort(key=lambda item: (item["match_score"], item["estimated_net_quantity"]), reverse=True)
        return {
            "found": bool(matches),
            "matches": matches[:5],
            "message": "No product description matched." if not matches else None,
            "important_note": (
                "Quantities are historical net transaction quantities, not live stock."
            ),
        }


def create_tools(operations):
    @tool
    def check_order_status(invoice_number: str, customer_id: Optional[str] = None) -> str:
        """Look up one historical order by invoice number. Use when the user asks about an order, invoice, cancellation, items, or recorded order value. Optionally verify customer_id. This does not provide live delivery tracking."""
        return json.dumps(operations.order_status(invoice_number, customer_id))

    @tool
    def check_inventory(stock_code: Optional[str] = None,
                        description_query: Optional[str] = None) -> str:
        """Look up an item using an exact stock_code or a product description. Returns estimated net quantity derived from the historical Online Retail II transactions. Use for inventory/product availability questions, but clearly state that this is not live warehouse stock."""
        return json.dumps(operations.inventory_lookup(stock_code, description_query))

    return [check_order_status, check_inventory]


def load_llm(provider=None):
    provider = (provider or os.getenv("LLM_PROVIDER", "openai")).lower()
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set")
        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
        )
    if provider == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        return ChatAnthropic(
            model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
            temperature=0,
        )
    raise ValueError("LLM_PROVIDER must be openai or anthropic")


AGENT_SYSTEM = """You are RetailMind's read-only retail operations agent.
Use tools whenever the user asks for an order or inventory fact. Never invent tool
results. If a tool returns found=false, say the lookup returned no matching record
and ask only for the missing identifier that could help. Do not claim live shipment
tracking or live stock because Online Retail II is historical data. For multi-part
questions, call every necessary tool before composing one concise answer. Never
change orders, issue refunds, reserve items, or perform purchases."""


def append_audit(record, path=AUDIT_PATH):
    Path(path).parent.mkdir(exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def run_agent(question, llm, tools):
    tool_map = {tool_item.name: tool_item for tool_item in tools}
    model = llm.bind_tools(tools)
    messages = [SystemMessage(content=AGENT_SYSTEM), HumanMessage(content=question)]
    tool_events = []
    for _ in range(MAX_TOOL_ROUNDS):
        response = model.invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            result = {
                "question": question, "answer": response.content,
                "tool_events": tool_events,
            }
            append_audit(result)
            return result
        for call in response.tool_calls:
            name = call["name"]
            args = call.get("args", {})
            if name not in tool_map:
                output = json.dumps({"found": False, "message": f"Unknown tool: {name}"})
            else:
                try:
                    output = tool_map[name].invoke(args)
                except Exception as error:
                    output = json.dumps({"found": False, "message": f"Tool error: {error}"})
            tool_events.append({"tool": name, "arguments": args, "output": output})
            messages.append(ToolMessage(content=output, tool_call_id=call["id"]))
    raise RuntimeError("Agent exceeded the maximum number of tool rounds.")


def rag_then_act(question, rag_chain, agent_llm, tools):
    """Connect Day-19 RAG information answers with Day-21 operational tools.

    The caller passes the trusted Day-19 chain. Operational lookups are handled by
    this agent. The response exposes both outputs rather than hiding provenance.
    """
    rag_result = rag_chain.invoke(question) if rag_chain is not None else None
    action_result = run_agent(question, agent_llm, tools)
    return {"rag": rag_result, "operations": action_result}


def main():
    records = load_transactions()
    operations = RetailOperations(records)
    tools = create_tools(operations)
    llm = load_llm()
    tests = [
        "Check invoice 536365 and tell me what items were recorded.",
        "Do you have stock code 85123A?",
        "Check invoice 536365 and also find inventory matching white hanging heart.",
        "Check order 000000 that does not exist.",
    ]
    for question in tests:
        result = run_agent(question, llm, tools)
        print("\nQUESTION:", question)
        print("ANSWER:", result["answer"])
        print("TOOLS:", [event["tool"] for event in result["tool_events"]])


if __name__ == "__main__":
    main()
