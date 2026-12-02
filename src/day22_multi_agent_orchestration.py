"""RetailMind AI - Day 22: LangGraph multi-agent orchestration.

Orchestrates three specialist capabilities:
- support agent: Day-19 grounded RAG over policies/catalog knowledge
- order agent: Day-21 read-only order lookup
- inventory agent: Day-21 read-only inventory lookup

The supervisor routes a request, specialists update shared state, and a finalizer
produces one answer with provenance. No write/action mutations are allowed.
"""

from pathlib import Path
import json
import os
import re
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from day19_grounded_rag_assistant import load_day18_store, build_rag_chain
from day21_tool_using_agent import load_transactions, RetailOperations

AUDIT_PATH = "models/day22_orchestration_audit.jsonl"
MAX_STEPS = 8


class RetailMindState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    user_request: str
    route_plan: list[str]
    completed_agents: list[str]
    current_agent: str
    support_result: dict
    order_result: dict
    inventory_result: dict
    final_answer: str
    errors: list[str]
    step_count: int


def append_audit(record, path=AUDIT_PATH):
    Path(path).parent.mkdir(exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, default=str) + "\n")


def heuristic_plan(request):
    """Deterministic fallback/router for the learning workflow."""
    text = request.lower()
    plan = []
    policy_terms = ["policy", "return", "refund", "warranty", "shipping rule", "faq", "damaged"]
    order_terms = ["order", "invoice", "purchase", "cancelled", "items on"]
    inventory_terms = ["inventory", "stock", "available", "availability", "stock code", "product matching"]
    if any(term in text for term in policy_terms):
        plan.append("support")
    if any(term in text for term in order_terms):
        plan.append("order")
    if any(term in text for term in inventory_terms):
        plan.append("inventory")
    return plan or ["support"]


def parse_json_object(text):
    match = re.search(r"\{.*\}", str(text), re.DOTALL)
    if not match:
        raise ValueError("No JSON object found")
    return json.loads(match.group(0))


def create_router(llm=None):
    def router(state):
        request = state["user_request"]
        plan = heuristic_plan(request)
        if llm is not None:
            prompt = f"""Route this retail request to one or more agents.
Allowed agents: support, order, inventory.
- support: policies, FAQs, catalog knowledge via grounded RAG
- order: invoice/order historical record lookup
- inventory: stock code or product-description inventory lookup
Return JSON only: {{"route_plan": ["support", "order"]}}
Request: {request}"""
            try:
                response = llm.invoke(prompt)
                candidate = parse_json_object(response.content).get("route_plan", [])
                candidate = [item for item in candidate if item in {"support", "order", "inventory"}]
                if candidate:
                    plan = list(dict.fromkeys(candidate))
            except Exception:
                pass
        return {
            "route_plan": plan,
            "completed_agents": [],
            "errors": [],
            "step_count": 0,
            "current_agent": plan[0],
        }
    return router


def supervisor(state):
    completed = set(state.get("completed_agents", []))
    plan = state.get("route_plan", [])
    step_count = state.get("step_count", 0) + 1
    if step_count > MAX_STEPS:
        return {"current_agent": "finalize", "step_count": step_count,
                "errors": state.get("errors", []) + ["Maximum orchestration steps exceeded."]}
    for agent in plan:
        if agent not in completed:
            return {"current_agent": agent, "step_count": step_count}
    return {"current_agent": "finalize", "step_count": step_count}


def supervisor_route(state) -> Literal["support", "order", "inventory", "finalize"]:
    return state.get("current_agent", "finalize")


def mark_complete(state, agent_name):
    return list(dict.fromkeys(state.get("completed_agents", []) + [agent_name]))


def create_support_agent(rag_chain):
    def support_agent(state):
        try:
            result = rag_chain.invoke(state["user_request"])
            return {"support_result": result, "completed_agents": mark_complete(state, "support")}
        except Exception as error:
            return {
                "support_result": {"answer": "Support knowledge lookup failed.", "passages": []},
                "completed_agents": mark_complete(state, "support"),
                "errors": state.get("errors", []) + [f"support: {error}"],
            }
    return support_agent


def extract_invoice(request):
    patterns = [r"invoice\s*#?\s*([A-Za-z0-9-]+)", r"order\s*#?\s*([A-Za-z0-9-]+)"]
    for pattern in patterns:
        match = re.search(pattern, request, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def create_order_agent(operations):
    def order_agent(state):
        invoice = extract_invoice(state["user_request"])
        result = (
            operations.order_status(invoice)
            if invoice else
            {"found": False, "message": "An invoice/order number is required."}
        )
        return {"order_result": result, "completed_agents": mark_complete(state, "order")}
    return order_agent


def extract_stock_code(request):
    match = re.search(r"stock\s*code\s*([A-Za-z0-9-]+)", request, re.IGNORECASE)
    return match.group(1) if match else None


def create_inventory_agent(operations):
    def inventory_agent(state):
        code = extract_stock_code(state["user_request"])
        description = None if code else state["user_request"]
        result = operations.inventory_lookup(stock_code=code, description_query=description)
        return {"inventory_result": result, "completed_agents": mark_complete(state, "inventory")}
    return inventory_agent


def create_finalizer(llm=None):
    def finalizer(state):
        evidence = {
            "support": state.get("support_result"),
            "order": state.get("order_result"),
            "inventory": state.get("inventory_result"),
            "errors": state.get("errors", []),
        }
        if llm is None:
            parts = []
            if evidence["support"]:
                parts.append("Support: " + evidence["support"].get("answer", "No support answer."))
            if evidence["order"]:
                parts.append("Order: " + json.dumps(evidence["order"]))
            if evidence["inventory"]:
                parts.append("Inventory: " + json.dumps(evidence["inventory"]))
            if evidence["errors"]:
                parts.append("Errors: " + "; ".join(evidence["errors"]))
            answer = "\n".join(parts) or "No specialist result was produced."
        else:
            prompt = f"""You are the RetailMind supervisor. Compose one concise final answer
from ONLY the specialist outputs below. Preserve support citations such as [S1].
State clearly that Online Retail II order/inventory values are historical, not live.
Do not invent missing information or claim any action was performed.
User request: {state['user_request']}
Specialist outputs: {json.dumps(evidence, default=str)}"""
            answer = llm.invoke(prompt).content
        record = {
            "request": state["user_request"],
            "route_plan": state.get("route_plan", []),
            "completed_agents": state.get("completed_agents", []),
            "evidence": evidence,
            "final_answer": answer,
        }
        append_audit(record)
        return {"final_answer": answer, "messages": [SystemMessage(content=answer)]}
    return finalizer


def build_workflow(rag_chain, operations, llm=None):
    builder = StateGraph(RetailMindState)
    builder.add_node("router", create_router(llm))
    builder.add_node("supervisor", supervisor)
    builder.add_node("support", create_support_agent(rag_chain))
    builder.add_node("order", create_order_agent(operations))
    builder.add_node("inventory", create_inventory_agent(operations))
    builder.add_node("finalize", create_finalizer(llm))

    builder.add_edge(START, "router")
    builder.add_edge("router", "supervisor")
    builder.add_conditional_edges("supervisor", supervisor_route, {
        "support": "support", "order": "order",
        "inventory": "inventory", "finalize": "finalize",
    })
    builder.add_edge("support", "supervisor")
    builder.add_edge("order", "supervisor")
    builder.add_edge("inventory", "supervisor")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=MemorySaver())


def run_workflow(graph, request, thread_id="retailmind-demo"):
    initial = {
        "messages": [HumanMessage(content=request)],
        "user_request": request,
        "completed_agents": [], "errors": [], "step_count": 0,
    }
    return graph.invoke(initial, config={"configurable": {"thread_id": thread_id}})


def main():
    # Uses Day-19 RAG and Day-21 deterministic operations.
    rag_store = load_day18_store()
    rag_chain = build_rag_chain(rag_store)
    operations = RetailOperations(load_transactions())
    graph = build_workflow(rag_chain, operations, llm=None)
    request = (
        "What is the damaged-item return policy, what items are on invoice 536365, "
        "and is stock code 85123A available?"
    )
    result = run_workflow(graph, request)
    print("ROUTE:", result.get("route_plan"))
    print("COMPLETED:", result.get("completed_agents"))
    print("FINAL ANSWER:\n", result.get("final_answer"))


if __name__ == "__main__":
    main()
