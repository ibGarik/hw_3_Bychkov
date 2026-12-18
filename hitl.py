"""
Модуль реалізує Human-in-the-Loop (HITL) із використанням interrupt_before
перед виконанням ризикового інструмента `book_trip_and_pay`.
"""

import json
import operator
import sqlite3
from pathlib import Path
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from knowledge import search_travel_policies
from react_agent import DEFAULT_MODEL
from tools import RISKY_TOOL_NAMES, RISKY_TOOLS, SAFE_TOOLS

load_dotenv(Path(__file__).resolve().parent / ".env")

HITL_PROMPT = """Ти — Travel-асистент із правом бронювання поїздок.
Для бронювання та оплати агент викликає `book_trip_and_pay`.
Якщо оператор відхилив операцію, агент ввічливо повідомляє про скасування українською мовою."""


class HITLState(TypedDict):
    """Стан зберігає історію повідомлень графа HITL."""

    messages: Annotated[list, operator.add]


def build_hitl_graph(db_path: str | Path, model_name: str = DEFAULT_MODEL):
    """Функція створює граф із перериванням interrupt_before перед вузлом risky_tools."""
    tools = [*SAFE_TOOLS, search_travel_policies, *RISKY_TOOLS]
    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0).bind_tools(tools)

    def agent_node(state: HITLState) -> dict[str, Any]:
        """Вузол викликає LLM для вибору наступної дії або формування відповіді."""
        response: AIMessage = llm.invoke([SystemMessage(content=HITL_PROMPT), *state["messages"]])
        return {"messages": [response]}

    def route_tools(state: HITLState) -> str:
        """Функція направляє виклик у safe_tools, risky_tools або завершує граф."""
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        if not tool_calls:
            return END
        if any(tc["name"] in RISKY_TOOL_NAMES for tc in tool_calls):
            return "risky_tools"
        return "safe_tools"

    graph = StateGraph(HITLState)
    graph.add_node("agent", agent_node)
    graph.add_node("safe_tools", ToolNode([*SAFE_TOOLS, search_travel_policies]))
    graph.add_node("risky_tools", ToolNode(RISKY_TOOLS))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_tools,
        {"safe_tools": "safe_tools", "risky_tools": "risky_tools", END: END},
    )
    graph.add_edge("safe_tools", "agent")
    graph.add_edge("risky_tools", "agent")

    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    app = graph.compile(checkpointer=SqliteSaver(conn), interrupt_before=["risky_tools"])
    return app, conn


def approve_operation(app, thread_id: str) -> dict[str, Any]:
    """Функція підтверджує виконання ризикового вузла та продовжує граф."""
    return app.invoke(None, config={"configurable": {"thread_id": thread_id}})


def reject_operation(app, thread_id: str, reason: str) -> dict[str, Any]:
    """Функція відхиляє ризикову операцію без її виконання та повертає керування агенту."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = app.get_state(config)
    last_msg = snapshot.values["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", []) or []

    reject_msgs = [
        ToolMessage(
            content=json.dumps({"status": "rejected", "error": reason}, ensure_ascii=False),
            tool_call_id=tc["id"],
        )
        for tc in tool_calls
    ]
    app.update_state(config, {"messages": reject_msgs}, as_node="risky_tools")
    return app.invoke(None, config=config)
