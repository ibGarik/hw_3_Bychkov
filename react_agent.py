"""
Модуль реалізує ReAct-агента у LangGraph із циклом LLM -> tools -> LLM,
захисними механізмами та JSON-логуванням траєкторії.
"""

import json
import operator
import time
from pathlib import Path
from typing import Annotated, Any, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph

from logger import TrajectoryLogger
from safety import (
    MAX_STEPS,
    TIMEOUT_SECONDS,
    LoopDetector,
    is_max_steps_reached,
    is_timeout_reached,
)
from tools import SAFE_TOOLS

load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """Ти — корпоративний Travel-асистент.
Асистент допомагає співробітникам планувати відрядження українською мовою:
- шукає авіарейси через `search_flights`;
- підбирає готелі через `search_hotels`;
- рахує бюджет поїздки через `calculate_trip_budget`;
- звертається до бази знань `search_travel_policies` лише тоді, коли запит стосується правил компанії (добові, страхування, візи, звітність).

Якщо для відповіді достатньо розрахункового інструмента, агент не викликає пошук по базі знань."""


class ReActState(TypedDict):
    """Стан описує поточні повідомлення та лічильники циклу ReAct-агента."""

    messages: Annotated[list, operator.add]
    step_count: int
    start_time: float
    stopped_reason: Optional[str]


def extract_text(content: Any) -> str:
    """Функція перетворює вміст відповіді моделі у звичайний текстовий рядок."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
        if parts:
            return "\n".join(parts)
    return str(content)


def build_react_graph(
    llm: Any = None,
    tools: Optional[list] = None,
    max_steps: int = MAX_STEPS,
    timeout_seconds: float = TIMEOUT_SECONDS,
    logger: Optional[TrajectoryLogger] = None,
):
    """Функція будує та компілює граф ReAct-агента у LangGraph."""
    active_tools = tools if tools is not None else SAFE_TOOLS
    tool_map = {t.name: t for t in active_tools}
    loop_detector = LoopDetector(max_repeats=2)

    if llm is None:
        llm = ChatGoogleGenerativeAI(model=DEFAULT_MODEL, temperature=0)
    llm_with_tools = llm.bind_tools(active_tools)

    def agent_node(state: ReActState) -> dict[str, Any]:
        """Вузол викликає LLM та перевіряє обмеження кроків і часу."""
        step = state.get("step_count", 0) + 1
        start_time = state.get("start_time", time.monotonic())

        if is_max_steps_reached(step - 1, max_steps):
            msg = f"Роботу зупинено: перевищено ліміт у {max_steps} кроків."
            if logger:
                logger.log("guardrail", step, {"reason": "max_steps"})
            return {"messages": [AIMessage(content=msg)], "step_count": step, "stopped_reason": "max_steps"}

        if is_timeout_reached(start_time, timeout_seconds):
            msg = f"Роботу зупинено: перевищено таймаут {timeout_seconds} с."
            if logger:
                logger.log("guardrail", step, {"reason": "timeout"})
            return {"messages": [AIMessage(content=msg)], "step_count": step, "stopped_reason": "timeout"}

        response: AIMessage = llm_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT), *state["messages"]])
        if logger:
            logger.log(
                "llm_response",
                step,
                {
                    "tool_calls": [tc["name"] for tc in (response.tool_calls or [])],
                    "text_preview": extract_text(response.content)[:200],
                },
            )
        return {"messages": [response], "step_count": step}

    def tools_node(state: ReActState) -> dict[str, Any]:
        """Вузол виконує викликані інструменти та блокує повторні зациклення."""
        last_msg = state["messages"][-1]
        step = state.get("step_count", 0)
        tool_messages: list[ToolMessage] = []

        for tc in getattr(last_msg, "tool_calls", []) or []:
            name = tc["name"]
            args = tc.get("args", {})
            tc_id = tc.get("id", f"call_{step}_{name}")

            if loop_detector.is_loop(name, args):
                err = json.dumps({"status": "error", "error": f"Виявлено повторний виклик {name}."}, ensure_ascii=False)
                if logger:
                    logger.log("guardrail", step, {"reason": "loop_detected", "tool": name})
                tool_messages.append(ToolMessage(content=err, tool_call_id=tc_id))
                continue

            if logger:
                logger.log("tool_call", step, {"tool": name, "args": args})

            tool_fn = tool_map.get(name)
            if tool_fn is None:
                result = json.dumps({"status": "error", "error": f"Невідомий інструмент: {name}"}, ensure_ascii=False)
            else:
                try:
                    result = str(tool_fn.invoke(args))
                except Exception as exc:
                    result = json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False)

            if logger:
                logger.log("tool_result", step, {"tool": name, "result": result[:300]})
            tool_messages.append(ToolMessage(content=result, tool_call_id=tc_id))

        return {"messages": tool_messages}

    def should_continue(state: ReActState) -> str:
        """Функція визначає, чи потрібно переходити до інструментів, чи завершувати цикл."""
        if state.get("stopped_reason"):
            return END
        last_msg = state["messages"][-1]
        if getattr(last_msg, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(ReActState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def run_react_agent(
    query: str,
    tools: Optional[list] = None,
    llm: Any = None,
    trajectory_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Функція запускає ReAct-агента та за потреби зберігає траєкторію у JSON."""
    logger = TrajectoryLogger(query=query)
    app = build_react_graph(llm=llm, tools=tools, logger=logger)

    start_time = time.monotonic()
    result_state = app.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "step_count": 0,
            "start_time": start_time,
            "stopped_reason": None,
        }
    )

    answer = extract_text(result_state["messages"][-1].content)
    status = result_state.get("stopped_reason") or "completed"
    logger.finish(final_answer=answer, status=status)

    if trajectory_path is not None:
        logger.save(trajectory_path)

    return {
        "answer": answer,
        "steps": result_state.get("step_count", 0),
        "status": status,
        "trajectory": logger.to_dict(),
    }
