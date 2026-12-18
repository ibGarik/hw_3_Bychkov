"""
Модуль реалізує Plan-and-Execute агента у LangGraph із трьома вузлами
(planner, executor, replanner) та збереженням стану через SqliteSaver.
"""

import operator
import sqlite3
import time
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from knowledge import search_travel_policies
from react_agent import DEFAULT_MODEL, build_react_graph, extract_text
from tools import SAFE_TOOLS

load_dotenv(Path(__file__).resolve().parent / ".env")


class Plan(BaseModel):
    """Модель описує структурований план виконання задачі."""

    goal: str = Field(description="Головна мета задачі користувача")
    steps: list[str] = Field(description="Список із 2–4 послідовних кроків")


class ReplanDecision(BaseModel):
    """Модель описує рішення вузла replanner щодо подальшого виконання плану."""

    action: Literal["continue", "replan", "finish"] = Field(
        description="continue — наступний крок, replan — змінити кроки, finish — завершити"
    )
    updated_steps: Optional[list[str]] = Field(
        default=None,
        description="Оновлений список залишкових кроків (якщо action='replan')",
    )
    reasoning: str = Field(description="Коротке обґрунтування рішення")
    final_response: Optional[str] = Field(
        default=None,
        description="Фінальна відповідь користувачу (якщо action='finish')",
    )


class PlanExecuteState(TypedDict):
    """Стан зберігає вхідний запит, план, поточний крок та історію виконання."""

    input: str
    goal: str
    plan: list[str]
    current_step: int
    past_steps: Annotated[list[tuple[str, str]], operator.add]
    response: str
    completed: bool


def build_plan_execute_graph(
    db_path: str | Path,
    model_name: str = DEFAULT_MODEL,
    interrupt_before: Optional[list[str]] = None,
):
    """Функція створює граф Plan-and-Execute із checkpointer SqliteSaver."""
    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)
    planner_llm = llm.with_structured_output(Plan)
    replanner_llm = llm.with_structured_output(ReplanDecision)
    react_app = build_react_graph(llm=llm, tools=[*SAFE_TOOLS, search_travel_policies], max_steps=6)

    def planner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Вузол формує початковий план задачі через structured output."""
        prompt = (
            "Склади короткий план із 2–3 кроків для виконання запиту користувача "
            "за допомогою інструментів пошуку рейсів, готелів, бюджету та бази знань.\n"
            f"Запит: {state['input']}"
        )
        plan: Plan = planner_llm.invoke([HumanMessage(content=prompt)])
        return {"goal": plan.goal, "plan": plan.steps, "current_step": 0, "completed": False}

    def executor_node(state: PlanExecuteState) -> dict[str, Any]:
        """Вузол виконує один поточний крок плану за допомогою ReAct-агента."""
        idx = state["current_step"]
        plan = state["plan"]
        if idx >= len(plan):
            return {"completed": True}

        step_task = plan[idx]
        history = "\n".join(f"- {s}: {r}" for s, r in state.get("past_steps", []))
        prompt = (
            f"Мета: {state['goal']}\n"
            f"Поточний крок: {step_task}\n"
            f"Попередні результати:\n{history or 'Немає'}\n"
            "Виконай цей крок і дай стислу відповідь."
        )
        res = react_app.invoke(
            {
                "messages": [HumanMessage(content=prompt)],
                "step_count": 0,
                "start_time": time.monotonic(),
                "stopped_reason": None,
            }
        )
        step_result = extract_text(res["messages"][-1].content)
        return {"past_steps": [(step_task, step_result)], "current_step": idx + 1}

    def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Вузол оцінює прогрес і вирішує, чи потрібно продовжувати або переплановувати."""
        idx = state["current_step"]
        remaining = state["plan"][idx:]
        history = "\n".join(f"- {s}: {r}" for s, r in state.get("past_steps", []))

        prompt = (
            f"Мета: {state['goal']}\n"
            f"Виконані кроки:\n{history}\n"
            f"Залишкові кроки: {remaining}\n"
            "Якщо залишкових кроків немає або мета досягнута — обери 'finish'. "
            "Якщо потрібна зміна стратегії — обери 'replan'. Інакше обери 'continue'."
        )
        decision: ReplanDecision = replanner_llm.invoke([HumanMessage(content=prompt)])

        if decision.action == "finish" or (decision.action == "continue" and not remaining):
            return {
                "response": decision.final_response or history,
                "completed": True,
            }
        if decision.action == "replan" and decision.updated_steps:
            return {"plan": state["plan"][:idx] + decision.updated_steps, "completed": False}
        return {"completed": False}

    def route_replanner(state: PlanExecuteState) -> str:
        """Функція визначає наступний перехід після вузла replanner."""
        return END if state.get("completed") else "executor"

    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges("replanner", route_replanner, {"executor": "executor", END: END})

    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    app = graph.compile(checkpointer=SqliteSaver(conn), interrupt_before=interrupt_before or [])
    return app, conn
