"""
Скрипт демонструє роботу всіх обов'язкових компонентів практичного завдання:
1. ReAct-агент із траєкторією у trajectory.json.
2. Plan-and-Execute агент.
3. Checkpointer (SqliteSaver): переривання, get_state() та відновлення.
4. Agentic RAG (ChromaDB): самостійний вибір бази знань.
5. Human-in-the-Loop (interrupt_before): approve та reject.
"""

import time
from pathlib import Path

from langchain_core.messages import HumanMessage

from hitl import approve_operation, build_hitl_graph, reject_operation
from knowledge import search_travel_policies
from plan_execute import build_plan_execute_graph
from react_agent import extract_text, run_react_agent
from tools import SAFE_TOOLS

BASE_DIR = Path(__file__).resolve().parent


def _run_with_retry(func):
    """Функція повторює запит при тимчасовому обмеженні частоти Gemini API."""
    for attempt in range(3):
        try:
            return func()
        except Exception as exc:
            if ("429" in str(exc) or "503" in str(exc)) and attempt < 2:
                print("Очікування 25 с через ліміт запитів API...")
                time.sleep(25)
                continue
            raise


def main() -> None:
    db_path = BASE_DIR / "agent_state.db"
    if db_path.exists():
        db_path.unlink()

    # 1. ReAct-агент + JSON-лог траєкторії
    print("\n--- 1. ReAct-агент ---")
    react_res = _run_with_retry(
        lambda: run_react_agent(
            query="Підбери рейс Варшава -> Берлін на 2026-12-22, готель у Берліні на 3 ночі та порахуй бюджет.",
            tools=[*SAFE_TOOLS, search_travel_policies],
            trajectory_path=BASE_DIR / "trajectory.json",
        )
    )
    print(f"Кроків: {react_res['steps']}, статус: {react_res['status']}")
    print(react_res["answer"][:300])

    # 2. Plan-and-Execute агент
    print("\n--- 2. Plan-and-Execute ---")
    time.sleep(20)
    app_pe, conn_pe = build_plan_execute_graph(db_path=db_path)
    pe_state = _run_with_retry(
        lambda: app_pe.invoke(
            {"input": "Сплануй поїздку до Берліна з Варшави на 2026-12-22 на 2 ночі та порахуй бюджет.", "past_steps": []},
            config={"configurable": {"thread_id": "pe-demo-01"}},
        )
    )
    conn_pe.close()
    print(f"План ({len(pe_state['plan'])} кроків): {pe_state['plan']}")
    print(pe_state["response"][:300])

    # 3. Checkpointer (SqliteSaver): збереження, get_state() та відновлення
    print("\n--- 3. Checkpointer (SqliteSaver) ---")
    time.sleep(20)
    app_pause, conn_pause = build_plan_execute_graph(db_path=db_path, interrupt_before=["executor"])
    cfg = {"configurable": {"thread_id": "persist-demo-01"}}
    _run_with_retry(
        lambda: app_pause.invoke({"input": "Знайди готель у Відні на 2 ночі.", "past_steps": []}, config=cfg)
    )
    snap = app_pause.get_state(cfg)
    print(f"Стан після зупинки: next={snap.next}, goal={snap.values.get('goal')}")
    conn_pause.close()

    app_resume, conn_resume = build_plan_execute_graph(db_path=db_path)
    resumed = _run_with_retry(lambda: app_resume.invoke(None, config=cfg))
    conn_resume.close()
    print(f"Стан після відновлення: completed={resumed['completed']}, кроків={len(resumed['past_steps'])}")

    # 4. Agentic RAG (ChromaDB)
    print("\n--- 4. Agentic RAG ---")
    time.sleep(20)
    rag_res = _run_with_retry(
        lambda: run_react_agent(
            query="Яка ставка добових у Німеччині та скільки днів дається на авансовий звіт?",
            tools=[*SAFE_TOOLS, search_travel_policies],
        )
    )
    rag_tools = [e["payload"]["tool"] for e in rag_res["trajectory"]["events"] if e["event_type"] == "tool_call"]
    calc_res = _run_with_retry(
        lambda: run_react_agent(
            query="Порахуй бюджет: переліт 140 EUR, готель 115 EUR на 3 ночі, добові 75 EUR.",
            tools=[*SAFE_TOOLS, search_travel_policies],
        )
    )
    calc_tools = [e["payload"]["tool"] for e in calc_res["trajectory"]["events"] if e["event_type"] == "tool_call"]
    print(f"Запит про політику -> інструменти: {rag_tools}")
    print(f"Запит на розрахунок -> інструменти: {calc_tools}")

    # 5. Human-in-the-Loop (interrupt_before)
    print("\n--- 5. Human-in-the-Loop ---")
    time.sleep(20)
    hitl_app, hitl_conn = build_hitl_graph(db_path=db_path)
    book_msg = "Забронюй та оплати відрядження для Олександр Бичков: рейс LH-1491, готель HTL-BER-01, сума 485 EUR, картка 4821."

    _run_with_retry(lambda: hitl_app.invoke({"messages": [HumanMessage(content=book_msg)]}, config={"configurable": {"thread_id": "hitl-approve"}}))
    snap_app = hitl_app.get_state({"configurable": {"thread_id": "hitl-approve"}})
    res_app = _run_with_retry(lambda: approve_operation(hitl_app, "hitl-approve"))
    print(f"Approve (зупинка перед {snap_app.next}): {extract_text(res_app['messages'][-1].content)[:200]}")

    _run_with_retry(lambda: hitl_app.invoke({"messages": [HumanMessage(content=book_msg)]}, config={"configurable": {"thread_id": "hitl-reject"}}))
    snap_rej = hitl_app.get_state({"configurable": {"thread_id": "hitl-reject"}})
    res_rej = _run_with_retry(lambda: reject_operation(hitl_app, "hitl-reject", "Перевищено бюджет відділу"))
    print(f"Reject (зупинка перед {snap_rej.next}): {extract_text(res_rej['messages'][-1].content)[:200]}")
    hitl_conn.close()


if __name__ == "__main__":
    main()
