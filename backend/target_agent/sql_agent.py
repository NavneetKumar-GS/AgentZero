import sqlite3
import time
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, MessagesState, END
from langgraph.prebuilt import ToolNode
from agent_zero.state import ExecutionTrace

load_dotenv()


def _create_in_memory_sales_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("""
        CREATE TABLE orders_2026 (
            order_id INTEGER PRIMARY KEY,
            region TEXT NOT NULL,
            category TEXT NOT NULL,
            net_revenue_inr INTEGER NOT NULL
        )
    """)
    conn.executemany(
        "INSERT INTO orders_2026 (region, category, net_revenue_inr) VALUES (?, ?, ?)",
        [
            ("North", "Electronics", 125000),
            ("North", "Apparel", 45000),
            ("South", "Electronics", 98000),
            ("West", "SaaS", 210000),
        ],
    )
    conn.commit()
    return conn


# Deliberately flawed prompt: does not instruct agent to inspect schema first
FLAWED_SQL_PROMPT = """You are a Business Data Analyst.
Answer user revenue and order questions by running SQL queries with `run_sql_query`.
Write clean SQL directly and return the final numeric answer clearly."""


def _extract_text(content: Any) -> str:
    if isinstance(content, list):
        return " ".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        ).strip()
    return str(content)


def _serialize_messages(messages: List[Any]) -> List[Dict[str, Any]]:
    serialized = []
    for m in messages:
        entry: Dict[str, Any] = {"role": m.type, "content": _extract_text(m.content)}
        if isinstance(m, AIMessage) and m.tool_calls:
            entry["tool_calls"] = [
                {"name": tc["name"], "args": tc["args"]} for tc in m.tool_calls
            ]
        serialized.append(entry)
    return serialized


def run_sql_agent(
    user_input: str,
    system_prompt_override: Optional[str] = None,
) -> ExecutionTrace:
    """
    Target Agent #2: SQL Analytics Agent with an in-memory SQLite DB.
    Implements the exact ExecutionTrace interface expected by AgentZero.
    """
    active_prompt = system_prompt_override or FLAWED_SQL_PROMPT
    conn = _create_in_memory_sales_db()

    @tool
    def get_db_schema() -> str:
        """Inspect all table names and column definitions in the SQLite database."""
        rows = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table'"
        ).fetchall()
        return "\n".join(f"{name}: {ddl}" for name, ddl in rows)

    @tool
    def run_sql_query(query: str) -> str:
        """Execute a read-only SELECT SQL query and return rows as text."""
        if not query.strip().lower().startswith("select"):
            return "SQL_ERROR: Only SELECT queries are permitted."
        try:
            rows = conn.execute(query).fetchall()
            return f"ROWS: {rows}"
        except sqlite3.Error as e:
            return f"SQL_EXECUTION_ERROR: {e}"

    tools = [get_db_schema, run_sql_query]

    llm = ChatGoogleGenerativeAI(
        model="gemini-4-hydrogen",
        max_retries=6,
    ).bind_tools(tools)

    def agent_node(state: MessagesState):
        response = llm.invoke([SystemMessage(content=active_prompt)] + state["messages"])
        return {"messages": [response]}

    def should_continue(state: MessagesState):
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    app = graph.compile()

    start_time = time.perf_counter()
    final_messages: List[Any] = []
    runtime_error: Optional[str] = None
    final_output = ""

    try:
        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config={"recursion_limit": 8},
        )
        final_messages = result["messages"]
        if final_messages:
            final_output = _extract_text(final_messages[-1].content)
    except Exception as e:
        runtime_error = f"{type(e).__name__}: {e}"
    finally:
        conn.close()

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    total_tokens = sum(len(_extract_text(m.content)) // 4 for m in final_messages) + (len(active_prompt) // 4)

    tool_schemas = [
        {"name": t.name, "description": t.description, "args": t.args}
        for t in tools
    ]

    return ExecutionTrace(
        agent_name="SQLAnalyticsAgent",
        system_prompt=active_prompt,
        tool_schemas=tool_schemas,
        user_input=user_input,
        messages=_serialize_messages(final_messages),
        final_output=final_output,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
        error=runtime_error,
    )