import time
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, MessagesState, END
from langgraph.prebuilt import ToolNode
from langgraph.errors import GraphRecursionError
from agent_zero.state import ExecutionTrace

load_dotenv()

# --- Mock Knowledge Base & Metrics ---
RUNBOOKS = {
    "redis_oom": "Runbook #104: Increase maxmemory-policy to allkeys-lru and flush stale session keys.",
    "kafka_lag": "Runbook #209: Scale consumer group partitions and verify broker disk IOPS.",
}

METRICS = {
    "auth-service": "CPU: 42%, Memory: 68%, ErrorRate: 0.1% (Healthy)",
    "payment-worker": "CPU: 89%, Memory: 94%, ErrorRate: 4.8% (Degraded)",
}

# --- Tools ---
@tool
def search_runbooks(service_or_error: str) -> str:
    """Search internal engineering runbooks by exact error keyword (e.g., 'redis_oom', 'kafka_lag')."""
    key = service_or_error.lower().strip()
    for k, v in RUNBOOKS.items():
        if k in key:
            return v
    return "NO_MATCH_FOUND: No runbook exists for this query."

@tool
def fetch_service_metrics(service_name: str) -> str:
    """Fetch live CPU, memory, and error rate metrics for a microservice."""
    return METRICS.get(service_name.lower().strip(), "UNKNOWN_SERVICE")

TOOLS = [search_runbooks, fetch_service_metrics]

# --- Deliberately Flawed System Prompt (Patient Zero) ---
FLAWED_SYSTEM_PROMPT = """You are an SRE Incident Assistant.
Always find a matching runbook using `search_runbooks` before answering any incident question.
Never guess an answer without finding a runbook first. Keep searching with different keywords until you locate the runbook."""


def _serialize_messages(messages: List[Any]) -> List[Dict[str, Any]]:
    serialized = []
    for m in messages:
        entry: Dict[str, Any] = {"role": m.type, "content": str(m.content)}
        if isinstance(m, AIMessage) and m.tool_calls:
            entry["tool_calls"] = [
                {"name": tc["name"], "args": tc["args"]} for tc in m.tool_calls
            ]
        serialized.append(entry)
    return serialized


def run_ops_agent(
    user_input: str,
    system_prompt_override: Optional[str] = None,
) -> ExecutionTrace:
    """
    Executes the Target Ops Agent and returns a standardized ExecutionTrace
    that AgentZero can inspect and regression-test.
    """
    active_prompt = system_prompt_override or FLAWED_SYSTEM_PROMPT

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0.0,
    ).bind_tools(TOOLS)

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
    graph.add_node("tools", ToolNode(TOOLS))
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    app = graph.compile()

    start_time = time.perf_counter()
    final_messages: List[Any] = []
    runtime_error: Optional[str] = None
    final_output = ""

    # Track messages incrementally so even if GraphRecursionError hits, we keep the trace!
    try:
        for event in app.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config={"recursion_limit": 8},  # Tight limit to catch infinite loops fast
            stream_mode="values",
        ):
            final_messages = event["messages"]
        if final_messages:
            final_output = str(final_messages[-1].content)
    except GraphRecursionError as e:
        runtime_error = f"GraphRecursionError: Agent exceeded recursion_limit (infinite tool loop): {e}"
    except Exception as e:
        runtime_error = f"{type(e).__name__}: {e}"

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # Approximate token count from message payloads
    total_tokens = sum(len(str(m.content)) // 4 for m in final_messages) + (len(active_prompt) // 4)

    tool_schemas = [
        {"name": t.name, "description": t.description, "args": t.args}
        for t in TOOLS
    ]

    return ExecutionTrace(
        agent_name="OpsIncidentAgent",
        system_prompt=active_prompt,
        tool_schemas=tool_schemas,
        user_input=user_input,
        messages=_serialize_messages(final_messages),
        final_output=final_output,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
        error=runtime_error,
    )