from typing import Callable
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from agent_zero.state import AgentZeroState, ExecutionTrace
from agent_zero.detector import collect_and_detect
from .memory import PatternMemory
from agent_zero.nodes import root_cause_analyst, fix_proposer, build_evaluate_fix_node


def route_after_detection(state:AgentZeroState) -> str:
    if state["anomaly"]["detected"]:
        return "root_cause_analyst"
    return END

def route_after_eval(state: AgentZeroState) -> str:
    if state.get("eval_passed"):
        return END
    if state.get("retry_count",0) >= state.get("max_retries",2):
        return END
    return "root_cause_analyst"

def build_agent_zero_graph(target_runner: Callable[[str,str],ExecutionTrace],memory:PatternMemory | None = None,):
    store = memory or PatternMemory()
    evaluate_fix_node = build_evaluate_fix_node(target_runner, store)

    workflow = StateGraph(AgentZeroState)

    workflow.add_node("collect_and_detect", collect_and_detect)
    workflow.add_node("root_cause_analyst", root_cause_analyst)
    workflow.add_node("fix_proposer", fix_proposer)
    workflow.add_node("evaluate_fix", evaluate_fix_node)

    workflow.set_entry_point("collect_and_detect")

    workflow.add_conditional_edges(
        "collect_and_detect",
        route_after_detection,
        {
            "root_cause_analyst": "root_cause_analyst",
            END: END
        },
    )

    workflow.add_edge("root_cause_analyst", "fix_proposer")
    workflow.add_edge("fix_proposer", "evaluate_fix")

    workflow.add_conditional_edges(
        "evaluate_fix",
        route_after_eval,
        {
            "root_cause_analyst": "root_cause_analyst",
            END: END
        },
    )
    checkpointer = MemorySaver()
    return workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["evaluate_fix"],# HITL Gate before running patched agent
    )