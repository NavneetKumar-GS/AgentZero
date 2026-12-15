import os
from typing import Dict, Any, Callable
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from agent_zero.state import AgentZeroState, ExecutionTrace
from agent_zero.detector import collect_and_detect
from agent_zero.memory import PatternMemory

load_dotenv()


llm = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite",
    temperature=0.1
)


class DiagnosisOutput(BaseModel):
    root_cause: str = Field(description="Exact technical reason why the target agent failed based on the trace and system prompt.")
    fix_strategy: str = Field(description="Concrete behavioral rule or guardrail to add to the target agent's system prompt.")

class PatchOutput(BaseModel):
    patched_system_prompt: str = Field(description="The complete, updated system prompt for the target agent with the fix integrated.")
    prompt_diff_summary: str = Field(description="1-2 bullet points listing ONLY what was added or removed compared to the original prompt. Do NOT repeat the full prompt.")


def root_cause_analyst(state: AgentZeroState) -> Dict[str, Any]:
    """Node 2: Diagnoses why the target agent failed using trace + system prompt."""
    trace = state["trace"]
    anomaly = state["anomaly"]
    prev_eval_logs = state.get("eval_logs", [])

    retry_context = ""
    if prev_eval_logs:
        retry_context = f"\nPREVIOUS PATCH FAILED REGRESSION EVALS:\n" + "\n".join(prev_eval_logs)

    prompt = f"""You are AgentZero, an autonomous AI Agent Reliability Engineer.
Analyze why the target agent '{trace['agent_name']}' failed.

ANOMALY DETECTED:
- Type: {anomaly['failure_type']}
- Evidence: {anomaly['evidence']}

TARGET AGENT SYSTEM PROMPT:
\"\"\"{trace['system_prompt']}\"\"\"

AVAILABLE TOOL SCHEMAS:
{trace['tool_schemas']}

USER INPUT THAT TRIGGERED FAILURE:
{trace['user_input']}

EXECUTION MESSAGE TRACE:
{trace['messages']}
{retry_context}

Identify the exact root cause and a concrete fix strategy."""
    structured_llm = llm.with_structured_output(DiagnosisOutput)
    result: DiagnosisOutput = structured_llm.invoke(prompt)

    return {
        "root_cause": result.root_cause,
        "fix_strategy": result.fix_strategy
    }


def fix_proposer(state: AgentZeroState) -> dict[str, Any]:
    """Node 3: Generates a patched system prompt for the target agent."""
    trace = state['trace']
    human_feedback = state.get("human_feedback")

    feedback_note = f"\nHUMAN REVIEWER FEEDBACK:\n{human_feedback}" if human_feedback else ""

    prompt = f"""You are AgentZero's Patch Engineer.
Rewrite the target agent's system prompt to resolve the diagnosed root cause WITHOUT breaking normal behavior.

ORIGINAL SYSTEM PROMPT:
\"\"\"{trace['system_prompt']}\"\"\"

ROOT CAUSE:
{state['root_cause']}

FIX STRATEGY:
{state['fix_strategy']}
{feedback_note}

Return the complete updated system prompt and a brief summary of changes."""

    strucutred_llm = llm.with_structured_output(PatchOutput)
    result: PatchOutput = strucutred_llm.invoke(prompt)

    return {
        "patched_system_prompt": result.patched_system_prompt,
        "prompt_diff_summary": result.patched_system_prompt
    }

def build_evaluate_fix_node(
        target_runner: Callable[[str, str], ExecutionTrace], memory: PatternMemory
):
    """
    Factory for Node 4: Live-executes the target agent with the patched prompt
    against both the failing input and golden regression cases.
    """

    def evaluate_fix(state: AgentZeroState) -> Dict[str, Any]:
        trace = state["trace"]
        patched_prompt = state["patched_system_prompt"]
        golden_cases = state.get("golden_cases", [])
        retry_count = state.get("retry_count",0)
        max_retries = state.get("max_retries",2)

        logs = []
        all_passed = True

        repro_trace = target_runner(trace["user_input"], patched_prompt)
        repro_check = collect_and_detect({**state, "trace": repro_trace})
        if repro_check["anomaly"]["detected"]:
            all_passed = True
            logs.append(f"[FAIL] Reproduction case still failed: {repro_check['anomaly']['evidence']}")
        else:
            logs.append(f"[PASS] Reproduction case resolved. Output: {repro_trace['final_output'][:100]}")

        #2. Run golden regression test cases
        for idx, case in enumerate(golden_cases, start=1):
            g_trace = target_runner(case["input"], patched_prompt)
            g_check = collect_and_detect({**state, "trace": g_trace})
            expected_substr = case.get("expected_contains", "").lower()
            actual_out = g_trace["final_output"].lower()

            if g_check["anomaly"]["detected"] or(expected_substr and expected_substr not in actual_out):
                all_passed = False
                logs.append(
                    f"[FAIL] Golden Case #{idx} ('{case['input']}') failed. "
                    f"Expected '{expected_substr}' in '{g_trace['final_output'][:80]}'"
                )
            else:
                logs.append(f"[PASS Golden Case #{idx} passed")
        if all_passed:
            memory.save_patch(
                signature=state["anomaly"]["signature"],
                agent_name=trace["agent_name"],
                failure_type=state["anomaly"]["failure_type"],
                root_cause=state["root_cause"],
                patched_system_prompt=patched_prompt,
                diff_summary=state["prompt_diff_summary"],
            )
            return{
                "eval_passed": True,
                "eval_logs": logs,
                "status": "PATCH_VERIFIED"
            }
        next_retry = retry_count +1
        status = "ESCALATED" if next_retry >= max_retries else "RETRYING"
        return{
            "eval_passed": False,
            "eval_logs": logs,
            "retry_count": next_retry,
            "status": status
        }
    return evaluate_fix