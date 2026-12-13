import hashlib
from collections import Counter
from typing import Dict, Any
from .state import AgentZeroState, AnomalyReport


TOKEN_SPIKE_THRESHOLD = 4000
MAX_IDENTICAL_TOOL_CALLS = 3

def collect_and_detect(state: AgentZeroState) -> Dict[str, Any]:
    """
    Deterministic Failure Detector (0 LLM calls).
    Inspects execution trace for loops, tool errors, token spikes, or empty outputs.
    """
    trace = state["trace"]
    messages = trace.get("message", [])

    tool_invocation = []
    tool_errors = []

    for msg in messages:
        for tc in msg.get("tool_calls", []):
            key = f"{tc.get('name')}:{str(tc.get('args',{}))}"
            tool_invocation.append(key)
        if msg.get("role") == "tool" and (
            "error" in str(msg.get("content", "")).lower()
            or "exception" in str(msg.get("content", "")).lower()
        ):
            tool_errors.append(str(msg.get("content", "")))

    #Check A:Infinte/Repeated tool loop
    counts = Counter(tool_invocation)
    for call_sig, freq in counts.items():
        if freq >= MAX_IDENTICAL_TOOL_CALLS:
            raw_sig = f"{trace['agent_name']}:INFINITE_TOOL_LOOP:{call_sig.split(':')[0]}"
            return{
                "anomaly": AnomalyReport(
                    detected=True,
                    failure_type="INFINITE_TOOL_LOOP",
                    severity="HIGH",
                    evidence=f"Tool invocation '{call_sig}' repeated {freq} times in a single run.",
                    signature=hashlib.sha256(raw_sig.encode()).hexdigest()[:16]
                )
            }

    #Check B: Unhandled runitme or tool execution error
    if trace.get("error") or tool_errors:
        err_detail = trace.get("error") or tool_errors[0]
        raw_sig = f"{trace['agent_name']}:TOOL_ERROR:{err_detail[:60]}"
        return {
            "anomaly": AnomalyReport(
                detected=True,
                failure_type="TOOL_ERROR",
                severity="HIGH",
                evidence=f"Execution encountered unhandled error: {err_detail}",
                signature=hashlib.sha256(raw_sig.encode()).hexdigest()[:16],
            )
        }

    #Check C: Token spike 
    if trace.get("total_tokens",0) > TOKEN_SPIKE_THRESHOLD:
        raw_sig = f"{trace['agent_name']}:TOKEN_SPIKE"
        return{
            "anomaly": AnomalyReport(
                detected=True,
                failure_type="TOKEN_SPIKE",
                severity="MEDIUM",
                evidence=f"Token usage ({trace['total_tokens']}) exceeded threshold ({TOKEN_SPIKE_THRESHOLD}).",
                signature=hashlib.sha256(raw_sig.encode()).hexdigest()[:16],
            )
        }

    #Check D: Empty / Silent failure output
    if not str(trace.get("final_output", "")).strip():
        raw_sig = f"{trace['agent_name']}:EMPTY_OUTPUT"
        return {
            "anomaly":AnomalyReport(
                detected=True,
                failure_type="POLICY_OR_EMPTY",
                severity="HIGH",
                evidence="Agent terminated with an empty final_output.",
                signature=hashlib.sha256(raw_sig.encode()).hexdigest()[:16],
            )
        }

    #healty Execution
    return {
        "anomaly": AnomalyReport(
            detected=False,
            failure_type="NONE",
            severity="NONE",
            evidence="All deterministic trace checks passed.",
            signature="HEALTHY",
        ),
        "status": "HEALTHY",
    }