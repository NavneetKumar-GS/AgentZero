from typing import TypedDict, List, Dict, Any, Optional

class ExecutionTrace(TypedDict):
    agent_name:str
    system_prompt:str
    tool_schema:List[Dict[str, Any]]
    user_input:str
    message: List[Dict[str, Any]]
    final_output:str
    total_tokens:int 
    latency_ms:float
    error:Optional[str]
    source_code: Optional[str]

class TelemetryMetrics(TypedDict):
    health_score: int
    total_tokens: int
    estimated_cost_usd: float
    total_latency_ms: float
    tool_call_count: int
    tool_error_count: int
    tool_error_rate_pct: float
    step_breakdown: List[Dict[str,Any]]
class AnomalyReport(TypedDict):
    detected:bool
    failure_type:str
    severity:str
    evidence:str
    signature:str

class AgentZeroState(TypedDict):
    #input
    trace: ExecutionTrace
    golden_cases: List[Dict[str, any]] #Regression test inputs + expected assertions

    #Node1: Collect and detect
    telemetry: TelemetryMetrics
    anomaly:AnomalyReport
    known_fix: Optional[Dict[str, Any]]

    #Node:2 Root cause ananlyst
    bug_category:str
    root_cause:str
    fix_strategy: str

    #Node3: Fix proposal
    patched_system_prompt:str
    proposed_code_patch: Optional[str]
    prompt_diff_summary:str

    #HITL gate
    human_approved:bool
    human_feedback:Optional[str]

    #Node4: Evaluating the fix
    eval_passed:bool
    eval_logs:list[str]
    retry_count:int
    max_retries:int
    status:str