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
    anamoly:AnomalyReport
    known_fix: Optional[Dict[str, Any]]

    #Node:2 Root cause ananlyst
    root_cause:str
    fix_strategy: str

    #Node3: Fix proposal
    patched_system_prompt:str
    prompt_diff_summary:str

    #HITL gate
    human_approved:bool
    human_feedbackl:Optional[str]

    #Node4: Evaluating the fix
    eval_passed:bool
    eval_logs:list[str]
    retry_count:int
    max_retries:int
    status:str