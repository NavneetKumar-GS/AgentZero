import uuid
from target_agent.ops_agent import run_ops_agent
from agent_zero.graph import build_agent_zero_graph
from agent_zero.memory import PatternMemory


def main():
    print("\n" + "=" * 70)
    print("STEP 1: RUNNING TARGET AGENT (PATIENT ZERO) ON UNKNOWN INCIDENT")
    print("=" * 70)

    failing_query = "We are seeing a postgres_deadlock in production. What runbook applies?"
    trace = run_ops_agent(failing_query)

    print(f"Target Agent   : {trace['agent_name']}")
    print(f"Latency        : {trace['latency_ms']} ms | Est. Tokens: {trace['total_tokens']}")
    print(f"Messages Count : {len(trace['messages'])}")
    print(f"Runtime Error  : {trace['error']}")

    # Golden regression cases to ensure the fix doesn't break healthy queries
    golden_cases = [
        {
            "input": "How do we resolve redis_oom?",
            "expected_contains": "allkeys-lru",
        },
        {
            "input": "Check live metrics for payment-worker.",
            "expected_contains": "94%",
        },
    ]

    print("\n" + "=" * 70)
    print("STEP 2: LAUNCHING AGENTZERO AUTONOMOUS DEBUGGER")
    print("=" * 70)

    memory = PatternMemory()
    agent_zero = build_agent_zero_graph(target_runner=run_ops_agent, memory=memory)

    thread_config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    initial_state = {
        "trace": trace,
        "golden_cases": golden_cases,
        "retry_count": 0,
        "max_retries": 2,
        "eval_logs": [],
        "human_approved": False,
        "human_feedback": None,
    }

    # Graph runs until HITL interrupt_before=["evaluate_fix"]
    for event in agent_zero.stream(initial_state, config=thread_config, stream_mode="updates"):
        for node_name, output in event.items():
            print(f"\n[Node Executed: {node_name}]")
            if node_name == "collect_and_detect":
                anom = output["anomaly"]
                print(f"  -> Anomaly : {anom['failure_type']} (Severity: {anom['severity']})")
                print(f"  -> Evidence: {anom['evidence']}")
                print(f"  -> Signature: {anom['signature']}")
            elif node_name == "root_cause_analyst":
                print(f"  -> Root Cause  : {output['root_cause']}")
                print(f"  -> Fix Strategy: {output['fix_strategy']}")
            elif node_name == "fix_proposer":
                print(f"  -> Diff Summary: {output['prompt_diff_summary']}")
                print("\n--- PROPOSED PATCHED SYSTEM PROMPT ---")
                print(output["patched_system_prompt"])
                print("--------------------------------------")

    # Inspect paused state at HITL Checkpoint
    snapshot = agent_zero.get_state(thread_config)
    if snapshot.next and "evaluate_fix" in snapshot.next:
        print("\n" + "=" * 70)
        print("STEP 3: HUMAN-IN-THE-LOOP (HITL) APPROVAL GATE")
        print("=" * 70)
        choice = input("Approve patch and run live regression tests on Target Agent? (y/n): ").strip().lower()

        if choice != "y":
            print("Patch rejected by human operator. Exiting.")
            return

        agent_zero.update_state(thread_config, {"human_approved": True})

        print("\n" + "=" * 70)
        print("STEP 4: RUNNING LIVE REGRESSION EVALS WITH PATCHED PROMPT")
        print("=" * 70)

        for event in agent_zero.stream(None, config=thread_config, stream_mode="updates"):
            for node_name, output in event.items():
                print(f"\n[Node Executed: {node_name}]")
                if "eval_logs" in output:
                    for log in output["eval_logs"]:
                        print(f"  {log}")
                if "status" in output:
                    print(f"\nFINAL STATUS: {output['status']}")

        final_state = agent_zero.get_state(thread_config).values
        sig = final_state["anomaly"]["signature"]
        saved = memory.lookup(sig)
        if saved:
            print("\n" + "=" * 70)
            print("STEP 5: VERIFIED FIX STORED IN SQLITE PATTERN MEMORY")
            print("=" * 70)
            print(f"Signature : {saved['signature']}")
            print(f"Saved At  : {saved['updated_at']}")


if __name__ == "__main__":
    main() 