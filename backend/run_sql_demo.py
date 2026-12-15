import uuid
from target_agent.sql_agent import run_sql_agent
from agent_zero.graph import build_agent_zero_graph
from agent_zero.memory import PatternMemory


def main():
    print("\n" + "=" * 70)
    print("STEP 1: RUNNING TARGET AGENT #2 (SQL ANALYTICS AGENT)")
    print("=" * 70)

    failing_query = "What is the total revenue generated in the North region?"
    trace = run_sql_agent(failing_query)

    print(f"Target Agent   : {trace['agent_name']}")
    print(f"Latency        : {trace['latency_ms']} ms | Est. Tokens: {trace['total_tokens']}")
    print(f"Messages Count : {len(trace['messages'])}")
    print(f"Final Output   : {trace['final_output'][:180]}")

    golden_cases = [
        {
            "input": "How much revenue did the SaaS category make?",
            "expected_contains": "210000",
        },
        {
            "input": "List all distinct regions in the orders table.",
            "expected_contains": "North",
        },
    ]

    print("\n" + "=" * 70)
    print("STEP 2: LAUNCHING AGENTZERO (ZERO CHANGES TO CORE ENGINE)")
    print("=" * 70)

    memory = PatternMemory()
    agent_zero = build_agent_zero_graph(target_runner=run_sql_agent, memory=memory)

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

    for event in agent_zero.stream(initial_state, config=thread_config, stream_mode="updates"):
        for node_name, output in event.items():
            print(f"\n[Node Executed: {node_name}]")
            if node_name == "collect_and_detect":
                anom = output["anomaly"]
                print(f"  -> Anomaly  : {anom['failure_type']} (Severity: {anom['severity']})")
                print(f"  -> Evidence : {anom['evidence']}")
                print(f"  -> Signature: {anom['signature']}")
            elif node_name == "root_cause_analyst":
                print(f"  -> Root Cause  : {output['root_cause']}")
                print(f"  -> Fix Strategy: {output['fix_strategy']}")
            elif node_name == "fix_proposer":
                print(f"  -> Diff Summary: {output['prompt_diff_summary']}")
                print("\n--- PROPOSED PATCHED SYSTEM PROMPT ---")
                print(output["patched_system_prompt"])
                print("--------------------------------------")

    snapshot = agent_zero.get_state(thread_config)
    if snapshot.next and "evaluate_fix" in snapshot.next:
        print("\n" + "=" * 70)
        print("STEP 3: HUMAN-IN-THE-LOOP (HITL) APPROVAL GATE")
        print("=" * 70)
        choice = input("Approve SQL Agent patch and run live regression evals? (y/n): ").strip().lower()

        if choice != "y":
            print("Patch rejected. Exiting.")
            return

        agent_zero.update_state(thread_config, {"human_approved": True})

        print("\n" + "=" * 70)
        print("STEP 4: RUNNING LIVE SQL REGRESSION EVALS")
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
        saved = memory.lookup(final_state["anomaly"]["signature"])
        if saved:
            print("\n" + "=" * 70)
            print("STEP 5: VERIFIED SQL AGENT FIX SAVED TO SQLITE MEMORY")
            print("=" * 70)
            print(f"Agent     : {saved['agent_name']}")
            print(f"Signature : {saved['signature']}")
            print(f"Saved At  : {saved['updated_at']}")


if __name__ == "__main__":
    main()