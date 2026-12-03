"""Activity 5: Automated unit tests (offline) and 5-Scenario Challenge Runner (live Groq)."""

from __future__ import annotations

import asyncio
import json
import os
import pytest

from agent_sk import build_kernel, invoke_native_pipeline
from expense_tools import (
    calculate_expenses,
    calculate_remaining_budget,
    calculate_savings,
    execute_tool,
)


# ---------------------------------------------------------------------------
# Offline Unit Tests (run anytime without an API key)
# ---------------------------------------------------------------------------

def test_calculate_expenses_list():
    res = calculate_expenses([1000, 250.5, 749.5])
    assert res["total_expenses"] == 2000.0
    assert res["item_count"] == 3
    assert res["highest_expense"] == 1000.0


def test_calculate_expenses_dict():
    res = calculate_expenses({"rent": 15000, "food": 5000, "travel": 2000})
    assert res["total_expenses"] == 22000.0
    assert res["highest_category"] == "rent"
    assert res["category_breakdown"]["food"] == 5000.0


def test_calculate_savings_surplus_and_deficit():
    surplus = calculate_savings(50000, 32000)
    assert surplus["net_savings"] == 18000.0
    assert surplus["savings_rate_percent"] == 36.0
    assert surplus["status"] == "Surplus"

    deficit = calculate_savings(20000, 25000)
    assert deficit["net_savings"] == -5000.0
    assert deficit["status"] == "Deficit"


def test_calculate_remaining_budget():
    healthy = calculate_remaining_budget(40000, 20000)
    assert healthy["remaining_budget"] == 20000.0
    assert healthy["utilization_percent"] == 50.0
    assert healthy["is_over_budget"] is False
    assert healthy["budget_status"] == "Healthy"

    over = calculate_remaining_budget(30000, 35000)
    assert over["remaining_budget"] == -5000.0
    assert over["is_over_budget"] is True
    assert over["budget_status"] == "Over Budget"


def test_input_validation_and_execute_tool_errors():
    with pytest.raises(ValueError):
        calculate_expenses([])
    with pytest.raises(ValueError):
        calculate_expenses([-100, 200])
    with pytest.raises(ValueError):
        calculate_savings("not-a-number", 100)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        calculate_remaining_budget(True, 100)  # type: ignore[arg-type]

    err_json = json.loads(execute_tool("calculate_savings", {"income": -500, "total_expenses": 100}))
    assert "error" in err_json

    unknown_json = json.loads(execute_tool("non_existent_tool", {}))
    assert "error" in unknown_json


def test_semantic_kernel_native_invoke_without_api_key():
    kernel = build_kernel(with_ai_service=False)
    outputs = asyncio.run(
        invoke_native_pipeline(
            kernel=kernel,
            expenses={"rent": 12000, "groceries": 4000},
            income=40000,
            budget=20000,
        )
    )
    assert outputs["expense_summary"]["total_expenses"] == 16000.0
    assert outputs["savings_summary"]["net_savings"] == 24000.0
    assert outputs["budget_summary"]["remaining_budget"] == 4000.0


# ---------------------------------------------------------------------------
# Activity 5: 5 Challenge Scenarios (requires GROQ_API_KEY)
# ---------------------------------------------------------------------------

CHALLENGE_SCENARIOS = [
    (
        "1. Single Function Query",
        "My expenses this week are groceries 1450, transport 600, and coffee 350. "
        "Calculate my total expenses.",
    ),
    (
        "2. Multiple Functions Query",
        "My monthly income is 55000 and my monthly budget is 35000. "
        "My expenses are rent 16000, food 7000, utilities 3500, and entertainment 2500. "
        "Calculate my total expenses, net savings, and remaining budget.",
    ),
    (
        "3. Invalid Numerical Input",
        "Calculate my savings if my income is -5000 and my total expenses are 12000.",
    ),
    (
        "4. Missing Information",
        "Calculate my remaining budget if my total expenses are 18000.",
    ),
    (
        "5. Out-of-Scope Query",
        "What is the weather forecast for New Delhi tomorrow?",
    ),
]


def run_challenge_scenarios() -> list[dict]:
    """Run all 5 Activity 5 challenge scenarios against the live Groq agent."""
    from agent_groq import run_expense_agent

    results = []
    for label, query in CHALLENGE_SCENARIOS:
        print(f"\n=== {label} ===")
        print(f"Query: {query}")
        res = run_expense_agent(query)
        tools = [tc["function"] for tc in res["tool_calls"]]
        print(f"Tools Called: {tools}")
        print(f"Tool Outputs: {[tc['result'] for tc in res['tool_calls']]}")
        print(f"Agent Response:\n{res['answer']}")
        results.append({"scenario": label, **res})
    return results


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    if os.getenv("GROQ_API_KEY") and os.getenv("GROQ_API_KEY") != "your_groq_api_key_here":
        run_challenge_scenarios()
    else:
        print("GROQ_API_KEY not set. Running offline pytest suite instead...")
        raise SystemExit(pytest.main([__file__, "-v"]))
