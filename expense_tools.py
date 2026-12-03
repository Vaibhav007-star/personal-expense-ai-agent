"""Native Python functions, validation, and OpenAI-compatible JSON schemas
for the Personal Expense Agent (Activities 2 & 3).
"""

from __future__ import annotations

import json
import math
from typing import Any


def _validate_non_negative_number(value: Any, field_name: str) -> float:
    """Validate that a value is a finite, non-negative number (excluding bools)."""
    if isinstance(value, bool):
        raise ValueError(f"'{field_name}' must be a number, not a boolean.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field_name}' must be a valid number, got {value!r}.") from exc
    if not math.isfinite(num):
        raise ValueError(f"'{field_name}' must be a finite number.")
    if num < 0:
        raise ValueError(f"'{field_name}' cannot be negative (got {num}).")
    return num


def calculate_expenses(
    expenses: list[float] | dict[str, float],
) -> dict[str, Any]:
    """Calculate total expenses, count, average, and highest item.

    Args:
        expenses: A non-empty list of expense amounts or a dict mapping
            category names to expense amounts.

    Returns:
        Dictionary with total_expenses, item_count, average_expense,
        highest_expense, and optional category_breakdown.
    """
    if isinstance(expenses, str):
        try:
            expenses = json.loads(expenses)
        except json.JSONDecodeError as exc:
            raise ValueError("'expenses' string must be valid JSON list or object.") from exc

    if isinstance(expenses, dict):
        if not expenses:
            raise ValueError("'expenses' dictionary cannot be empty.")
        cleaned: dict[str, float] = {}
        for category, amount in expenses.items():
            cat_name = str(category).strip() or "uncategorized"
            cleaned[cat_name] = round(_validate_non_negative_number(amount, f"expenses[{cat_name}]"), 2)
        amounts = list(cleaned.values())
        highest_category = max(cleaned, key=lambda k: cleaned[k])
        total = round(sum(amounts), 2)
        return {
            "total_expenses": total,
            "item_count": len(amounts),
            "average_expense": round(total / len(amounts), 2),
            "highest_expense": cleaned[highest_category],
            "highest_category": highest_category,
            "category_breakdown": cleaned,
        }

    if isinstance(expenses, (list, tuple)):
        if not expenses:
            raise ValueError("'expenses' list cannot be empty.")
        amounts = [
            round(_validate_non_negative_number(val, f"expenses[{idx}]"), 2)
            for idx, val in enumerate(expenses)
        ]
        total = round(sum(amounts), 2)
        return {
            "total_expenses": total,
            "item_count": len(amounts),
            "average_expense": round(total / len(amounts), 2),
            "highest_expense": max(amounts),
        }

    raise ValueError("'expenses' must be a list of numbers or a category-to-amount dictionary.")


def calculate_savings(income: float, total_expenses: float) -> dict[str, Any]:
    """Calculate net savings and savings rate percentage from income and expenses.

    Args:
        income: Total income for the period (must be >= 0).
        total_expenses: Total expenses for the period (must be >= 0).

    Returns:
        Dictionary with income, total_expenses, net_savings,
        savings_rate_percent, and status.
    """
    inc = _validate_non_negative_number(income, "income")
    exp = _validate_non_negative_number(total_expenses, "total_expenses")

    net_savings = round(inc - exp, 2)
    savings_rate = round((net_savings / inc) * 100, 2) if inc > 0 else 0.0

    if net_savings > 0:
        status = "Surplus"
    elif net_savings == 0:
        status = "Break-even"
    else:
        status = "Deficit"

    return {
        "income": round(inc, 2),
        "total_expenses": round(exp, 2),
        "net_savings": net_savings,
        "savings_rate_percent": savings_rate,
        "status": status,
    }


def calculate_remaining_budget(budget: float, total_expenses: float) -> dict[str, Any]:
    """Calculate remaining budget, utilization percentage, and budget health status.

    Args:
        budget: Planned budget limit for the period (must be >= 0).
        total_expenses: Total expenses spent so far (must be >= 0).

    Returns:
        Dictionary with budget, total_expenses, remaining_budget,
        utilization_percent, is_over_budget, and budget_status.
    """
    bud = _validate_non_negative_number(budget, "budget")
    exp = _validate_non_negative_number(total_expenses, "total_expenses")

    remaining = round(bud - exp, 2)
    utilization = round((exp / bud) * 100, 2) if bud > 0 else (100.0 if exp > 0 else 0.0)
    is_over = exp > bud

    if is_over:
        budget_status = "Over Budget"
    elif utilization >= 80.0:
        budget_status = "Caution (>=80% used)"
    else:
        budget_status = "Healthy"

    return {
        "budget": round(bud, 2),
        "total_expenses": round(exp, 2),
        "remaining_budget": remaining,
        "utilization_percent": utilization,
        "is_over_budget": is_over,
        "budget_status": budget_status,
    }


# OpenAI-compatible JSON schemas for Groq function calling (Activity 3)
EXPENSE_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate_expenses",
            "description": (
                "Calculate total expenses, item count, average expense, and highest expense "
                "from a list of amounts or a dictionary mapping categories to amounts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expenses": {
                        "description": (
                            "Expense amounts as either an array of non-negative numbers "
                            "(e.g. [1200, 350, 150]) or an object mapping category names "
                            "to non-negative numbers (e.g. {\"rent\": 1200, \"food\": 350})."
                        ),
                        "oneOf": [
                            {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 1,
                            },
                            {
                                "type": "object",
                                "additionalProperties": {"type": "number"},
                            },
                        ],
                    }
                },
                "required": ["expenses"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_savings",
            "description": (
                "Calculate net savings, savings rate percentage, and financial status "
                "(Surplus, Break-even, or Deficit) given income and total expenses."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "income": {
                        "type": "number",
                        "description": "Total income for the period (non-negative).",
                    },
                    "total_expenses": {
                        "type": "number",
                        "description": "Total expenses for the period (non-negative).",
                    },
                },
                "required": ["income", "total_expenses"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_remaining_budget",
            "description": (
                "Calculate remaining budget, budget utilization percentage, and budget health "
                "status (Healthy, Caution, or Over Budget) given a budget limit and total expenses."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "budget": {
                        "type": "number",
                        "description": "Planned budget limit for the period (non-negative).",
                    },
                    "total_expenses": {
                        "type": "number",
                        "description": "Total expenses spent so far (non-negative).",
                    },
                },
                "required": ["budget", "total_expenses"],
            },
        },
    },
]

TOOL_REGISTRY = {
    "calculate_expenses": calculate_expenses,
    "calculate_savings": calculate_savings,
    "calculate_remaining_budget": calculate_remaining_budget,
}


def execute_tool(name: str, arguments: dict[str, Any] | str) -> str:
    """Safely execute a registered native tool and return a JSON string result."""
    if name not in TOOL_REGISTRY:
        return json.dumps({"error": f"Unknown function '{name}'."})

    try:
        parsed_args = json.loads(arguments) if isinstance(arguments, str) else arguments
        if not isinstance(parsed_args, dict):
            return json.dumps({"error": "Tool arguments must be a JSON object."})
        result = TOOL_REGISTRY[name](**parsed_args)
        return json.dumps(result)
    except (ValueError, TypeError) as exc:
        return json.dumps({"error": str(exc)})
    except Exception as exc:  # pragma: no cover - defensive fallback
        return json.dumps({"error": f"Unexpected tool execution error: {exc}"})
