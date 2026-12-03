"""Activities 1-3: Groq OpenAI-compatible connection and Function-Calling Personal Expense Agent."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from expense_tools import EXPENSE_TOOLS_SCHEMA, execute_tool

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are a helpful, accurate Personal Expense Agent.
You MUST use the provided tools to perform all expense, savings, and budget calculations.
Rules:
1. Never invent or manually compute numbers when a tool can compute them.
2. If the user provides expenses and also asks for savings or remaining budget, call `calculate_expenses` first (if total expenses aren't already given), then call `calculate_savings` and/or `calculate_remaining_budget` using the computed total.
3. If required information is missing (e.g., income is missing when asked for savings, or expenses are missing), politely ask the user for the exact missing values instead of guessing.
4. If the user provides invalid numbers (like negative expenses or non-numeric values) or a tool returns an error, explain the validation error clearly.
5. If the user asks a question outside personal expenses, savings, or budgeting (e.g., weather, coding trivia, medical advice), politely state that it is outside your Personal Expense Agent capabilities.
6. Present final monetary values clearly and concisely based strictly on tool outputs.
"""


def get_groq_client(api_key: str | None = None) -> OpenAI:
    """Create an OpenAI-compatible client configured for Groq Cloud (Activity 1)."""
    load_dotenv()
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key or key == "your_groq_api_key_here":
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Set it in your environment or .env file "
            "(get a free key at https://console.groq.com/keys)."
        )
    return OpenAI(api_key=key, base_url=GROQ_BASE_URL)


def test_groq_connection(
    client: OpenAI | None = None,
    model: str | None = None,
) -> str:
    """Activity 1: Verify the Groq OpenAI-compatible API connection with a simple prompt."""
    client = client or get_groq_client()
    model_name = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "Reply concisely in one sentence."},
            {"role": "user", "content": "Confirm that the Groq API connection is working."},
        ],
        temperature=0.0,
        max_tokens=60,
    )
    return (response.choices[0].message.content or "").strip()


def run_expense_agent(
    user_query: str,
    client: OpenAI | None = None,
    model: str | None = None,
    max_rounds: int = 5,
) -> dict[str, Any]:
    """Activity 3: Run the natural-language Personal Expense Agent with tool calling.

    Supports single, parallel, and sequential multi-function calls.
    """
    if not user_query or not user_query.strip():
        return {
            "query": user_query,
            "answer": "Please enter a non-empty expense, savings, or budget question.",
            "tool_calls": [],
        }

    client = client or get_groq_client()
    model_name = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query.strip()},
    ]
    tool_trace: list[dict[str, Any]] = []

    for _ in range(max_rounds):
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=EXPENSE_TOOLS_SCHEMA,
            tool_choice="auto",
            temperature=0.0,
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            return {
                "query": user_query,
                "answer": (msg.content or "").strip(),
                "tool_calls": tool_trace,
            }

        # Append assistant message with tool_calls
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        # Execute each requested native Python function
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = tc.function.arguments
            fn_result = execute_tool(fn_name, fn_args)

            tool_trace.append(
                {
                    "function": fn_name,
                    "arguments": fn_args,
                    "result": fn_result,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": fn_result,
                }
            )

    return {
        "query": user_query,
        "answer": "Reached maximum tool-calling rounds without a final response.",
        "tool_calls": tool_trace,
    }


if __name__ == "__main__":
    print("--- Activity 1: Groq Connection Test ---")
    print(test_groq_connection())
    print("\n--- Activity 3: Sample Agent Query ---")
    sample = (
        "My monthly income is 60000 and my budget is 40000. "
        "My expenses are rent 18000, groceries 7500, utilities 3200, and transport 2300. "
        "Calculate my total expenses, savings, and remaining budget."
    )
    output = run_expense_agent(sample)
    print("Tools called:", [t["function"] for t in output["tool_calls"]])
    print("Answer:\n", output["answer"])
