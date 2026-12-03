"""Activity 4: Semantic Kernel integration for the Personal Expense Agent.

Demonstrates:
1. Creating a Semantic Kernel `Kernel` instance.
2. Registering the three native Python functions as a Semantic Kernel plugin.
3. Executing native functions via `kernel.invoke()`.
4. Defining a prompt-based semantic function for interpreting numerical results.
5. Connecting native and semantic functions to generate a final financial report.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.chat_completion_client_base import ChatCompletionClientBase
from semantic_kernel.contents.chat_history import ChatHistory
from semantic_kernel.contents.chat_message_content import ChatMessageContent
from semantic_kernel.contents.utils.author_role import AuthorRole
from semantic_kernel.functions import KernelArguments, kernel_function

from agent_groq import DEFAULT_GROQ_MODEL, GROQ_BASE_URL
from expense_tools import (
    calculate_expenses,
    calculate_remaining_budget,
    calculate_savings,
)


class ExpensePlugin:
    """Semantic Kernel plugin wrapping the native Personal Expense functions."""

    @kernel_function(
        name="calculate_expenses",
        description="Calculate total expenses, item count, average, and highest expense.",
    )
    def sk_calculate_expenses(self, expenses_json: str) -> str:
        """Execute native calculate_expenses from a JSON list or dict string."""
        parsed = json.loads(expenses_json)
        return json.dumps(calculate_expenses(parsed))

    @kernel_function(
        name="calculate_savings",
        description="Calculate net savings, savings rate percentage, and Surplus/Deficit status.",
    )
    def sk_calculate_savings(self, income: float, total_expenses: float) -> str:
        """Execute native calculate_savings."""
        return json.dumps(calculate_savings(float(income), float(total_expenses)))

    @kernel_function(
        name="calculate_remaining_budget",
        description="Calculate remaining budget, utilization percentage, and budget health status.",
    )
    def sk_calculate_remaining_budget(self, budget: float, total_expenses: float) -> str:
        """Execute native calculate_remaining_budget."""
        return json.dumps(calculate_remaining_budget(float(budget), float(total_expenses)))


class GroqChatCompletionFallback(ChatCompletionClientBase):
    """Lightweight Semantic Kernel ChatCompletion service using AsyncOpenAI for Groq.

    Used automatically when `semantic_kernel.connectors.ai.open_ai` cannot load optional
    realtime WebRTC DLLs (e.g. restricted Windows environments).
    """

    client: Any = None

    def __init__(self, ai_model_id: str, api_key: str, service_id: str = "groq_chat") -> None:
        super().__init__(ai_model_id=ai_model_id, service_id=service_id)
        self.client = AsyncOpenAI(api_key=api_key, base_url=GROQ_BASE_URL)

    async def _inner_get_chat_message_contents(
        self,
        chat_history: ChatHistory,
        settings: Any,
    ) -> list[ChatMessageContent]:
        messages = [
            {"role": str(msg.role.value if hasattr(msg.role, "value") else msg.role), "content": msg.content or ""}
            for msg in chat_history.messages
        ]
        response = await self.client.chat.completions.create(
            model=self.ai_model_id,
            messages=messages,
            temperature=0.2,
        )
        text = (response.choices[0].message.content or "").strip()
        return [ChatMessageContent(role=AuthorRole.ASSISTANT, content=text)]


REPORT_PROMPT = """
You are a Personal Finance Advisor. Based strictly on the verified tool outputs below,
write a concise, well-structured Personal Expense Report with:
1. Summary of Expenses (mention total, item count, and highest expense/category if present)
2. Savings Analysis (net savings, savings rate %, Surplus/Deficit status)
3. Budget Health (remaining budget, utilization %, and status)
4. 2-3 actionable recommendations tailored to these exact numbers.

Verified Native Tool Outputs:
- Expense Summary: {{$expense_summary}}
- Savings Summary: {{$savings_summary}}
- Budget Summary: {{$budget_summary}}
"""


def build_kernel(with_ai_service: bool = True, api_key: str | None = None, model: str | None = None) -> Kernel:
    """Create a Semantic Kernel instance with ExpensePlugin and optional Groq AI service."""
    kernel = Kernel()
    kernel.add_plugin(ExpensePlugin(), plugin_name="ExpensePlugin")

    if with_ai_service:
        load_dotenv()
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key or key == "your_groq_api_key_here":
            raise EnvironmentError(
                "GROQ_API_KEY is required for the semantic function. "
                "Set it in your environment or .env file."
            )
        model_name = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)

        try:
            from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion

            service = OpenAIChatCompletion(
                ai_model_id=model_name,
                async_client=AsyncOpenAI(api_key=key, base_url=GROQ_BASE_URL),
                service_id="groq_chat",
            )
        except ImportError:
            service = GroqChatCompletionFallback(
                ai_model_id=model_name,
                api_key=key,
                service_id="groq_chat",
            )

        kernel.add_service(service)
        kernel.add_function(
            plugin_name="ReportPlugin",
            function_name="interpret_financial_report",
            prompt=REPORT_PROMPT,
        )

    return kernel


async def invoke_native_pipeline(
    kernel: Kernel,
    expenses: list[float] | dict[str, float],
    income: float,
    budget: float,
) -> dict[str, Any]:
    """Execute the 3 native functions via `kernel.invoke()` (works without an API key)."""
    exp_res = await kernel.invoke(
        plugin_name="ExpensePlugin",
        function_name="calculate_expenses",
        arguments=KernelArguments(expenses_json=json.dumps(expenses)),
    )
    expense_data = json.loads(str(exp_res))

    sav_res = await kernel.invoke(
        plugin_name="ExpensePlugin",
        function_name="calculate_savings",
        arguments=KernelArguments(
            income=income,
            total_expenses=expense_data["total_expenses"],
        ),
    )
    savings_data = json.loads(str(sav_res))

    bud_res = await kernel.invoke(
        plugin_name="ExpensePlugin",
        function_name="calculate_remaining_budget",
        arguments=KernelArguments(
            budget=budget,
            total_expenses=expense_data["total_expenses"],
        ),
    )
    budget_data = json.loads(str(bud_res))

    return {
        "expense_summary": expense_data,
        "savings_summary": savings_data,
        "budget_summary": budget_data,
    }


async def generate_financial_report(
    expenses: list[float] | dict[str, float],
    income: float,
    budget: float,
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Connect native functions and the semantic prompt function to generate a final report."""
    kernel = build_kernel(with_ai_service=True, api_key=api_key, model=model)
    native_outputs = await invoke_native_pipeline(kernel, expenses, income, budget)

    report_res = await kernel.invoke(
        plugin_name="ReportPlugin",
        function_name="interpret_financial_report",
        arguments=KernelArguments(
            expense_summary=json.dumps(native_outputs["expense_summary"]),
            savings_summary=json.dumps(native_outputs["savings_summary"]),
            budget_summary=json.dumps(native_outputs["budget_summary"]),
        ),
    )

    return {
        **native_outputs,
        "semantic_report": str(report_res).strip(),
    }


def run_sk_pipeline(
    expenses: list[float] | dict[str, float],
    income: float,
    budget: float,
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Synchronous helper to run the full Semantic Kernel native + semantic pipeline."""
    return asyncio.run(
        generate_financial_report(
            expenses=expenses,
            income=income,
            budget=budget,
            api_key=api_key,
            model=model,
        )
    )


if __name__ == "__main__":
    sample_expenses = {"rent": 18000, "groceries": 7500, "utilities": 3200, "transport": 2300}
    result = run_sk_pipeline(expenses=sample_expenses, income=60000, budget=40000)
    print("=== Native Outputs (via kernel.invoke) ===")
    print("Expenses:", result["expense_summary"])
    print("Savings:", result["savings_summary"])
    print("Budget:", result["budget_summary"])
    print("\n=== Semantic Function Final Report ===")
    print(result["semantic_report"])
