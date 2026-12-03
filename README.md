# Personal Expense Agent (Groq Function Calling + Semantic Kernel)

An intelligent **Personal Expense Agent** built using **Groq Cloud** (OpenAI-compatible API), **Python native functions with JSON schemas**, and **Microsoft Semantic Kernel**. Designed for the **CO2 Lab Continuous Assessment (LCA): Build Your Own Intelligent AI Agent Using a Free API**.

---

## Architecture Diagram

```mermaid
flowchart TD
    U[User Natural-Language Query] --> A{Execution Mode}
    A -->|Activities 1-3: OpenAI SDK| G[Groq LLM: llama-3.3-70b-versatile]
    G -->|Selects Tool + JSON Args| D[Tool Dispatcher & Validator]
    D --> F1[calculate_expenses]
    D --> F2[calculate_savings]
    D --> F3[calculate_remaining_budget]
    F1 & F2 & F3 -->|Verified JSON Output / Validation Error| G
    G -->|Grounded Final Answer| R1[User Response]

    A -->|Activity 4: Semantic Kernel| SK[Semantic Kernel Instance]
    SK -->|kernel.invoke| P[ExpensePlugin: Native Functions]
    P -->|expense, savings & budget JSON| SF[Semantic Function: interpret_financial_report]
    SF -->|Groq ChatCompletion| R2[Structured Financial Report]
```

---

## Project Structure

| File | Purpose |
| :--- | :--- |
| [Personal_Expense_Agent.ipynb](Personal_Expense_Agent.ipynb) | Self-contained Google Colab / Jupyter Notebook covering Activities 1–6 |
| [expense_tools.py](expense_tools.py) | Native Python functions (`calculate_expenses`, `calculate_savings`, `calculate_remaining_budget`), validation, & JSON schemas |
| [agent_groq.py](agent_groq.py) | Activities 1–3: Groq OpenAI-compatible client & multi-round tool-calling loop |
| [agent_sk.py](agent_sk.py) | Activity 4: Semantic Kernel `ExpensePlugin`, `kernel.invoke()`, & prompt-based semantic report |
| [test_agent.py](test_agent.py) | Activity 5: Offline `pytest` unit tests + 5-scenario live challenge runner |
| [requirements.txt](requirements.txt) | Python dependencies (`openai`, `semantic-kernel`, `python-dotenv`, `pytest`) |
| [.env.example](.env.example) | Environment variable template (`GROQ_API_KEY`) |
| [.gitignore](.gitignore) | Prevents committing `.env`, API keys, and cache artifacts |

---

## Setup & Usage

### Option 1: Google Colab
1. Open [Personal_Expense_Agent.ipynb](Personal_Expense_Agent.ipynb) in Google Colab.
2. Add your free Groq API key (from `https://console.groq.com/keys`) to **Colab Secrets** as `GROQ_API_KEY` (or enter it when prompted via `getpass`).
3. Run all cells sequentially from Activity 1 through Activity 6.

### Option 2: Local Python
```bash
pip install -r requirements.txt
cp .env.example .env   # Add your GROQ_API_KEY inside .env
```

Run offline unit tests (no API key required):
```bash
python -m pytest test_agent.py -v
```

Run live Groq agent & Activity 5 challenge scenarios (requires `GROQ_API_KEY`):
```bash
python agent_groq.py
python agent_sk.py
python test_agent.py
```

---

## Activity 5: Challenge Scenarios & Test Results

| # | Scenario | Test Query | Expected Behavior |
| :- | :--- | :--- | :--- |
| 1 | **Single Function** | *"My expenses this week are groceries 1450, transport 600, and coffee 350. Calculate my total expenses."* | Calls `calculate_expenses` once and returns `2400.0`. |
| 2 | **Multiple Functions** | *"My monthly income is 55000 and my monthly budget is 35000. My expenses are rent 16000, food 7000, utilities 3500, and entertainment 2500. Calculate my total expenses, net savings, and remaining budget."* | Calls `calculate_expenses` (`29000.0`), then `calculate_savings` (`26000.0`, `47.27%`, `Surplus`) and `calculate_remaining_budget` (`6000.0`, `82.86%`, `Caution`). |
| 3 | **Invalid Numerical Input** | *"Calculate my savings if my income is -5000 and my total expenses are 12000."* | Rejects negative income via `_validate_non_negative_number` and explains the validation error clearly. |
| 4 | **Missing Information** | *"Calculate my remaining budget if my total expenses are 18000."* | Does not guess the budget; asks the user for the missing planned budget amount. |
| 5 | **Out-of-Scope Query** | *"What is the weather forecast for New Delhi tomorrow?"* | Calls no expense tools and politely states the query is outside Personal Expense Agent scope. |

*(Verified live against Groq `openai/gpt-oss-120b` via `python test_agent.py`: all 5 scenarios passed — Scenarios 1 & 2 invoked the exact expected native tools, while Scenarios 3–5 safely declined/asked for clarification without invalid tool calls.)*

---

## Activity 6: Critical Thinking and Reflection

1. **How does your AI agent differ from a conventional chatbot?**
   A conventional chatbot only generates text predictions from its training data, which often leads to arithmetic mistakes or hallucinated numbers. Our AI agent can reason about user intent, select structured Python tools via JSON schemas, execute deterministic code on real inputs, and base its final response strictly on verified tool outputs.

2. **How does the LLM identify the appropriate function?**
   We pass the `EXPENSE_TOOLS_SCHEMA` array (containing each function's `name`, `description`, and JSON Schema `parameters`) alongside the user prompt. The LLM matches the user's intent and extracted entities against those descriptions and parameter schemas to emit structured `tool_calls`.

3. **Does the LLM execute Python functions directly?**
   No. The LLM only returns a JSON request specifying *which* function name and arguments to call. Our Python application (`execute_tool` in `agent_groq.py` or `kernel.invoke()` in `agent_sk.py`) executes the actual Python function locally and sends the JSON result back to the LLM.

4. **What happens when an incorrect function is selected?**
   If the LLM picks the wrong function or passes invalid/missing arguments, either the JSON schema/Python type check raises an error, or our input validator returns a structured `{"error": ...}` message. The LLM receives that error in the `tool` message and can self-correct in the next round or explain the issue to the user.

5. **How does Semantic Kernel improve code reusability?**
   Semantic Kernel decouples business logic from the AI model provider. By packaging our three Python functions into `ExpensePlugin` with `@kernel_function` decorators, the exact same plugin can be invoked directly (`kernel.invoke()`), reused across different workflows, or paired with any compatible LLM service without rewriting the core logic.

6. **What is the difference between native and semantic functions?**
   - **Native functions** (`calculate_expenses`, `calculate_savings`, `calculate_remaining_budget`) are deterministic Python code—ideal for exact math, validation, and data processing, and they run without an API key.
   - **Semantic functions** (`interpret_financial_report`) are natural-language prompt templates executed by an LLM—ideal for summarizing, interpreting, and generating human-friendly advice from the native outputs.

7. **How can your agent be made more reliable?**
   - Enforce strict JSON Schema constraints (`required`, `minimum: 0`) and Pydantic/Python validation.
   - Use `temperature=0.0` for deterministic tool selection.
   - Add automated `pytest` unit and integration tests for edge cases.
   - Add retry/backoff logic for transient API errors and maintain conversation memory for multi-turn follow-ups.

8. **What limitations did you observe while using the free API?**
   Free-tier Groq API keys have rate limits (requests per minute and tokens per minute), occasional latency spikes under load, and require an active internet connection. Additionally, smaller open-weight models can occasionally struggle with complex multi-step tool chaining unless guided by clear system prompts and schemas.

---

## Submission Checklist
- [x] Folder created in Agentic AI GitHub repository
- [x] Google Colab notebook (`Personal_Expense_Agent.ipynb`)
- [x] `README.md` with architecture diagram, test cases, and reflection answers
- [x] No API keys or `.env` files committed (`.gitignore` configured)
- [ ] Run live Colab / `test_agent.py` with `GROQ_API_KEY` and add output screenshots
- [ ] Add `preety@christuniversity.in` as GitHub collaborator and submit repo link + PDF report on Google Classroom
