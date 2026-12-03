"""FastAPI web server for the Personal Expense AI Agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent_groq import run_expense_agent
from agent_sk import generate_financial_report
from test_agent import CHALLENGE_SCENARIOS

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Personal Expense AI Agent", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AgentQueryRequest(BaseModel):
    query: str


class SKReportRequest(BaseModel):
    income: float
    budget: float
    expenses: dict[str, float]


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/agent")
def api_run_agent(payload: AgentQueryRequest) -> dict[str, Any]:
    try:
        return run_expense_agent(payload.query)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/sk-report")
async def api_sk_report(payload: SKReportRequest) -> dict[str, Any]:
    try:
        return await generate_financial_report(
            expenses=payload.expenses,
            income=payload.income,
            budget=payload.budget,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/challenge")
def api_run_challenge() -> dict[str, Any]:
    try:
        results = []
        for label, query in CHALLENGE_SCENARIOS:
            res = run_expense_agent(query)
            results.append({"scenario": label, **res})
        return {"results": results}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
