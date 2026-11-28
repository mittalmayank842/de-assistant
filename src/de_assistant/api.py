"""FastAPI backend.

POST /chat   keyword router picks the tool, then the LLM answers from the tool result (no LLM needed to route)
POST /agent  LangGraph agent: the LLM picks the tool by function calling, code guards it, then it answers
GET  /metrics Prometheus metrics; every request also writes one JSON log line
"""
from __future__ import annotations

import os
import time
import uuid

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

from . import agent, azure_ai, config, llm, metrics, rag, router, tools
from .tools import NO_DATA, TOOLS  # noqa: F401  (NO_DATA re-exported for callers and tests)

app = FastAPI(title="Data Engineering Assistant")

ENDPOINTS = {"/health", "/index", "/chat", "/agent", "/metrics"} | {f"/tools/{t}" for t in TOOLS}


@app.middleware("http")
async def observe(request: Request, call_next):
    start, status = time.perf_counter(), 500
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    path = request.url.path if request.url.path in ENDPOINTS else "other"   # bounded label values
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = rid
        return response
    finally:
        seconds = time.perf_counter() - start
        metrics.REQUESTS.labels(path, str(status)).inc()
        metrics.REQUEST_SECONDS.labels(path).observe(seconds)
        if path != "/metrics":
            metrics.event("request", request_id=rid, path=path, status=status, ms=round(seconds * 1000, 1))


def run_tool(name: str, args: dict):
    return tools.run(name, args)


class Ask(BaseModel):
    question: str


class Call(BaseModel):
    args: dict = {}


@app.get("/health")
def health():
    backend = "azure" if azure_ai.search_enabled() else "local"
    return {"ok": True, "version": os.getenv("GIT_SHA", "dev"), "backend": backend,
            "llm": (azure_ai.CHAT_MODEL if azure_ai.openai_enabled() else config.OLLAMA_MODEL),
            "agent": agent.enabled(), "tables": router.known_tables(), "tools": list(TOOLS)}


@app.get("/metrics")
def prometheus_metrics():
    body, content_type = metrics.exposition()
    return Response(body, media_type=content_type)


@app.post("/index")
def index():
    return {"chunks_indexed": rag.build_index()}


@app.post("/chat")
def chat(body: Ask):
    intent, args, confidence = router.detect(body.question)
    metrics.ROUTES.labels("keyword", intent).inc()
    result = run_tool(intent, args)
    return {"intent": intent, "confidence": confidence, "args": args, "tool_result": result,
            "answer": llm.answer(body.question, intent, result)}


@app.post("/agent")
def agent_chat(body: Ask):
    if not agent.enabled():
        raise HTTPException(503, "The agent needs Azure OpenAI (AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_KEY); use /chat.")
    out = agent.ask(body.question)
    return {"tool": out["tool"], "args": out["args"], "model_asked_for": out.get("planned"),
            "guard_notes": out.get("notes", []), "tool_result": out.get("result"), "answer": out.get("answer")}


@app.post("/tools/{name}")
def call_tool(name: str, body: Call):
    if name not in TOOLS:
        raise HTTPException(404, f"unknown tool {name}")
    return run_tool(name, body.args)
