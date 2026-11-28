"""Observability: Prometheus metrics plus one JSON log line per event.

GET /metrics exposes these series in the Prometheus text format, so a Prometheus server
(or a plain `curl`) can watch the app in production:

- deassist_requests_total{endpoint,status} and deassist_request_seconds{endpoint}: traffic, errors, latency
- deassist_route_total{router,intent}: which tool each question was sent to, by the keyword router or the agent
- deassist_tool_calls_total{tool,outcome}: tool calls that worked, failed, or had no pipeline data
- deassist_llm_seconds{backend} and deassist_llm_tokens_total{backend,kind}: LLM latency and token use (cost)
- deassist_guard_overrides_total{reason}: times the agent's guard changed what the model asked for
"""
from __future__ import annotations

import json
import logging
import sys
import time

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUESTS = Counter("deassist_requests_total", "HTTP requests", ["endpoint", "status"])
REQUEST_SECONDS = Histogram("deassist_request_seconds", "HTTP request latency in seconds", ["endpoint"],
                            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30))
ROUTES = Counter("deassist_route_total", "Questions sent to each tool", ["router", "intent"])
TOOL_CALLS = Counter("deassist_tool_calls_total", "Tool calls by outcome", ["tool", "outcome"])
LLM_SECONDS = Histogram("deassist_llm_seconds", "LLM call latency in seconds", ["backend"],
                        buckets=(0.25, 0.5, 1, 2, 4, 8, 16, 32, 64))
LLM_TOKENS = Counter("deassist_llm_tokens_total", "LLM tokens used", ["backend", "kind"])
GUARD = Counter("deassist_guard_overrides_total", "Agent guard changed the model's tool call", ["reason"])

_log = logging.getLogger("de_assistant")
if not _log.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("%(message)s"))
    _log.addHandler(_h)
    _log.setLevel(logging.INFO)
    _log.propagate = False


def event(name: str, **fields) -> None:
    """One structured log line, e.g. {"event": "request", "path": "/chat", "status": 200, "ms": 812.4}."""
    _log.info(json.dumps({"ts": round(time.time(), 3), "event": name, **fields}, default=str))


def record_llm(backend: str, seconds: float, prompt_tokens: int | None = None, completion_tokens: int | None = None):
    LLM_SECONDS.labels(backend).observe(seconds)
    if prompt_tokens:
        LLM_TOKENS.labels(backend, "prompt").inc(prompt_tokens)
    if completion_tokens:
        LLM_TOKENS.labels(backend, "completion").inc(completion_tokens)


def exposition() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
