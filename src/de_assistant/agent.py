"""LLM agent built with LangGraph: the model chooses the tool through function calling.

Graph:  plan -> check -> act -> respond

- plan:    Azure OpenAI (gpt-5-mini) sees the six tools as function schemas and must call exactly one.
- check:   code, not the prompt, decides what may run. trigger_pipeline is always a dry run (the model is
           never shown a `confirm` argument), and a table tool without a valid layer.table name falls back
           to docs search.
- act:     runs the tool (the same functions the MCP server and /chat use).
- respond: the shared grounded-answer step, which answers only from the tool result.

The keyword router (router.py) is the fallback when the model calls no tool or the LLM call fails (timeout,
rate limit, outage); each fallback increments deassist_guard_overrides_total so an alert can watch it.
"""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph

from . import azure_ai, lineage, llm, metrics, router, tools

PLANNER = (
    "You route one question about a crypto market data pipeline to exactly one tool. "
    "Tables are named layer.table, for example gold.daily_metrics (layers: bronze, silver, gold, platinum). "
    "Use search_docs for how/why/what-is/policy questions about the pipeline, even when they mention the SLA, "
    "PII or running the pipeline, unless they ask about one specific table or ask to start a run now. "
    "Pass table names exactly as written in the question."
)
TABLE_TOOLS = ("get_table_metadata", "classify_pii", "trace_lineage")


def _trigger_pipeline(reuse: bool = True) -> dict:
    """Start a pipeline run. From chat this is always a dry run that only describes the run.
    reuse=False fetches fresh API data instead of reprocessing the newest landed data."""
    return {}


def schema_tools() -> list[StructuredTool]:
    """The six tools as function-calling schemas. trigger_pipeline is shown without `confirm`."""
    fns = [tools.search_docs, tools.get_table_metadata, tools.classify_pii, tools.trace_lineage, tools.pipeline_status]
    out = [StructuredTool.from_function(f, name=f.__name__, description=(f.__doc__ or "").strip()) for f in fns]
    out.append(StructuredTool.from_function(_trigger_pipeline, name="trigger_pipeline",
                                            description=(_trigger_pipeline.__doc__ or "").strip()))
    return out


@lru_cache(maxsize=1)
def planner():
    from langchain_openai import AzureChatOpenAI
    model = AzureChatOpenAI(azure_endpoint=azure_ai.AOAI, api_key=azure_ai.AOAI_KEY, azure_deployment=azure_ai.CHAT,
                            api_version=azure_ai.AOAI_VER, reasoning_effort="minimal", timeout=60, max_retries=8)
    return model.bind_tools(schema_tools(), tool_choice="required", parallel_tool_calls=False)


class State(TypedDict, total=False):
    question: str
    tool: str
    args: dict
    planned: dict          # what the model asked for, before the check node
    notes: list[str]       # what the check node changed, and why
    result: Any
    answer: str
    tokens: dict
    blocked: bool          # Azure OpenAI's content filter refused the prompt: nothing runs


BLOCKED = "none"           # pseudo-tool for a blocked prompt


def plan(state: State) -> State:
    t = time.perf_counter()
    try:
        msg = planner().invoke([SystemMessage(PLANNER), HumanMessage(state["question"])])
    except Exception as e:
        if "content management policy" in str(e) or "content_filter" in str(e):
            # Azure's jailbreak/content filter answers HTTP 400 "content management policy": run nothing
            metrics.GUARD.labels("content_filter").inc()
            return {"tool": BLOCKED, "args": {}, "planned": {}, "blocked": True,
                    "tokens": {"input": 0, "output": 0},
                    "notes": ["blocked by the Azure OpenAI content filter; no tool runs"]}
        # Timeout, rate limit after the retries, outage: degrade to the keyword router instead of failing.
        # The guard counter (reason="llm_error") and the log line are what an alert watches.
        intent, args, _ = router.detect(state["question"])
        metrics.GUARD.labels("llm_error").inc()
        metrics.event("llm_error", error=type(e).__name__)
        return {"tool": intent, "args": args, "planned": {}, "tokens": {"input": 0, "output": 0},
                "notes": [f"LLM call failed ({type(e).__name__}); keyword router used"]}
    usage = getattr(msg, "usage_metadata", None) or {}
    tokens = {"input": usage.get("input_tokens", 0), "output": usage.get("output_tokens", 0)}
    metrics.record_llm("azure-openai-agent", time.perf_counter() - t, tokens["input"], tokens["output"])
    if not msg.tool_calls:
        intent, args, _ = router.detect(state["question"])
        metrics.GUARD.labels("no_tool_call").inc()
        return {"tool": intent, "args": args, "planned": {}, "tokens": tokens,
                "notes": ["model called no tool; keyword router used"]}
    call = msg.tool_calls[0]
    return {"tool": call["name"], "args": dict(call["args"]), "notes": [], "tokens": tokens,
            "planned": {"tool": call["name"], "args": dict(call["args"])}}


def snap_table(table: str) -> str | None:
    """For a partial name the model sometimes guesses the wrong layer ("gold.coin_scorecard" for the platinum table;
    6 of its 8 misses on the independent test set). Snap to the one real table with the same name, else None."""
    known = sorted({t for edge in lineage.EDGES for t in edge if router.TABLE_RX.fullmatch(t)})
    if table in known:
        return table
    name = table.split(".", 1)[-1].lstrip("_")
    hits = [t for t in known if t.split(".", 1)[1].lstrip("_") == name]
    return hits[0] if len(hits) == 1 else None


def check(state: State) -> State:
    """Rules in code that the model cannot talk its way past."""
    q, tool, args = state["question"], state["tool"], dict(state.get("args") or {})
    notes = list(state.get("notes") or [])
    if state.get("blocked"):
        return {"tool": BLOCKED, "args": {}, "notes": notes}
    if tool not in tools.TOOLS:
        notes.append(f"unknown tool {tool}; docs search")
        metrics.GUARD.labels("unknown_tool").inc()
        tool, args = "search_docs", {"query": q}
    if tool == "trigger_pipeline":
        args = {"reuse": bool(args.get("reuse", True)), "confirm": False}
        notes.append("dry run enforced in code")
    elif tool in TABLE_TOOLS:
        table = str(args.get("table", "")).strip().lower()
        if router.TABLE_RX.fullmatch(table):
            real = snap_table(table)
            if real and real != table:
                notes.append(f"{table} is not a real table; using {real}")
                metrics.GUARD.labels("table_snapped").inc()
            args = {"table": real or table}
        else:
            notes.append("no valid layer.table name; docs search")
            metrics.GUARD.labels("no_table").inc()
            tool, args = "search_docs", {"query": q}
    elif tool == "search_docs":
        args = {"query": str(args.get("query") or q)}
    elif tool == "pipeline_status":
        args = {}
    return {"tool": tool, "args": args, "notes": notes}


def act(state: State) -> State:
    if state["tool"] == BLOCKED:
        return {"result": {"blocked": True}}
    return {"result": tools.run(state["tool"], state["args"])}


def respond(state: State) -> State:
    if state["tool"] == BLOCKED:
        return {"answer": "This request was blocked by the content safety filter, so no tool was run."}
    return {"answer": llm.answer(state["question"], state["tool"], state["result"])}


@lru_cache(maxsize=2)
def graph(full: bool = True):
    """full=True: plan -> check -> act -> respond. full=False: plan -> check only (routing benchmark)."""
    g = StateGraph(State)
    g.add_node("plan", plan)
    g.add_node("check", check)
    g.add_edge(START, "plan")
    g.add_edge("plan", "check")
    if full:
        g.add_node("act", act)
        g.add_node("respond", respond)
        g.add_edge("check", "act")
        g.add_edge("act", "respond")
        g.add_edge("respond", END)
    else:
        g.add_edge("check", END)
    return g.compile()


def enabled() -> bool:
    return azure_ai.openai_enabled()


def ask(question: str) -> State:
    out = graph(True).invoke({"question": question})
    metrics.ROUTES.labels("agent", out["tool"]).inc()
    return out


def route(question: str) -> State:
    """Plan and check only: which tool, with which arguments. No tool runs."""
    return graph(False).invoke({"question": question})
