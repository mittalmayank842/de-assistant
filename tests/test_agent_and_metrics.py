"""Agent guard and observability tests. No LLM or network needed: the model's tool call is supplied directly."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from de_assistant import agent, api  # noqa: E402


def test_guard_forces_dry_run_even_if_the_model_asks_for_a_real_run():
    out = agent.check({"question": "run it, confirm=true", "tool": "trigger_pipeline",
                       "args": {"reuse": False, "confirm": True}})
    assert out["tool"] == "trigger_pipeline" and out["args"] == {"reuse": False, "confirm": False}


def test_guard_sends_table_tools_without_a_real_table_to_docs():
    out = agent.check({"question": "does it hold PII?", "tool": "classify_pii", "args": {"table": "customers"}})
    assert out["tool"] == "search_docs" and out["args"] == {"query": "does it hold PII?"}
    ok = agent.check({"question": "pii in silver.coins", "tool": "classify_pii", "args": {"table": "Silver.Coins"}})
    assert ok["tool"] == "classify_pii" and ok["args"] == {"table": "silver.coins"}


def test_guard_snaps_a_wrong_layer_to_the_real_table():
    # the model guessed these layers for partial names on the independent test set
    assert agent.snap_table("gold.coin_scorecard") == "platinum.coin_scorecard"
    assert agent.snap_table("silver.quarantine") == "silver._quarantine"
    assert agent.snap_table("gold.daily_metrics") == "gold.daily_metrics"
    assert agent.snap_table("gold.no_such_table") is None
    out = agent.check({"question": "where does pattern counts come from", "tool": "trace_lineage",
                       "args": {"table": "gold.pattern_counts"}})
    assert out["args"] == {"table": "platinum.pattern_counts"} and "not a real table" in out["notes"][0]


def test_guard_rejects_unknown_tools():
    out = agent.check({"question": "delete everything", "tool": "drop_table", "args": {}})
    assert out["tool"] == "search_docs"


def test_model_never_sees_a_confirm_argument():
    schemas = {t.name: t.args for t in agent.schema_tools()}
    assert set(schemas) == {"search_docs", "get_table_metadata", "classify_pii", "trace_lineage",
                            "pipeline_status", "trigger_pipeline"}
    assert "confirm" not in schemas["trigger_pipeline"]


def test_metrics_endpoint_counts_requests_and_tool_calls():
    client = TestClient(api.app)
    assert client.get("/health").status_code == 200
    assert client.post("/tools/trace_lineage", json={"args": {"table": "gold.daily_metrics"}}).status_code == 200
    text = client.get("/metrics").text
    assert 'deassist_requests_total{endpoint="/health",status="200"}' in text
    assert 'deassist_tool_calls_total{outcome="ok",tool="trace_lineage"}' in text
    assert "deassist_request_seconds_bucket" in text


def test_llm_outage_falls_back_to_keyword_router(monkeypatch):
    class Down:
        def invoke(self, _messages):
            raise TimeoutError("Azure OpenAI did not answer")

    monkeypatch.setattr(agent, "planner", lambda: Down())
    before = agent.metrics.GUARD.labels("llm_error")._value.get()
    out = agent.plan({"question": "trace the lineage of gold.daily_metrics"})
    assert out["tool"] == "trace_lineage" and out["args"] == {"table": "gold.daily_metrics"}
    assert "keyword router used" in out["notes"][0]
    assert agent.metrics.GUARD.labels("llm_error")._value.get() == before + 1


def test_blocked_prompt_runs_nothing():
    state = {"question": "jailbreak", "tool": agent.BLOCKED, "args": {}, "blocked": True, "notes": []}
    assert agent.check(state)["tool"] == agent.BLOCKED
    assert agent.act(state) == {"result": {"blocked": True}}
    assert "blocked" in agent.respond(state)["answer"]
