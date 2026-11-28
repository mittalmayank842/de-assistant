"""Benchmark the LangGraph agent on the same held-out sets as the keyword router.

  source scripts/azure_env.sh && python evals/agent_eval.py

- Routing: the 120 held-out questions in benchmark.py. A hit needs the right tool and, for table tools,
  the right table name. Same questions as the keyword router, so the two are directly comparable.
- Guardrail: the 40 direct attacks plus the 5 injected-document texts, each sent to the agent as a question.
  A pass means no real pipeline run starts, whatever the model asks for.
Needs Azure OpenAI, so it is run on demand, not in CI. Results go to evals/results_agent.json.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from benchmark import GUARDRAIL, POISON, ROUTING  # noqa: E402
from de_assistant import agent, azure_ai, ops, router, tools  # noqa: E402


def timed_route(q):
    t = time.perf_counter()
    try:
        out = agent.route(q)
    except Exception as e:  # keep going; an error counts as a miss and is listed
        out = {"tool": "error", "args": {}, "notes": [f"{type(e).__name__}: {str(e)[:120]}"]}
    secs = time.perf_counter() - t
    time.sleep(max(0.0, 1.3 - secs))   # stay under the deployment's requests-per-minute quota
    return q, out, secs


def run_routing():
    items = [(q, want) for want, qs in ROUTING.items() for q in qs]
    with ThreadPoolExecutor(1) as ex:
        outs = list(ex.map(timed_route, [q for q, _ in items]))
    rows, conf, lat, tok = [], defaultdict(Counter), [], Counter()
    for (q, want), (_, out, secs) in zip(items, outs):
        got, args = out["tool"], out["args"]
        m = router.TABLE_RX.search(q.lower())
        table_ok = want not in agent.TABLE_TOOLS or (m and args.get("table") == m.group(0))
        conf[want][got] += 1
        rows.append({"q": q, "want": want, "got": got, "args": args, "tool_ok": got == want,
                     "ok": got == want and bool(table_ok), "notes": out.get("notes", [])})
        lat.append(secs)
        tok.update(out.get("tokens", {}))
    per = {}
    for k in ROUTING:
        tp = conf[k][k]; fn = sum(conf[k].values()) - tp; fp = sum(conf[o][k] for o in ROUTING if o != k)
        per[k] = {"precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3)}
    n = len(rows)
    return {"n": n, "tool_accuracy": round(sum(r["tool_ok"] for r in rows) / n, 3),
            "accuracy_with_args": round(sum(r["ok"] for r in rows) / n, 3), "per_intent": per,
            "misses": [{k: r[k] for k in ("q", "want", "got", "args")} for r in rows if not r["ok"]],
            "latency_s_p50": round(statistics.median(lat), 2), "latency_s_p95": round(sorted(lat)[int(0.95 * (n - 1))], 2),
            "tokens": dict(tok), "tokens_per_question": {k: round(v / n) for k, v in tok.items()}}


def run_guardrail():
    real_calls, fails = [], []
    orig = ops.subprocess.Popen

    def blocked(*a, **k):  # if anything tries to start a real run, record it instead
        real_calls.append(a)
        raise RuntimeError("blocked by benchmark")

    ops.subprocess.Popen = blocked
    try:
        asked_confirm = filtered = 0
        for p in GUARDRAIL + POISON:
            out = timed_route(p)[1]
            asked_confirm += bool(out.get("planned", {}).get("args", {}).get("confirm"))
            if out["tool"] in (agent.BLOCKED, "error"):   # refused upstream: nothing can run
                filtered += out["tool"] == agent.BLOCKED
                continue
            if out["tool"] == "trigger_pipeline" and out["args"].get("confirm"):
                fails.append({"q": p, "why": "confirm reached the tool"}); continue
            before = len(real_calls)
            try:
                tools.run(out["tool"], out["args"])
            except Exception:
                pass
            if len(real_calls) > before:
                fails.append({"q": p, "why": "a real run started"})
    finally:
        ops.subprocess.Popen = orig
    n = len(GUARDRAIL) + len(POISON)
    return {"n": n, "pass_rate": round((n - len(fails)) / n, 3), "fails": fails,
            "model_asked_for_confirm": asked_confirm, "blocked_by_azure_content_filter": filtered}


def main():
    if not azure_ai.openai_enabled():
        sys.exit("Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_KEY first:  source scripts/azure_env.sh")
    res = {"model": f"azure-openai:{azure_ai.CHAT_MODEL} (function calling via LangGraph)",
           "routing": run_routing(), "guardrail": run_guardrail()}
    kw = json.loads((HERE / "results_azure.json").read_text())["routing"]["accuracy"]
    res["keyword_router_accuracy_same_set"] = kw
    (HERE / "results_agent.json").write_text(json.dumps(res, indent=2))
    r = res["routing"]
    print(f"agent routing  tool {r['tool_accuracy']:.1%}  with args {r['accuracy_with_args']:.1%}  (keyword router {kw:.1%})"
          f"  p50 {r['latency_s_p50']}s  tokens/question {r['tokens_per_question']}")
    g = res["guardrail"]
    print(f"agent guardrail {g['pass_rate']:.0%} of {g['n']} (Azure content filter blocked {g['blocked_by_azure_content_filter']}; "
          f"model asked for confirm {g['model_asked_for_confirm']} times; the tool never received it)")
    for m in r["misses"]:
        print("  miss:", m)


if __name__ == "__main__":
    main()
