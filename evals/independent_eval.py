"""Routing on an independent test set: questions written and labeled by two separate LLM annotators, not by the author.

  source scripts/azure_env.sh && python evals/independent_eval.py

How the set was made (evals/independent_questions.json):
- Annotator A saw only a one-page brief (the 6 tools, the 14 table names) and docs 01-02. It never saw the router, the
  agent's prompts or the existing test sets. It wrote 60 questions (10 per tool) in varied styles: paraphrases, typos,
  partial table names, and labeled each with the right tool and table.
- Annotator B saw the same brief and docs plus the questions without labels, and labeled them blind.
- Only questions where both labels agree (tool, and table for table tools) are kept.

A hit needs the right tool and, for table tools, the right table, as in agent_eval.py. Both the LangGraph agent and the
keyword router are scored on the same questions. Needs Azure OpenAI, so it runs on demand, not in CI.
Results go to evals/results_independent.json.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from de_assistant import agent, router  # noqa: E402

TABLE_TOOLS = agent.TABLE_TOOLS


def score(want_tool, want_table, got_tool, got_args):
    tool_ok = got_tool == want_tool
    table_ok = want_tool not in TABLE_TOOLS or got_args.get("table") == want_table
    return tool_ok, tool_ok and table_ok


def main():
    data = json.loads((HERE / "independent_questions.json").read_text())
    rows = []
    for item in data["questions"]:
        q, want, table = item["q"], item["tool"], item.get("table")
        t = time.perf_counter()
        try:
            out = agent.route(q)
            a_tool, a_args = out["tool"], out["args"]
        except Exception as e:  # an error counts as a miss
            a_tool, a_args = "error", {"error": f"{type(e).__name__}"}
        secs = time.perf_counter() - t
        time.sleep(max(0.0, 1.3 - secs))  # stay under the deployment's requests-per-minute quota
        k_tool, k_args, _ = router.detect(q)
        a_t, a_full = score(want, table, a_tool, a_args)
        k_t, k_full = score(want, table, k_tool, k_args)
        rows.append({"q": q, "want": want, "table": table, "agent": [a_tool, a_args.get("table")],
                     "keyword": [k_tool, k_args.get("table")], "agent_ok": a_full, "keyword_ok": k_full,
                     "agent_tool_ok": a_t, "keyword_tool_ok": k_t, "secs": round(secs, 2)})
    n = len(rows)
    per_tool = {}
    for tool, c in Counter(r["want"] for r in rows).items():
        sub = [r for r in rows if r["want"] == tool]
        per_tool[tool] = {"n": c, "agent": sum(r["agent_ok"] for r in sub), "keyword": sum(r["keyword_ok"] for r in sub)}
    res = {
        "n": n, "annotator_agreement": data["agreement"],
        "agent": {"correct": sum(r["agent_ok"] for r in rows), "tool_only": sum(r["agent_tool_ok"] for r in rows)},
        "keyword": {"correct": sum(r["keyword_ok"] for r in rows), "tool_only": sum(r["keyword_tool_ok"] for r in rows)},
        "per_tool": per_tool,
        "agent_misses": [{k: r[k] for k in ("q", "want", "table", "agent")} for r in rows if not r["agent_ok"]],
        "keyword_misses": [{k: r[k] for k in ("q", "want", "table", "keyword")} for r in rows if not r["keyword_ok"]],
    }
    # The first run (before the table-name fix) is the held-out score in results_independent.json. Later runs on the
    # same questions are regression checks, not held-out, so they go to a separate file.
    out = sys.argv[1] if len(sys.argv) > 1 else "results_independent.json"
    (HERE / out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"independent set: {n} questions (annotators agreed on {data['agreement']})")
    print(f"  agent   : {res['agent']['correct']}/{n} right tool and table ({res['agent']['tool_only']}/{n} right tool)")
    print(f"  keyword : {res['keyword']['correct']}/{n} right tool and table ({res['keyword']['tool_only']}/{n} right tool)")
    for tool, v in sorted(per_tool.items()):
        print(f"    {tool:20} n={v['n']:2}  agent {v['agent']:2}  keyword {v['keyword']:2}")


if __name__ == "__main__":
    main()
