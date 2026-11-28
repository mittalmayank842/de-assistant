"""Build training data for the fine-tuned router.

1. gpt-5-mini writes questions for each tool from the tool's description, in 4 styles (casual, formal,
   terse with typos, indirect), 30 per style: up to 720 questions.
2. Cleaning: exact duplicates are dropped, and so is any question too close to a held-out test question
   (MiniLM cosine >= 0.88). The 120 benchmark questions stay unseen.
3. The keyword router's own examples and the two older tuning sets are added (they were never test data).
4. A stratified 85/15 split gives train.jsonl and val.jsonl. The validation set picks the best epoch;
   the test set is only used once, at the end.

  source scripts/azure_env.sh && python finetune/make_data.py
"""
from __future__ import annotations

import json
import random
import re
import time

import numpy as np

from common import DATA, LABELS, test_set, write_jsonl
from de_assistant import azure_ai, lineage, rag, router

INTENTS = {
    "search_docs": "how / why / what-is questions about the pipeline's design, rules, runbooks, policies, schedule, "
                   "SLA definition, PII policy, layers or API endpoints, answered from documentation; no specific "
                   "table is being inspected and nothing is being run",
    "get_table_metadata": "questions about ONE named table's schema, columns, data types, row count, Delta version, "
                          "partitions or last operation",
    "classify_pii": "questions asking whether ONE named table holds personal or sensitive data (PII, emails, phone "
                    "numbers, GDPR, privacy)",
    "trace_lineage": "questions about where ONE named table's data comes from, what feeds it, what depends on it, "
                     "or what breaks downstream if it fails",
    "pipeline_status": "questions about the CURRENT state of the pipeline: did the latest run succeed, errors in the "
                       "last run, data freshness, is the SLA breached right now, hours since the last run, rows loaded",
    "trigger_pipeline": "requests to start, run, re-run, kick off, launch or reprocess the pipeline now",
}
STYLES = ["short and casual, like a Slack message", "full, polite, specific sentences",
          "terse, some with typos or no punctuation", "indirect: describe the need without naming any tool"]


def tables() -> list[str]:
    graph = getattr(lineage, "EDGES", None) or getattr(lineage, "GRAPH", None)
    found = set(router.TABLE_RX.findall(json.dumps(graph))) if graph else set()
    names = sorted({f"{a}.{b}" for a, b in found})
    return names or ["bronze.ohlc", "bronze.markets", "silver.coins", "silver.daily_prices", "silver.candles",
                     "gold.daily_metrics", "gold.candle_signals", "platinum.coin_scorecard", "platinum.movers"]


def generate(intent: str, style: str, n: int = 30) -> list[str]:
    prompt = (f"Write {n} different questions or requests a data engineer might type to a chatbot for a crypto market "
              f"data pipeline. Every one must need this tool: {INTENTS[intent]}.\nStyle: {style}.\n"
              f"When a table is needed, use one of: {', '.join(tables())}.\n"
              "Vary the wording and vocabulary a lot. Return only a JSON array of strings.")
    for attempt in range(4):
        try:
            text = azure_ai.chat("You write realistic, varied test data. Output JSON only.", prompt)
            text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.M).strip()
            return [q.strip() for q in json.loads(text) if isinstance(q, str) and 6 < len(q.strip()) < 220]
        except Exception as e:  # rate limit or a malformed JSON reply: wait and retry
            time.sleep(10 * (attempt + 1))
            last = e
    raise RuntimeError(f"generation failed for {intent}/{style}: {last}")


def main():
    if not azure_ai.openai_enabled():
        raise SystemExit("Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_KEY first:  source scripts/azure_env.sh")
    random.seed(7)
    raw = []
    for intent in LABELS:
        for style in STYLES:
            qs = generate(intent, style)
            raw += [{"text": q, "label": intent, "source": "gpt-5-mini"} for q in qs]
            print(f"{intent:20s} {style[:28]:28s} {len(qs)}", flush=True)
            time.sleep(2)
    # the keyword router's examples and the two older tuning sets (never part of the test set)
    from routing_eval import CASES as TUNE
    from routing_holdout import CASES as EARLY
    raw += [{"text": q, "label": k, "source": "router-examples"} for k, qs in router.EXAMPLES.items() for q in qs]
    raw += [{"text": q, "label": k, "source": "tuning-sets"} for q, k in TUNE + EARLY]

    seen, rows = set(), []
    for r in raw:                                   # exact duplicates
        key = re.sub(r"\W+", " ", r["text"].lower()).strip()
        if key not in seen:
            seen.add(key); rows.append(r)
    test_q = [q for q, _ in test_set()]
    emb = np.array(rag.embed([r["text"] for r in rows]))
    temb = np.array(rag.embed(test_q))
    sim = emb @ temb.T                              # cosine: embeddings are normalised
    keep = [r for r, s in zip(rows, sim.max(axis=1)) if s < 0.88]
    dropped = len(rows) - len(keep)

    train, val = [], []
    for label in LABELS:
        group = [r for r in keep if r["label"] == label]
        random.shuffle(group)
        cut = int(round(len(group) * 0.15))
        val += group[:cut]; train += group[cut:]
    random.shuffle(train); random.shuffle(val)
    DATA.mkdir(exist_ok=True)
    write_jsonl(DATA / "train.jsonl", train)
    write_jsonl(DATA / "val.jsonl", val)
    stats = {"generated": len(raw), "after_dedupe": len(rows), "dropped_too_close_to_test": dropped,
             "train": len(train), "val": len(val),
             "per_label_train": {l: sum(r["label"] == l for r in train) for l in LABELS}}
    (DATA / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
