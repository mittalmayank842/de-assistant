"""Cascade router: a cheap local model answers when it is confident, otherwise the LLM agent decides.

The fine-tuned model alone loses to the agent (78% vs 100%), but most questions are easy. If the local model
answers only when it is sure and hands the rest to the agent, we keep the agent's accuracy and skip most LLM calls.

Gates compared (each is a rule for "the local answer is safe to use"):
  lora   the LoRA model's softmax probability is at least a threshold
  tfidf  the TF-IDF + logistic-regression probability is at least a threshold
  agree  the LoRA model and TF-IDF pick the same tool (no threshold)
A gate also defers when it picks a table tool but the question names no layer.table.

Selection, fixed before the test set is touched: each threshold is the lowest one that makes zero errors on the
40 human-written validation questions, and the gate with the most validation coverage wins. Then the winner is
scored once on the 120 held-out test questions. For deferred questions the cascade uses the agent's recorded
answers from evals/results_agent.json (it got all 120 right, with the right table).

  python finetune/cascade.py
"""
from __future__ import annotations

import json

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from baseline_sklearn import make_model
from common import HERE, LABEL2ID, LABELS, ROOT, mlflow_setup, save_result, splits, test_set
from train_lora import pick_device

ADAPTER = HERE / "artifacts" / "qwen2.5-0.5b-lora-r8-attn-lr0.0002-e6"
TABLE_TOOLS = {"get_table_metadata", "classify_pii", "trace_lineage"}


@torch.no_grad()
def lora_probs(texts: list[str], device, max_len: int = 64, batch_size: int = 16) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(ADAPTER)
    model = AutoModelForSequenceClassification.from_pretrained(
        "Qwen/Qwen2.5-0.5B", num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID,
        dtype=torch.float32)
    model.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(model, ADAPTER).to(device).eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt").to(device)
        out.append(torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def has_table(q: str) -> bool:
    from de_assistant.router import TABLE_RX
    return bool(TABLE_RX.search(q.lower()))


def gate_rows(texts, p_lora, p_tfidf):
    """Per question: the local pick and each gate's confidence (None = the gate defers whatever the threshold)."""
    rows = []
    for q, pl, pt in zip(texts, p_lora, p_tfidf):
        lo, tf = LABELS[int(pl.argmax())], LABELS[int(pt.argmax())]
        ok_args = lambda tool: tool not in TABLE_TOOLS or has_table(q)  # noqa: E731
        rows.append({
            "lora": (lo, float(pl.max()) if ok_args(lo) else None),
            "tfidf": (tf, float(pt.max()) if ok_args(tf) else None),
            "agree": (lo, 1.0 if lo == tf and ok_args(lo) else None),
        })
    return rows


def pick_threshold(rows, labels, gate) -> float:
    """Lowest threshold with zero errors among the accepted validation questions."""
    wrong = [c for r, y in zip(rows, labels) for tool, c in [r[gate]] if c is not None and tool != y]
    return (max(wrong) + 1e-6) if wrong else min((r[gate][1] for r in rows if r[gate][1] is not None), default=1.0)


def apply(rows, labels, gate, tau, agent_ok):
    kept = [(r[gate][0], y) for r, y in zip(rows, labels) if r[gate][1] is not None and r[gate][1] >= tau]
    deferred = [ok for r, ok in zip(rows, agent_ok) if not (r[gate][1] is not None and r[gate][1] >= tau)]
    local_right = sum(t == y for t, y in kept)
    n = len(labels)
    return {"coverage": round(len(kept) / n, 4), "answered_locally": len(kept),
            "local_accuracy": round(local_right / len(kept), 4) if kept else None,
            "sent_to_agent": len(deferred), "cascade_accuracy": round((local_right + sum(deferred)) / n, 4)}


def main():
    _, _, human = splits()
    test = test_set()
    train, _, _ = splits()
    device = pick_device()

    hv_texts, hv_labels = [r["text"] for r in human], [r["label"] for r in human]
    te_texts, te_labels = [q for q, _ in test], [y for _, y in test]

    tfidf = make_model().fit([r["text"] for r in train], [r["label"] for r in train])
    order = [list(tfidf.classes_).index(name) for name in LABELS]            # columns in LABELS order
    pt_hv, pt_te = tfidf.predict_proba(hv_texts)[:, order], tfidf.predict_proba(te_texts)[:, order]
    pl = lora_probs(hv_texts + te_texts, device)
    pl_hv, pl_te = pl[:len(hv_texts)], pl[len(hv_texts):]

    # sanity: the stand-alone accuracies must match the earlier reported runs (86.7% and 78.3%)
    acc = lambda p, y: round(float(np.mean([LABELS[i] == t for i, t in zip(p.argmax(1), y)])), 4)  # noqa: E731
    print(f"stand-alone test accuracy: tfidf {acc(pt_te, te_labels):.1%}  lora {acc(pl_te, te_labels):.1%}")

    agent = json.loads((ROOT / "evals" / "results_agent.json").read_text())["routing"]
    agent_wrong = {m["q"] for m in agent["misses"]}
    agent_ok_te = [q not in agent_wrong for q in te_texts]

    hv_rows, te_rows = gate_rows(hv_texts, pl_hv, pt_hv), gate_rows(te_texts, pl_te, pt_te)
    gates = {}
    for g in ("lora", "tfidf", "agree"):
        tau = pick_threshold(hv_rows, hv_labels, g)
        val = apply(hv_rows, hv_labels, g, tau, [True] * len(hv_labels))
        gates[g] = {"threshold": round(tau, 6), "human_val": val}
        print(f"{g:6s} threshold {tau:.4f}  human-val coverage {val['coverage']:.0%}  "
              f"local accuracy {val['local_accuracy']}")
    winner = max(gates, key=lambda g: gates[g]["human_val"]["coverage"])
    for g in gates:   # every gate's test numbers are reported; only the winner was chosen, and on validation
        gates[g]["test"] = apply(te_rows, te_labels, g, gates[g]["threshold"], agent_ok_te)
    test_result = gates[winner]["test"]

    # latency and cost on the test set: local model for every question, plus the agent for deferred ones
    agent_s, tokens = agent["latency_s_p50"], agent["tokens_per_question"]
    local_ms = {"lora": 78.7, "tfidf": 0.64, "agree": 78.7 + 0.64}[winner]   # medians from results_finetune.json
    kept_frac = test_result["coverage"]
    mean_s = local_ms / 1000 + (1 - kept_frac) * agent_s
    tok_q = tokens["input"] + tokens["output"] if isinstance(tokens, dict) else tokens
    result = {
        "rule": "threshold = lowest with zero errors on the 40 human-validation questions; gate with most coverage wins; "
                "winner scored once on the 120 test questions; deferred questions use the agent's recorded answers",
        "gates_on_human_val": gates, "winner": winner,
        "test": test_result | {"llm_calls_saved_pct": round(kept_frac * 100, 1),
                               "mean_latency_s": round(mean_s, 3), "agent_only_latency_s_p50": agent_s,
                               "tokens_per_question": round((1 - kept_frac) * tok_q, 1),
                               "agent_only_tokens_per_question": tok_q},
        "misses": [{"q": q, "want": y, "got": r[winner][0]} for q, y, r in zip(te_texts, te_labels, te_rows)
                   if r[winner][1] is not None and r[winner][1] >= gates[winner]["threshold"] and r[winner][0] != y],
    }
    save_result("cascade", result)
    mlflow = mlflow_setup()
    with mlflow.start_run(run_name=f"cascade-{winner}"):
        mlflow.log_params({"winner": winner, "threshold": gates[winner]["threshold"]})
        mlflow.log_metrics({"test_coverage": kept_frac, "test_cascade_accuracy": test_result["cascade_accuracy"],
                            "test_local_accuracy": test_result["local_accuracy"] or 0.0})
        mlflow.log_dict(result, "cascade.json")
    print(json.dumps(result["test"], indent=1))
    print("winner:", winner, " misses:", result["misses"])


if __name__ == "__main__":
    main()
