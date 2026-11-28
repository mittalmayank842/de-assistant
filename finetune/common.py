"""Shared pieces for the router fine-tuning experiments: labels, data files, the held-out test set, metrics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))

LABELS = ["search_docs", "get_table_metadata", "classify_pii", "trace_lineage", "pipeline_status", "trigger_pipeline"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
DATA = HERE / "data"
RESULTS = ROOT / "evals" / "results_finetune.json"


def test_set() -> list[tuple[str, str]]:
    """The 120 held-out benchmark questions (20 per tool). Never used for training or model selection."""
    from benchmark import ROUTING
    return [(q, label) for label, qs in ROUTING.items() for q in qs]


def human_val() -> list[dict]:
    """40 human-written questions from the two older router tuning sets. Not in the test set, so they pick
    the best epoch and settings; they look like real users, unlike the LLM-written training data."""
    from routing_eval import CASES as TUNE
    from routing_holdout import CASES as EARLY
    return [{"text": q, "label": k, "source": "tuning-sets"} for q, k in TUNE + EARLY]


def splits() -> tuple[list[dict], list[dict], list[dict]]:
    """train (LLM-written + router examples), synthetic validation, human validation."""
    train = [r for r in read_jsonl(DATA / "train.jsonl") if r.get("source") != "tuning-sets"]
    val = [r for r in read_jsonl(DATA / "val.jsonl") if r.get("source") != "tuning-sets"]
    return train, val, human_val()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def scores(y_true: list[str], y_pred: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0), 4),
            "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred":
                                 confusion_matrix(y_true, y_pred, labels=LABELS).tolist()}}


def save_result(name: str, result: dict) -> None:
    """Merge one model's result into evals/results_finetune.json."""
    allres = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    allres[name] = result
    RESULTS.write_text(json.dumps(allres, indent=2))


def mlflow_setup(experiment: str = "router-finetune"):
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{HERE / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=str(HERE / "mlartifacts"))
    mlflow.set_experiment(experiment)
    return mlflow
