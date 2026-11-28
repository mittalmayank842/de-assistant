"""Classical-ML baseline for the router: TF-IDF features + logistic regression (scikit-learn).

Word 1-2-grams catch phrases like "row count"; character 3-5-grams catch typos and table names.
Trained on finetune/data/train.jsonl, checked on val.jsonl, scored once on the 120 held-out test questions.
Logged to MLflow (experiment "router-finetune").

  python finetune/baseline_sklearn.py
"""
from __future__ import annotations

import statistics
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from common import mlflow_setup, save_result, scores, splits, test_set


PARAMS = {"word_ngrams": (1, 2), "char_ngrams": (3, 5), "C": 10.0, "class_weight": "balanced"}


def make_model(params: dict = PARAMS) -> Pipeline:
    return Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=params["word_ngrams"], sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=params["char_ngrams"], sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(C=params["C"], max_iter=3000, class_weight=params["class_weight"])),
    ])


def main():
    train, val, val_h = splits()
    test = test_set()
    params = PARAMS
    model = make_model(params)
    mlflow = mlflow_setup()
    with mlflow.start_run(run_name="tfidf-logreg"):
        t = time.perf_counter()
        model.fit([r["text"] for r in train], [r["label"] for r in train])
        fit_s = time.perf_counter() - t
        val_s = scores([r["label"] for r in val], model.predict([r["text"] for r in val]).tolist())
        hval_s = scores([r["label"] for r in val_h], model.predict([r["text"] for r in val_h]).tolist())
        lat = []
        preds = []
        for q, _ in test:
            t = time.perf_counter(); preds.append(model.predict([q])[0]); lat.append(time.perf_counter() - t)
        test_s = scores([y for _, y in test], preds)
        mlflow.log_params({k: str(v) for k, v in params.items()} | {"train_size": len(train)})
        mlflow.log_metrics({"val_accuracy": val_s["accuracy"], "human_val_accuracy": hval_s["accuracy"], "test_accuracy": test_s["accuracy"],
                            "test_macro_f1": test_s["macro_f1"], "fit_seconds": round(fit_s, 2),
                            "latency_ms_p50": round(statistics.median(lat) * 1000, 2)})
        mlflow.log_dict(test_s, "test_scores.json")
    result = {"model": "TF-IDF (word 1-2 + char 3-5 grams) + logistic regression", "train_size": len(train),
              "val_accuracy": val_s["accuracy"], "human_val_accuracy": hval_s["accuracy"], "test": test_s, "latency_ms_p50_cpu": round(statistics.median(lat) * 1000, 2),
              "misses": [{"q": q, "want": y, "got": p} for (q, y), p in zip(test, preds) if y != p]}
    save_result("tfidf_logreg", result)
    print(f"tfidf+logreg  val {val_s['accuracy']:.1%}  human val {hval_s['accuracy']:.1%}  test {test_s['accuracy']:.1%}  macro-F1 {test_s['macro_f1']:.3f}"
          f"  p50 {result['latency_ms_p50_cpu']} ms")


if __name__ == "__main__":
    main()
