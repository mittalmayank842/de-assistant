"""Score one saved LoRA adapter on the 120 held-out test questions, once.

  python finetune/evaluate.py finetune/artifacts/<run-name>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import HERE, LABEL2ID, LABELS, mlflow_setup, save_result, scores, test_set
from train_lora import latency_ms, pick_device, predict


def main(adapter_dir: str, base: str = "Qwen/Qwen2.5-0.5B", max_len: int = 64):
    path = Path(adapter_dir).resolve()
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID, dtype=torch.float32)
    model.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(model, path).to(device)
    test = test_set()
    texts, labels = [q for q, _ in test], [y for _, y in test]
    preds = predict(model, tok, texts, device, max_len)
    s = scores(labels, preds)
    lat_dev = latency_ms(model, tok, texts[:40], device, max_len)
    lat_cpu = latency_ms(model.to("cpu"), tok, texts[:40], torch.device("cpu"), max_len)
    name = path.name
    result = json.loads((HERE.parent / "evals" / "results_finetune.json").read_text()).get(name, {})
    result.update({"stage": "selected on validation, then scored on test once", "test": s,
                   f"latency_ms_p50_{device.type}": lat_dev, "latency_ms_p50_cpu": lat_cpu,
                   "misses": [{"q": q, "want": y, "got": p} for q, y, p in zip(texts, labels, preds) if y != p]})
    save_result(name, result)
    mlflow = mlflow_setup()
    with mlflow.start_run(run_name=f"{name}-test"):
        mlflow.log_metrics({"test_accuracy": s["accuracy"], "test_macro_f1": s["macro_f1"],
                            f"latency_ms_p50_{device.type}": lat_dev, "latency_ms_p50_cpu": lat_cpu})
        mlflow.log_dict(s, "test_scores.json")
    print(f"{name}: test {s['accuracy']:.1%}  macro-F1 {s['macro_f1']:.3f}  {device.type} {lat_dev} ms  cpu {lat_cpu} ms")


if __name__ == "__main__":
    main(sys.argv[1])
