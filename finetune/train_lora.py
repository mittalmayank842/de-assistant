"""Fine-tune a small LLM to route questions to tools: Qwen2.5-0.5B + LoRA (PEFT), plain PyTorch training loop.

Why LoRA: instead of updating all ~494M weights, it trains small low-rank matrices (rank r) added to the
attention projections, about 0.2% of the parameters, so it fits on a laptop GPU (Apple M1, 8 GB) and the
saved adapter is a few MB. A new classification head maps the model's last hidden state to the 6 tools.

Data: finetune/data/train.jsonl (train) and val.jsonl (picks the best epoch). The 120 held-out benchmark
questions are scored once, at the end. Everything is logged to MLflow (experiment "router-finetune").

  python finetune/train_lora.py                      # defaults below
  python finetune/train_lora.py --epochs 4 --r 16    # a different run, logged separately
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import HERE, LABEL2ID, LABELS, mlflow_setup, save_result, scores, splits, test_set


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--r", type=int, default=8, help="LoRA rank")
    ap.add_argument("--alpha", type=int, default=16, help="LoRA scaling (alpha / r)")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--targets", choices=["attn", "all"], default="attn",
                    help="attn: q/k/v/o projections; all: also the MLP (gate/up/down)")
    ap.add_argument("--skip-test", action="store_true", help="sweep runs: select on validation only")
    return ap.parse_args()


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")      # Apple GPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def batches(rows, tok, size, max_len, shuffle):
    def collate(items):
        enc = tok([r["text"] for r in items], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc["labels"] = torch.tensor([LABEL2ID[r["label"]] for r in items])
        return enc
    return DataLoader(rows, batch_size=size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, tok, texts, device, max_len, batch_size=16):
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        out += [LABELS[j] for j in model(**enc).logits.argmax(-1).tolist()]
    return out


@torch.no_grad()
def latency_ms(model, tok, texts, device, max_len):
    model.eval()
    times = []
    for q in texts:
        enc = tok([q], truncation=True, max_length=max_len, return_tensors="pt").to(device)
        t = time.perf_counter()
        model(**enc).logits.argmax(-1).item()
        times.append(time.perf_counter() - t)
    return round(statistics.median(times[3:]) * 1000, 1)


def main():
    a = get_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = pick_device()
    train, val, val_h = splits()
    test = test_set()

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID, dtype=torch.float32)
    base.config.pad_token_id = tok.pad_token_id
    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"] +
                      (["gate_proj", "up_proj", "down_proj"] if a.targets == "all" else []))
    model = get_peft_model(base, lora).to(device)       # SEQ_CLS also trains the new classification head
    trainable, total = model.get_nb_trainable_parameters()

    train_dl = batches(train, tok, a.batch_size, a.max_len, shuffle=True)
    steps = a.epochs * len(train_dl)
    warmup = max(1, int(0.1 * steps))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    # linear warm-up for the first 10% of steps, then linear decay to 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / max(1, steps - warmup))))

    mlflow = mlflow_setup()
    run_name = f"qwen2.5-0.5b-lora-r{a.r}-{a.targets}-lr{a.lr:g}-e{a.epochs}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({**vars(a), "device": str(device), "trainable_params": trainable, "total_params": total,
                           "trainable_pct": round(100 * trainable / total, 3), "train_size": len(train)})
        print(f"{run_name}: training {trainable:,} of {total:,} parameters ({100 * trainable / total:.2f}%) on {device}")
        best_val, best_epoch, best_state, step, t0 = (-1.0, -1.0), 0, None, 0, time.perf_counter()
        for epoch in range(1, a.epochs + 1):
            model.train()
            for batch in train_dl:
                batch = {k: v.to(device) for k, v in batch.items()}
                loss = model(**batch).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                if step % 10 == 0:
                    mlflow.log_metric("train_loss", loss.item(), step=step)
                    print(f"  epoch {epoch} step {step}/{steps} loss {loss.item():.4f}", flush=True)
            val_acc = scores([r["label"] for r in val], predict(model, tok, [r["text"] for r in val], device, a.max_len))["accuracy"]
            hval_acc = scores([r["label"] for r in val_h], predict(model, tok, [r["text"] for r in val_h], device, a.max_len))["accuracy"]
            mlflow.log_metrics({"val_accuracy": val_acc, "human_val_accuracy": hval_acc}, step=epoch)
            print(f"  epoch {epoch}: val (LLM-written) {val_acc:.1%}   val (human-written, selects) {hval_acc:.1%}", flush=True)
            if (hval_acc, val_acc) > best_val:
                best_val, best_epoch = (hval_acc, val_acc), epoch
                best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
        train_minutes = round((time.perf_counter() - t0) / 60, 1)

        set_peft_model_state_dict(model, best_state)    # keep the epoch with the best validation accuracy
        out_dir = HERE / "artifacts" / run_name
        model.save_pretrained(out_dir)                  # the LoRA adapter + classification head, a few MB
        tok.save_pretrained(out_dir)

        mlflow.log_metrics({"best_human_val_accuracy": best_val[0], "best_val_accuracy": best_val[1], "best_epoch": best_epoch,
                            "train_minutes": train_minutes})
        if a.skip_test:
            save_result(run_name, {"stage": "sweep (selected on validation only; test not scored)", "train_size": len(train),
                                   "best_epoch": best_epoch, "best_human_val_accuracy": best_val[0],
                                   "best_val_accuracy": best_val[1], "train_minutes": train_minutes,
                                   "trainable_params": trainable, "trainable_pct": round(100 * trainable / total, 3),
                                   "adapter": str(out_dir.relative_to(HERE.parent))})
            print(f"{run_name}: best epoch {best_epoch}, human val {best_val[0]:.1%}, LLM val {best_val[1]:.1%}, {train_minutes} min")
            return
        texts, labels = [q for q, _ in test], [y for _, y in test]
        preds = predict(model, tok, texts, device, a.max_len)
        test_s = scores(labels, preds)
        lat_dev = latency_ms(model, tok, texts[:40], device, a.max_len)
        lat_cpu = latency_ms(model.to("cpu"), tok, texts[:40], torch.device("cpu"), a.max_len)
        mlflow.log_metrics({"test_accuracy": test_s["accuracy"], "test_macro_f1": test_s["macro_f1"],
                            f"latency_ms_p50_{device.type}": lat_dev, "latency_ms_p50_cpu": lat_cpu})
        mlflow.log_dict(test_s, "test_scores.json")
        mlflow.log_artifacts(str(out_dir), artifact_path="adapter")

    result = {"model": f"{a.model} + LoRA (r={a.r}, alpha={a.alpha}, q/k/v/o projections) + classification head",
              "trainable_params": trainable, "total_params": total, "trainable_pct": round(100 * trainable / total, 3),
              "train_size": len(train), "epochs": a.epochs, "best_epoch": best_epoch,
              "best_human_val_accuracy": best_val[0], "best_val_accuracy": best_val[1],
              "train_minutes": train_minutes, "device": str(device), "test": test_s,
              f"latency_ms_p50_{device.type}": lat_dev, "latency_ms_p50_cpu": lat_cpu,
              "adapter": str(out_dir.relative_to(HERE.parent)),
              "misses": [{"q": q, "want": y, "got": p} for q, y, p in zip(texts, labels, preds) if y != p]}
    save_result(run_name, result)
    print(json.dumps({k: v for k, v in result.items() if k != "misses"} | {"misses": len(result["misses"])}, indent=1))


if __name__ == "__main__":
    main()
