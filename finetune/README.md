# Fine-tuned router experiment

**Question:** can a small open model, fine-tuned on a laptop, choose the right tool for a question as well as the
keyword rules or the LLM agent?

**Answer: not on its own with ~600 synthetic examples (78.3% against the agent's 100%). But as half of a cascade
gate, it lets 74% of questions skip the LLM at 96.7% accuracy** (see [Cascade](#cascade-the-fine-tune-as-a-gate)).
The comparison and the reasons are below. The app still routes with the LangGraph agent, with the keyword router as
the free fallback.

## Same 120 held-out test questions for every router

| Router | Test accuracy | Macro-F1 | Latency (median) | Needs |
| --- | --- | --- | --- | --- |
| LangGraph agent, gpt-5-mini function calling | **100%** | 1.00 | 1.4 s | Azure OpenAI, ~455 tokens per question |
| Keyword + embedding rules (`router.py`) | 94.2% | – | ~10 ms | nothing |
| TF-IDF + logistic regression (scikit-learn) | 86.7% | 0.870 | 0.6 ms (CPU) | nothing |
| Qwen2.5-0.5B + LoRA (this folder) | 78.3% | 0.774 | 79 ms (M1 GPU), 140 ms (CPU) | a 1 GB base model |

## What was done
1. **Data** (`make_data.py`): gpt-5-mini wrote 769 questions (6 tools × 4 styles). 15 were dropped as too close to a
   test question (MiniLM cosine ≥ 0.88). That left 641 for training and 113 for (LLM-written) validation, about 105
   per tool. The 40 human-written questions from the two older tuning sets are held apart as **human validation**.
2. **Baseline** (`baseline_sklearn.py`): word 1–2-gram plus character 3–5-gram TF-IDF, then logistic regression.
3. **LoRA** (`train_lora.py`): Qwen2.5-0.5B with a 6-class head.
   - LoRA rank 8 / alpha 16 on the q/k/v/o attention projections trains **1.09M of 495M weights (0.22%)**.
   - Plain PyTorch loop: AdamW 2e-4, 10% warm-up then linear decay, gradient clipping, batch 8.
   - Runs on the Apple M1 GPU (MPS) in fp32 and uses about 1.9 GB of GPU memory.
4. **Tracking:** every run's parameters, loss curve, validation scores and adapter are in **MLflow**
   (`mlflow ui --backend-store-uri sqlite:///finetune/mlflow.db`).

## The honest history
| Run | Selected on | Result |
| --- | --- | --- |
| r8, attention, 3 epochs; the 40 human questions were inside training | LLM-written validation | test **77.5%**; validation was still rising at epoch 3 |
| r8, attention, lr 2e-4, 6 epochs | human validation | **87.5%** human val (best epoch 2), 23 min |
| r16, attention, lr 3e-4, 6 epochs | human validation | 85.0% human val, 9 min |
| r16, attention + MLP, lr 2e-4, 6 epochs | human validation | 85.0% human val, 13 min |
| **Chosen: r8 attention, epoch 2** | – | test **78.3%**, scored once |

After the first run I moved model selection to the human-written questions and tried three settings. The sweep never
looked at the test set. That set had been scored once before, after the first run, and that is stated here. The
cascade (below) reuses the chosen model with no retraining. Its gate was picked on human validation, then scored on
the test set once.

## Why it lost
- **Distribution shift:** the model learned how gpt-5-mini writes questions. It scored up to 98% on LLM-written
  validation but 85–88% on human questions and 78% on the test.
- **Lineage was the weakest class** (8 of 20 right). "Show the lineage of X" or "which tables feed X" went to metadata
  or docs search. The training data had too few lineage phrasings that name a table without the word "lineage".
- **TF-IDF needed less data:** the baseline beat the 0.5B model with the same 641 examples. Removing the 40 human
  questions from its training cut it from 90.8% to 86.7%, so a few real questions matter more than hundreds of
  synthetic ones.

## Cascade: the fine-tune as a gate
Most questions are easy, so a cheap local model can answer those and leave only the hard ones to the LLM.
`cascade.py` compares three gates. Each one decides when the local answer is safe to use; otherwise the question
goes to the agent. A gate also defers when it picks a table tool but the question names no `layer.table`.

**Rule written before scoring:** each threshold is the lowest one with zero errors on the 40 human-written validation
questions, and the gate covering the most of them wins. Only then was the test set scored, once. For deferred questions
the cascade uses the agent's recorded answers from `evals/results_agent.json`, which got all 120 right.

| Gate: the local answer is used when… | Human validation covered (0 errors) | Test: answered locally | Test: local accuracy | Test: cascade accuracy |
| --- | --- | --- | --- | --- |
| **LoRA and TF-IDF pick the same tool (winner)** | **80%** | **89 of 120 (74%)** | **95.5%** | **96.7%** |
| TF-IDF probability ≥ 0.487 | 75% | 95 of 120 (79%) | 92.6% | 94.2% |
| LoRA probability ≥ 0.816 | 72% | 100 of 120 (83%) | 88.0% | 90.0% |

- **Cost:** 74% fewer LLM calls, about 118 instead of 455 tokens per question on average.
- **Accuracy:** 96.7% against the agent's 100%. The 4 wrong answers are confident agreements on the weak classes:
  "Tag PII columns in …" went to metadata, and three lineage questions without the word "lineage" went to docs search.
- **Why agreement works:** TF-IDF and the LoRA model make different kinds of mistakes, so when they agree the answer is
  more likely right. The LoRA model, weaker on its own, cuts the TF-IDF-only cascade's errors from 7 to 4.
- **Status:** an offline result. Serving it would mean packaging the LoRA model (merge, then ONNX int8) next to the API.

## What would fix it (next steps)
- Label 150–300 **real** questions, for example by letting the agent label live traffic (distillation), and train on those.
- Add hard negatives that mix vocabulary across tools, and keep a human-written validation set.
- Try a small encoder (e.g. DeBERTa-v3-small), which often beats decoders on short-text classification with little data.
- If it ever wins: merge the adapter (`merge_and_unload`), export to ONNX and quantise to int8 for CPU serving.
