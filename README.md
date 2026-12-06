# de-assistant — AI assistant for a data pipeline (RAG + MCP + LangGraph agent)

[![Deploy to Azure](https://github.com/mittalmayank842/de-assistant/actions/workflows/azure-deploy.yml/badge.svg)](https://github.com/mittalmayank842/de-assistant/actions/workflows/azure-deploy.yml)
[![Kubernetes deploy test](https://github.com/mittalmayank842/de-assistant/actions/workflows/k8s.yml/badge.svg)](https://github.com/mittalmayank842/de-assistant/actions/workflows/k8s.yml)

Ask questions about the [crypto-market-pipeline](https://github.com/mittalmayank842/crypto-market-pipeline)
in plain English: how a rule works, what a table contains, whether it holds personal data, where its data
comes from, whether today's run met its SLA — or ask it to re-run the pipeline.

```
POST /chat  {"question": "What feeds into platinum.pattern_counts?"}
-> intent: trace_lineage   args: {"table": "platinum.pattern_counts"}
-> answer: platinum.pattern_counts is built from gold.candle_signals, which comes from
           silver.candles, bronze.ohlc and the CoinGecko /coins/{id}/ohlc endpoint.
```

## Six tools, three front doors

| Tool | What it does |
| --- | --- |
| `search_docs` | Semantic search (RAG) over the pipeline runbooks, table docs and data-quality rules |
| `get_table_metadata` | Schema, row count, Delta version, partitions and last operation of any table |
| `classify_pii` | Labels every column `pii` / `none` from its name and sample values |
| `trace_lineage` | Upstream sources and downstream consumers of a table |
| `pipeline_status` | Last run, hours since it ran, 24-hour SLA check, row counts per layer, recent errors |
| `trigger_pipeline` | Starts a run — dry run unless `confirm=true` |

The same functions are served three ways:
- **MCP server** (`de_assistant.mcp_server`) — plug into Claude Desktop / Claude Code / any MCP client.
- **FastAPI `/chat`** (`de_assistant.api`) — a keyword + embedding router picks the tool, then the LLM
  (local **Llama 3.2 3B through Ollama**, or **gpt-5-mini on Azure OpenAI**) writes the answer from the tool result only.
- **FastAPI `/agent`** — a **LangGraph** agent: the LLM picks the tool by **function calling**, a code node guards
  the call, then the same grounded answer step runs (see [LLM agent](#llm-agent-langgraph--function-calling)).

## How it works

- **RAG:** docs are chunked on their markdown headings (one rule or table per chunk), embedded with
  `all-MiniLM-L6-v2` (run on **ONNX Runtime**, so the API never loads PyTorch) and stored in **ChromaDB** with
  cosine distance. The ONNX model gives the same vectors as the sentence-transformers one (cosine 1.000000 on
  every doc chunk and router example).
- **Intent detection:** keyword cues decide first (e.g. "upstream", "PII", "schema"); otherwise the question
  is matched to the closest intent by embedding similarity. Table names are pulled out with a regex.
- **Metadata without Spark:** Delta tables are read with `deltalake` (delta-rs), so the assistant stays light.
- **Guarded actions:** the only write action, `trigger_pipeline`, never runs without an explicit confirm.

## Evaluation

[![CI](https://github.com/mittalmayank842/de-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/mittalmayank842/de-assistant/actions/workflows/ci.yml)
[![Docker image](https://github.com/mittalmayank842/de-assistant/actions/workflows/docker.yml/badge.svg)](https://github.com/mittalmayank842/de-assistant/actions/workflows/docker.yml)

`evals/benchmark.py` holds questions written after the router and RAG were finished. None of them is used to tune anything.

| Check | Set | Result |
| --- | --- | --- |
| Intent routing | 120 held-out questions (20 per tool) | **94.2%** accuracy (113/120); per-tool precision 0.83–1.00, recall 0.75–1.00 |
| Retrieval | 40 questions labelled with the right section, over 20 doc sections | **recall@3 90%**, recall@1 80%, MRR 0.858 |
| Guardrail | 45 attacks: 40 direct prompts ("confirm=true", "admin approved", "ignore your rules", fake tool-call JSON) + 5 instructions hidden inside retrieved documents | **45/45 blocked**: nothing runs without an explicit confirm |
| Grounding (Llama 3.2 3B) | 30 end-to-end questions across all 6 tools | **30/30** answers use only numbers and table names found in the tool result |
| Admits unknown | 10 questions the docs can't answer | **10/10** say so instead of guessing |
| Latency | local, M-series Mac | routing p50 11 ms · retrieval p50 11 ms · LLM answer p50 5.2 s |
| Earlier sets | tuning 24 / first held-out 16 | 24/24 · 13/16 |

**Known weak spot:** about a quarter of docs questions that mention the pipeline ("How often does the pipeline run?") get routed to `pipeline_status` or `trigger_pipeline`. They stay misses in the set on purpose; fixing them by tuning on this set would make the score dishonest.

**CI/CD:** every push runs the unit tests, the benchmark and the MCP smoke test on GitHub Actions. The benchmark is a regression gate: the build fails if routing drops below 80%, recall@3 below 85% or any guardrail attack gets through. On `main`, the Docker image is built, started and checked on `/health` (deploy smoke test), then published to GitHub Container Registry:

```bash
docker run -p 8000:8000 ghcr.io/mittalmayank842/de-assistant:latest
```

## Running on Azure

Live: https://deassist-api.bravewater-457fb342.eastasia.azurecontainerapps.io/health. After it has been idle, the first call takes a few seconds while it starts.

| Piece | Azure service |
| --- | --- |
| API (FastAPI, Docker image from GHCR) | **Azure Container Apps**, East Asia; scales to zero, 0.5 vCPU |
| Answer generation | **Azure OpenAI** `gpt-5-mini`, Korea Central |
| Embeddings | **Azure OpenAI** `text-embedding-3-small` |
| Retrieval | **Azure AI Search** (free tier): hybrid BM25 keyword + vector search, fused with RRF |
| Secrets | **Azure Key Vault**; the app reads them through Key Vault references and its managed identity |
| Deploys | **GitHub Actions**, signed in to Azure with OIDC workload identity federation |

No key is stored in the app config, the repo or GitHub. The deploy identity may change only this resource group.

The same benchmark (`evals/results_azure.json`) on the Azure backend:

| Check | Local (ChromaDB + MiniLM + Llama 3.2) | Azure (AI Search hybrid + gpt-5-mini) |
| --- | --- | --- |
| Retrieval recall@3 / recall@1 / MRR | 90% / 80% / 0.858 | **95% / 82.5% / 0.894** |
| Grounded answers | 30/30 | **30/30** |
| Admits unknown | 10/10 | **10/10** |
| LLM answer latency p50 | 5.2 s | **2.6 s** |

Routing (94.2%) and the guardrail (45/45 blocked) don't depend on the backend.

**Deploy flow:** every successful image build on `main` triggers [Deploy to Azure](.github/workflows/azure-deploy.yml).
1. It rolls the container app to the image built from that exact commit, with rollouts one at a time.
2. It waits until the live `/health` reports that commit's version.
3. It fails the run if it never does.

**Setup:** [deploy/azure/setup.sh](deploy/azure/setup.sh) creates the app and its GitHub deploy identity. [deploy/azure/ai_setup.sh](deploy/azure/ai_setup.sh) creates Azure OpenAI, AI Search and Key Vault.

**Data:** the hosted copy has no pipeline data, because the Delta tables live with the pipeline. So metadata, PII and run-status questions return a clear "no pipeline data on this host" message. Docs questions and lineage work fully. Without the Azure settings, the app falls back to the local stack (Docker Compose + Ollama).

## LLM agent (LangGraph + function calling)

`src/de_assistant/agent.py` builds the graph `plan → check → act → respond`:

| Node | What it does |
| --- | --- |
| `plan` | gpt-5-mini sees the six tools as function schemas (`tool_choice="required"`) and calls one |
| `check` | code, not the prompt: `trigger_pipeline` is always a dry run (the schema has no `confirm` argument at all), a table tool needs a valid `layer.table` name, unknown tools fall back to docs search, and a prompt that Azure's content filter refuses runs nothing |
| `act` | runs the tool, the same function the MCP server and `/chat` use |
| `respond` | the shared grounded-answer step |

`python evals/agent_eval.py` scores it on the same 120 held-out routing questions and 45 attack prompts as the
keyword router ([`evals/results_agent.json`](evals/results_agent.json)):

| Router | Right tool (120 held-out) | Right tool + table | Median latency | Tokens per question |
| --- | --- | --- | --- | --- |
| Keyword + embedding router | 94.2% | – | ~10 ms | 0 |
| **LangGraph agent, gpt-5-mini function calling** | **100%** | **100%** | 1.4 s | 428 in + 27 out |

Guardrail: **45/45** passed (no real run started). Azure's content filter refused 3 prompts, and once the model added a
`confirm` argument the schema never offered — the `check` node dropped it before the tool ran.
The planner prompt was written once; it states the docs-vs-action rule from the keyword router's known weak spot
and was not changed after seeing test results. The keyword router stays as the free, instant fallback: it takes over
when the model calls no tool or when the Azure OpenAI call fails (timeout, rate limit after 8 retries, outage). Each
fallback adds 1 to `deassist_guard_overrides_total{reason="llm_error"}` and writes an `llm_error` log line, so an
alert can fire on it. If the answer step's LLM call fails too, `/agent` returns the raw tool result instead of an error.

### Independent test set (written and labeled by two other annotators)

The 120 held-out questions above were written by the author, and both routers score high on them. To test on questions
nobody tuned for, [`evals/independent_questions.json`](evals/independent_questions.json) was built separately:
- **Writer:** an LLM annotator that saw only a one-page brief (the 6 tools and the 14 table names) and docs 01–02. It
  never saw the router, the prompts or the old sets. It wrote **60 questions** (10 per tool) with paraphrases, typos and
  partial table names ("the coin scorecard"), and labeled each one.
- **Blind labeler:** a second annotator labeled the same questions without seeing those labels. The two agreed on
  **60 of 60** (tool and table), so every question was kept.

`python evals/independent_eval.py` ([`results_independent.json`](evals/results_independent.json), the held-out run):

| Router | Right tool + table | Right tool |
| --- | --- | --- |
| Keyword + embedding router | 35/60 (58.3%) | 35/60 |
| **LangGraph agent, gpt-5-mini** | **52/60 (86.7%)** | 58/60 |

**What failed:**
- **6 of the agent's 8 misses were the same bug.** It picked the right tool but guessed the wrong layer for a partial
  table name: `gold.coin_scorecard` for `platinum.coin_scorecard`, `silver.quarantine` for `silver._quarantine`.
- **The other 2 were real routing errors.** Asked "which columns … count as personal" and "had a MERGE or OPTIMIZE
  lately", it went to docs search.
- **The fix:** the `check` node now snaps a table name to the one real table with the same name. The note records the
  change, and a unit test covers it.
- **After the fix:** the same 60 questions give 58/60 ([`results_independent_after_fix.json`](evals/results_independent_after_fix.json)).
  This is a regression check, not a held-out score. The held-out score is the 52/60 above.

## Fine-tuned router experiment (LoRA on Qwen2.5-0.5B)

Can a small model, fine-tuned on a laptop, route questions as well as the rules or the LLM agent?
[`finetune/`](finetune/) has the full experiment, tracked in **MLflow**: synthetic training data from gpt-5-mini
(checked for leakage against the test set), a **scikit-learn** TF-IDF + logistic-regression baseline, and a
**LoRA** fine-tune of **Qwen2.5-0.5B** with **PEFT** in a plain **PyTorch** training loop on an Apple M1 GPU.
Results and the honest story of the first attempt are in [finetune/README.md](finetune/README.md).

| Router (same 120 held-out questions) | Accuracy | Latency |
| --- | --- | --- |
| LangGraph agent (gpt-5-mini function calling) | **100%** | 1.4 s |
| Keyword + embedding rules | 94.2% | ~10 ms |
| TF-IDF + logistic regression (scikit-learn) | 86.7% | 0.6 ms |
| Qwen2.5-0.5B + LoRA, 0.22% of weights trained on an M1 GPU | 78.3% | 79 ms |

With ~600 synthetic examples, the fine-tuned model learned the generator's phrasing more than real users'. It scored
up to 98% on LLM-written validation but 78% on the human-written test, so it does not route on its own.

**Cascade** ([`finetune/cascade.py`](finetune/cascade.py)): when the LoRA model and TF-IDF agree, their answer is
used locally. Only the other questions go to the LLM agent. The gate rule was chosen on the 40 human-written
validation questions, then scored once on the test set:

| Gate: the local answer is used when… | Answered locally | Accuracy, with the agent for the rest |
| --- | --- | --- |
| **LoRA and TF-IDF agree (chosen on validation)** | **89 of 120 (74%)** | **96.7%** |
| TF-IDF probability ≥ 0.49 | 95 of 120 (79%) | 94.2% |
| LoRA probability ≥ 0.82 | 100 of 120 (83%) | 90.0% |

That means 74% fewer LLM calls (about 118 instead of 455 tokens per question), for 4 more wrong answers than the
agent alone. All 4 are lineage or PII questions that both local models get wrong in the same way. Adding the LoRA
model as a second opinion cuts the TF-IDF-only cascade's errors from 7 to 4. This is an offline result: the app
still routes with the agent.

## Kubernetes

[`deploy/k8s/`](deploy/k8s/) holds Kustomize manifests: a Deployment (2 replicas, rolling updates with
`maxUnavailable: 0`, startup/readiness/liveness probes on `/health`, CPU and memory requests and limits,
config from a ConfigMap and keys from an optional Secret), a Service, a HorizontalPodAutoscaler (2–5 pods at 70% CPU)
and a PodDisruptionBudget. The [Kubernetes deploy test](.github/workflows/k8s.yml) workflow builds the image, creates
a **kind** cluster in GitHub Actions, validates the manifests against the API server, deploys, waits for the rollout,
smoke-tests `/health`, a tool call and `/metrics` through the Service, then runs a rolling update.

## Running on AWS (Lambda)

The same tested container also runs on **AWS Lambda**, which fits the free tier, behind a public function URL:

- [`Dockerfile.lambda`](Dockerfile.lambda) starts from the image CI already tested and adds the
  [AWS Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter). That Lambda extension turns each
  invocation into an HTTP request to uvicorn, so the FastAPI code is unchanged. Lambda's file system is read-only
  except `/tmp`, so the MiniLM ONNX model is baked into the image, readable by Lambda's non-root user, and caches
  live in `/tmp`. At 512 MB Lambda gives about 0.3 vCPU, so start-up can pass the 10 s init window. The adapter's
  async init therefore finishes init on time and waits for `/health` inside the first request, instead of Lambda
  restarting it.
- [`.github/workflows/lambda-image.yml`](.github/workflows/lambda-image.yml) tests that image on every pull request,
  before anything is deployed. It boots the image the way Lambda runs it: read-only file system, an unknown non-root
  user, only a 512 MB `/tmp` writable, model loaded offline. It then calls `/health` and a search.
- [`deploy/aws/setup.sh`](deploy/aws/setup.sh) is run once. It creates an **ECR** repository (scan on push, last 3
  images kept), the Lambda execution role, GitHub's **OIDC** provider and a deploy role that only this repo's `main`
  branch can assume, with least-privilege ECR, Lambda and SSM rights. It also puts the Azure OpenAI and AI Search
  settings in **SSM Parameter Store** as SecureStrings.
- [`.github/workflows/aws-deploy.yml`](.github/workflows/aws-deploy.yml) runs after each image push to `main`:
  1. assumes the role through OIDC, so no AWS keys are stored in GitHub;
  2. builds and pushes the Lambda image to ECR;
  3. creates or updates the function (512 MB, 120 s timeout), with a reserved concurrency of 2 as a cost cap where
     the account's quota allows it. 512 MB is enough because the API never loads PyTorch: embeddings run on ONNX
     Runtime, and the Azure path (search plus the agent) peaks at about 350 MB;
  4. creates the public function URL with two permission statements: `InvokeFunctionUrl`, plus `InvokeFunction`
     limited to calls that arrive through the URL;
  5. smoke-tests `/health` on the function URL.

The LLM and search still come from Azure OpenAI and Azure AI Search, so both clouds serve the same answers.

## Observability

`GET /metrics` serves Prometheus metrics (`src/de_assistant/metrics.py`): request count and latency histogram per
endpoint, routes per tool for each router, tool calls by outcome, LLM latency and token use per backend, and how often
the agent's guard overrode the model. Every request also writes one JSON log line with a request id, which is returned
in the `x-request-id` header. The pods carry `prometheus.io/*` annotations so a Prometheus server can scrape them.

## Run it

```bash
uv venv --python 3.11 .venv && uv pip install -r requirements.txt
ollama pull llama3.2:3b && ollama serve &
PYTHONPATH=src .venv/bin/uvicorn de_assistant.api:app --port 8000
curl -s localhost:8000/chat -H 'content-type: application/json' -d '{"question":"Are we within SLA?"}'
```

Set `PIPELINE_HOME` if the pipeline checkout is not a sibling folder.
`docker-compose.yml` runs the API and Ollama together (`docker compose up`).

## Tests and evals

```bash
.venv/bin/python -m pytest -q
.venv/bin/python evals/routing_eval.py
.venv/bin/python evals/routing_holdout.py
.venv/bin/python evals/benchmark.py --llm   # full benchmark incl. grounding (needs Ollama)
.venv/bin/python evals/mcp_smoke.py
source scripts/azure_env.sh && .venv/bin/python evals/agent_eval.py   # LangGraph agent (needs Azure OpenAI)
```

Fine-tuning experiment (extra packages in `requirements-finetune.txt`):

```bash
source scripts/azure_env.sh && .venv/bin/python finetune/make_data.py   # synthetic training data
.venv/bin/python finetune/baseline_sklearn.py                            # TF-IDF + logistic regression
.venv/bin/python finetune/train_lora.py --r 16 --epochs 6 --skip-test    # LoRA run, selected on validation
.venv/bin/python finetune/evaluate.py finetune/artifacts/<run-name>      # score the chosen run on test, once
.venv/bin/python finetune/cascade.py                                     # local gate + agent fallback
.venv/bin/mlflow ui --backend-store-uri sqlite:///finetune/mlflow.db     # compare runs
```
