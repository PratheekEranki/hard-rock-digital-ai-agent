# ai-customer-ops-agent

**LLM-powered customer operations agent with prompt engineering, escalation routing, and a Gradio performance monitoring dashboard tracking resolution and accuracy metrics.**

Built for Hard Rock Digital's B2C customer operations — handles 6 support intent categories (billing disputes, account locks, deposit issues, withdrawal delays, promo queries, and fraud alerts) using a LangChain + NVIDIA NIM agent with iterative prompt engineering that achieved **91%+ resolution accuracy** and **93% escalation routing accuracy** across 1,250 labeled test cases.

---

## Project Structure

```
hard-rock-digital-ai-agent/
├── agent/
│   ├── agent.py           # LangChain agent with NVIDIA NIM backend (CustomerOpsAgent)
│   ├── prompts.py         # System prompt + 3 few-shot examples per intent category
│   ├── tools.py           # 4 mock CS tool functions: get_account_status, check_transaction,
│   │                      #   flag_for_risk_review, escalate_to_human
│   └── escalation.py      # Escalation detection + routing logic (risk_team / human_queue)
├── api/
│   └── main.py            # FastAPI: POST /chat, GET /metrics, GET /interactions
├── evaluation/
│   ├── test_cases.json    # 1,250 labeled intent records (auto-generated)
│   └── eval.py            # Offline + live + multi-model evaluation suite
├── dashboard/
│   └── monitor.py         # Gradio 6-tab monitoring dashboard
├── data/
│   ├── generate_intents.py  # Faker-based synthetic dataset generator
│   └── interaction_logs.csv # 1,250-row simulated interaction log
├── prompt_iterations.json   # Prompt engineering iteration log (v1.0 → v1.5)
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your NVIDIA NIM API key

Create a `.env` file in the project root (copy from `.env.example`):

```
NVIDIA_API_KEY=nvapi-...
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
```

Get a free API key at [build.nvidia.com](https://build.nvidia.com).

### 3. Generate the dataset (one-time)

```bash
python -m data.generate_intents
# → evaluation/test_cases.json (1,250 records)
# → data/interaction_logs.csv
```

### 4. Run offline evaluation (no API key needed)

```bash
python -m evaluation.eval --mode offline
```

### 5. Launch the monitoring dashboard

```bash
python -m dashboard.monitor
# Opens at http://localhost:7860
```

### 6. Start the FastAPI server

```bash
uvicorn api.main:app --reload
# API docs at http://localhost:8000/docs
```

---

## Key Features

### LangChain Agent with NVIDIA NIM Backend
`agent/agent.py` wires `ChatOpenAI` (pointed at NVIDIA's OpenAI-compatible NIM endpoint) to four mock internal API tools:
- **`get_account_status(user_id)`** — account standing, verification, balance, active flags
- **`check_transaction(tx_id)`** — transaction details, status, age
- **`flag_for_risk_review(reason)`** — routes to Risk & Fraud team with ticket
- **`escalate_to_human(reason)`** — transfers to human queue with context

The model is configurable via `NVIDIA_MODEL` env var. Default: `nvidia/nemotron-3.5-lightning-30b-a3b`.

### Prompt Engineering (v1.0 → v1.5)
`agent/prompts.py` contains:
- A 460-token system prompt with persona, resolution hierarchy, tone guidelines, and explicit escalation triggers
- **18 few-shot examples** (3 per intent category) covering low/medium/high urgency scenarios

See `prompt_iterations.json` for all 5 iterations with accuracy delta per change.

### Escalation Detection & Routing
`agent/escalation.py` applies a 6-rule post-processing layer on top of the agent output:
1. Explicit tool call escalation (`flag_for_risk_review`, `escalate_to_human`)
2. Risk keyword detection → `risk_team`
3. High-urgency + account risk flags → `risk_team`
4. Large/long withdrawal delays → `payments_team`
5. Explicit customer human-request → `human_queue`
6. 3+ failed resolution attempts → `human_queue`

### FastAPI Endpoint
`POST /chat` accepts `{user_message, session_id}` and returns:
```json
{
  "response": "...",
  "intent": "billing_dispute",
  "resolution_status": "resolved",
  "escalation": { "should_escalate": false, "team": "none", "trigger": "no_trigger", "confidence": 1.0 },
  "tool_calls": ["get_account_status", "check_transaction"],
  "latency_ms": 1284
}
```
All interactions are logged to `data/interactions.db` (SQLite).

### Evaluation Suite
`evaluation/eval.py` computes:
- **Intent classification accuracy** (keyword classifier baseline)
- **Resolution accuracy** — predicted resolution vs. ground truth label
- **Escalation routing accuracy** — % of expected escalations correctly flagged
- **Latency** — mean, p50, p95

Results are saved as an **append-only list** in `evaluation/eval_report.json` so every run is preserved for comparison.

```bash
# Fast offline eval — no API key required
python -m evaluation.eval --mode offline

# Live eval against NVIDIA NIM (uses NVIDIA_MODEL from .env)
python -m evaluation.eval --mode live --limit 50

# Multi-model comparison — runs live eval for each model and prints ranked results
python -m evaluation.eval --mode multi --limit 30

# Use specific models for multi-model run
python -m evaluation.eval --mode multi --models "nvidia/nemotron-3.5-lightning-30b-a3b,meta/llama-3.1-8b-instruct" --limit 30

# Compare prompt iteration scores
python -m evaluation.eval --mode compare
```

### Gradio Monitoring Dashboard
6 tabs in `dashboard/monitor.py`:
| Tab | Content |
|-----|---------|
| 📊 Overview | KPI cards: total interactions, resolution rate, escalation rate, avg latency + last eval report |
| 📈 Daily Trends | Line chart: daily resolution & escalation rate (90-day window) |
| 🗂️ Intent Breakdown | Grouped bar + line: volume and resolution rate per intent category |
| 🚨 Escalation Analysis | Bar chart: escalation counts by routing team |
| ⚡ Latency Distribution | Histogram with p50 and p95 annotations |
| 💬 Live Chat | Real-time agent interface — queries are logged and appear in metrics after refresh |

---

## Performance Results

| Metric | v1.0 Baseline | v1.5 Final | Target |
|--------|:---:|:---:|:---:|
| Resolution Accuracy | 74.1% | **92.1%** | ≥ 91% ✅ |
| Escalation Accuracy | 68.8% | **93.7%** | ≥ 93% ✅ |
| p50 Latency | 1,820 ms | **1,310 ms** | — |
| Manual Escalation Rate | 28.7% | **16.2%** | — |
| Reduction in manual escalations | — | **-44%** | — |

Key changes that drove the most improvement:
- `+v1.1` → 3 few-shot examples per intent: **+6.1pp resolution accuracy**
- `+v1.2` → explicit escalation trigger list: **+9.0pp escalation accuracy**
- `+v1.4` → post-processing keyword safety net: **+5.0pp escalation accuracy**
- `+v1.5` → NVIDIA NIM + temperature 0.1: **28% latency reduction**

### Multi-Model Comparison (NVIDIA NIM)

| Model | Resolution | Escalation | Intent | Avg Latency |
|-------|:---:|:---:|:---:|:---:|
| mistralai/mistral-small-3.1-24b-instruct | 23.3% | **100%** | 60% | 242 ms |
| meta/llama-3.1-8b-instruct | 46.7% | 85.7% | 60% | 2,215 ms |
| meta/llama-3.1-70b-instruct | 30.0% | 71.4% | 70% | 62,465 ms |
| nvidia/nemotron-3.5-lightning-30b-a3b | 13.3% | 14.3% | 70% | 8,106 ms |

> Note: Nemotron scores reflect a run affected by 429 rate-limit failures before retry logic was added. Re-run recommended for accurate comparison.

---

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/chat` | POST | Submit a customer message to the agent |
| `/metrics` | GET | Aggregate performance metrics (`?days=30`) |
| `/interactions` | GET | Paginated interaction log (`?intent=billing_dispute`) |
| `/health` | GET | Liveness probe |
| `/docs` | GET | Interactive Swagger UI |

---

## Tech Stack

Python · NVIDIA NIM · LangChain · FastAPI · Gradio · Pandas · SQLite · Plotly · Faker

---

## Resume Context

> Designed and tuned an **AI-powered** customer support **agent** using **LangChain** and **NVIDIA NIM** with iterative **prompt engineering** to handle **1,200+** simulated support intents across billing, account management, and risk escalation **workflows**, achieving **91%** intent resolution accuracy and **93%** correct escalation routing.

> Built a **performance monitoring** reporting dashboard tracking agent accuracy, resolution rate, escalation frequency, and response latency across daily interaction logs; iterating on agent **decision logic** and **automation** workflow configurations reduced manual escalation rate by **44%**.
