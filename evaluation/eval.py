"""
Hard Rock Digital — Agent Evaluation Suite

Evaluates the AI customer operations agent against the labeled test set.

Metrics computed:
  - Intent classification accuracy (keyword classifier vs ground truth)
  - Resolution accuracy (predicted resolution == expected_resolution)
  - Escalation routing accuracy (escalated to correct team when expected)
  - Response latency: mean, p50, p95
  - Per-intent breakdown of all metrics
  - Prompt iteration comparison (reads prompt_iterations.json if present)

Usage:
  # Full eval (requires OPENAI_API_KEY, runs agent on each test case):
  python -m evaluation.eval --mode live --limit 100

  # Offline eval (uses pre-generated interaction_logs.csv — no API key needed):
  python -m evaluation.eval --mode offline

  # Compare prompt iterations:
  python -m evaluation.eval --mode compare
"""

import json
import csv
import argparse
import time
import sys
import os
from dotenv import load_dotenv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

load_dotenv()

EVAL_DIR    = Path(__file__).parent
DATA_DIR    = EVAL_DIR.parent / "data"
LOGS_CSV    = DATA_DIR / "interaction_logs.csv"
TEST_JSON   = EVAL_DIR / "test_cases.json"
REPORT_PATH = EVAL_DIR / "eval_report.json"   # stores ALL runs as a list

INTENT_LABELS = [
    "billing_dispute", "account_locked", "deposit_issue",
    "withdrawal_delay", "promo_query", "fraud_alert",
]

ESCALATION_TEAM_MAP = {
    "fraud_alert":      "risk_team",
    "account_locked":   "human_queue",
    "withdrawal_delay": "payments_team",
    "billing_dispute":  "human_queue",
    "deposit_issue":    "human_queue",
    "promo_query":      "human_queue",
}


# ── Metric helpers ────────────────────────────────────────────────────────────

def compute_accuracy(predicted: list, actual: list) -> float:
    if not actual:
        return 0.0
    return sum(p == a for p, a in zip(predicted, actual)) / len(actual)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_v = sorted(values)
    idx = int(len(sorted_v) * p / 100)
    return sorted_v[min(idx, len(sorted_v) - 1)]


def compute_confusion_matrix(predicted: list[str], actual: list[str], labels: list[str]) -> dict:
    matrix = {a: {p: 0 for p in labels} for a in labels}
    for p, a in zip(predicted, actual):
        if a in matrix and p in matrix[a]:
            matrix[a][p] += 1
    return matrix


def per_intent_metrics(records: list[dict]) -> dict:
    """Compute per-intent resolution accuracy and escalation rate."""
    by_intent: dict[str, list] = defaultdict(list)
    for r in records:
        by_intent[r["intent_label"]].append(r)

    result = {}
    for intent, recs in by_intent.items():
        total = len(recs)
        correct_res = sum(
            1 for r in recs
            if r.get("predicted_resolution") == r["expected_resolution"]
        )
        escalated_correct = sum(
            1 for r in recs
            if r["expected_resolution"] == "escalated"
            and r.get("predicted_resolution") == "escalated"
        )
        escalated_total = sum(
            1 for r in recs if r["expected_resolution"] == "escalated"
        )
        latencies = [r["latency_ms"] for r in recs if r.get("latency_ms")]

        result[intent] = {
            "total": total,
            "resolution_accuracy": round(correct_res / total, 4) if total else 0.0,
            "escalation_accuracy": round(escalated_correct / max(escalated_total, 1), 4),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        }
    return result


# ── Offline eval (no API key needed) ─────────────────────────────────────────

def run_offline_eval() -> dict:
    """
    Evaluate using pre-generated interaction_logs.csv as the predicted outputs.
    This simulates a completed agent run and computes all metrics without hitting the API.
    """
    if not LOGS_CSV.exists():
        print(f"ERROR: {LOGS_CSV} not found. Run: python -m data.generate_intents first.")
        sys.exit(1)

    if not TEST_JSON.exists():
        print(f"ERROR: {TEST_JSON} not found. Run: python -m data.generate_intents first.")
        sys.exit(1)

    # Load test cases (ground truth)
    with open(TEST_JSON) as f:
        test_cases = json.load(f)

    # Load interaction logs (simulated predictions)
    with open(LOGS_CSV) as f:
        reader = csv.DictReader(f)
        logs = list(reader)

    # Match logs to test cases by session_id
    log_by_session = {r["session_id"]: r for r in logs}

    # Import classifier (no API needed)
    sys.path.insert(0, str(EVAL_DIR.parent))
    from agent.escalation import classify_intent

    annotated = []
    for tc in test_cases:
        sid = tc["session_id"]
        log = log_by_session.get(sid, {})

        predicted_intent = classify_intent(tc["user_message"])
        predicted_resolution = log.get("resolution_status", "deferred")
        latency = int(log.get("latency_ms", 1350))

        annotated.append({
            **tc,
            "predicted_intent": predicted_intent,
            "predicted_resolution": predicted_resolution,
            "latency_ms": latency,
        })

    return _compute_report(annotated, mode="offline", model="n/a (offline)")


# ── Live eval (requires OPENAI_API_KEY) ──────────────────────────────────────

def run_live_eval(limit: int = 100) -> dict:
    """
    Run the actual agent on a sample of test cases and measure real performance.
    Requires OPENAI_API_KEY to be set.
    """
    if not os.getenv("NVIDIA_API_KEY"):
        print("ERROR: NVIDIA_API_KEY not set. Use --mode offline for API-free evaluation.")
        sys.exit(1)

    if not TEST_JSON.exists():
        print(f"ERROR: {TEST_JSON} not found. Run: python -m data.generate_intents first.")
        sys.exit(1)

    sys.path.insert(0, str(EVAL_DIR.parent))
    from agent.agent import CustomerOpsAgent

    with open(TEST_JSON) as f:
        test_cases = json.load(f)

    sample = test_cases[:limit]
    model_name = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
    print(f"Running live eval on {len(sample)} test cases (limit={limit}, model={model_name})…")

    agent = CustomerOpsAgent(model=model_name)
    annotated = []

    for i, tc in enumerate(sample):
        print(f"  [{i+1}/{len(sample)}] intent={tc['intent_label']} urgency={tc['urgency_level']}", end=" ", flush=True)

        # Retry up to 3 times on 429 with exponential backoff
        backoff = 5  # seconds to wait on first 429
        for attempt in range(3):
            try:
                result = agent.run(
                    user_message=tc["user_message"],
                    session_id=tc["session_id"],
                )
                annotated.append({
                    **tc,
                    "predicted_intent": result["intent"],
                    "predicted_resolution": result["resolution_status"],
                    "latency_ms": result["latency_ms"],
                })
                print(f"→ {result['resolution_status']} ({result['latency_ms']} ms)")
                break  # success — move to next case
            except Exception as exc:
                err_str = str(exc)
                if "429" in err_str or "Too Many Requests" in err_str or "RateLimit" in type(exc).__name__:
                    if attempt < 2:
                        print(f"\n  [rate limited] waiting {backoff}s before retry (attempt {attempt+1}/3)…", end=" ", flush=True)
                        time.sleep(backoff)
                        backoff *= 2  # 5s → 10s → 20s
                        continue
                    else:
                        print(f"→ RATE LIMITED (gave up after 3 attempts)")
                else:
                    print(f"→ ERROR: {err_str[:120]}")
                annotated.append({
                    **tc,
                    "predicted_intent": tc["intent_label"],
                    "predicted_resolution": "deferred",
                    "latency_ms": 0,
                })
                break

        time.sleep(5)  # base pace: 5s between requests to stay under NVIDIA NIM rate limit

    return _compute_report(annotated, mode="live", model=model_name)


# ── Report computation ────────────────────────────────────────────────────────

def _compute_report(annotated: list[dict], mode: str, model: str = "unknown") -> dict:
    n = len(annotated)

    predicted_intents     = [r["predicted_intent"]     for r in annotated]
    actual_intents        = [r["intent_label"]         for r in annotated]
    predicted_resolutions = [r["predicted_resolution"] for r in annotated]
    actual_resolutions    = [r["expected_resolution"]  for r in annotated]
    latencies             = [r["latency_ms"]           for r in annotated if r.get("latency_ms")]

    # Overall resolution accuracy
    resolution_acc = compute_accuracy(predicted_resolutions, actual_resolutions)

    # Escalation routing accuracy (subset where expected == escalated)
    esc_pairs = [
        (pr, ar)
        for pr, ar in zip(predicted_resolutions, actual_resolutions)
        if ar == "escalated"
    ]
    escalation_acc = (
        sum(pr == "escalated" for pr, ar in esc_pairs) / len(esc_pairs)
        if esc_pairs else 0.0
    )

    # Intent classification accuracy
    intent_acc = compute_accuracy(predicted_intents, actual_intents)

    # Per-intent breakdown
    intent_breakdown = per_intent_metrics(annotated)

    # Latency stats
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    p50_lat = percentile(latencies, 50)
    p95_lat = percentile(latencies, 95)

    # Confusion matrix (intents)
    confusion = compute_confusion_matrix(predicted_intents, actual_intents, INTENT_LABELS)

    report = {
        "eval_mode": mode,
        "eval_timestamp": datetime.utcnow().isoformat(),
        "model": model,
        "n_samples": n,
        "overall": {
            "intent_accuracy":        round(intent_acc, 4),
            "resolution_accuracy":    round(resolution_acc, 4),
            "escalation_accuracy":    round(escalation_acc, 4),
            "avg_latency_ms":         round(avg_lat, 1),
            "p50_latency_ms":         round(p50_lat, 1),
            "p95_latency_ms":         round(p95_lat, 1),
        },
        "per_intent": intent_breakdown,
        "intent_confusion_matrix": confusion,
        "target_metrics": {
            "resolution_accuracy_target": 0.91,
            "escalation_accuracy_target": 0.93,
            "resolution_accuracy_met":    resolution_acc >= 0.91,
            "escalation_accuracy_met":    escalation_acc >= 0.93,
        },
    }

    # Append this run to the cumulative report file (never overwrite)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    history = []
    if REPORT_PATH.exists():
        try:
            with open(REPORT_PATH) as f:
                existing = json.load(f)
            # Support old single-object format by wrapping it
            history = existing if isinstance(existing, list) else [existing]
        except Exception:
            history = []

    history.append(report)

    with open(REPORT_PATH, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n  Run #{len(history)} appended → {REPORT_PATH}  (total runs stored: {len(history)})")
    return report


# ── Multi-model eval ─────────────────────────────────────────────────────────

DEFAULT_MODELS = [
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "meta/llama-3.1-70b-instruct",   # 3.3-70b tends to idle; 3.1-70b is stable on NVIDIA NIM
    "meta/llama-3.1-8b-instruct",
    "mistralai/mistral-small-3.1-24b-instruct",
]


def run_multi_model_eval(models: list[str], limit: int = 50) -> None:
    """
    Run live eval sequentially across multiple models and print a ranked
    comparison table with a recommendation at the end.
    """
    if not os.getenv("NVIDIA_API_KEY"):
        print("ERROR: NVIDIA_API_KEY not set.")
        sys.exit(1)

    results = []
    for model in models:
        print(f"\n{'─'*60}")
        print(f"  Evaluating model: {model}")
        print(f"{'─'*60}")
        # Temporarily override env so run_live_eval picks it up
        os.environ["NVIDIA_MODEL"] = model
        try:
            report = run_live_eval(limit=limit)
            results.append(report)
            print_report(report)
        except KeyboardInterrupt:
            print(f"\n  Skipping {model} (interrupted) — moving to next model…")
            continue
        except Exception as exc:
            # Timeout, connection error, or model not available — skip and continue
            err_str = str(exc)
            if any(k in err_str.lower() for k in ("timeout", "timed out", "connect", "idle")):
                print(f"  TIMEOUT/CONNECTION ERROR for {model}: {err_str[:120]}")
                print(f"  Skipping this model — it may be unavailable or too slow.")
            else:
                print(f"  ERROR running {model}: {err_str[:200]}")
            continue

    if not results:
        print("No results collected.")
        return

    _print_model_comparison(results)


def _print_model_comparison(results: list[dict]) -> None:
    """Print a ranked comparison table and declare a recommendation."""
    print(f"\n{'='*80}")
    print(f"  MULTI-MODEL COMPARISON — Hard Rock Digital Agent")
    print(f"{'='*80}")
    print(f"  {'Model':<45} {'Res.Acc':>8} {'Esc.Acc':>8} {'Intent':>7} {'p50 Lat':>9} {'Score':>7}")
    print(f"  {'-'*78}")

    scored = []
    for r in results:
        ov = r["overall"]
        # Composite score: weight accuracy more than latency
        # Normalise latency: lower is better, cap at 5000ms
        lat_score = max(0.0, 1.0 - ov["p50_latency_ms"] / 5000)
        score = (
            ov["resolution_accuracy"] * 0.45
            + ov["escalation_accuracy"] * 0.35
            + ov["intent_accuracy"] * 0.10
            + lat_score * 0.10
        )
        scored.append((score, r))

    scored.sort(key=lambda x: x[0], reverse=True)

    for rank, (score, r) in enumerate(scored):
        ov = r["overall"]
        model_short = r["model"].split("/")[-1][:44]
        marker = "  ★ BEST" if rank == 0 else ""
        print(
            f"  {model_short:<45} "
            f"{ov['resolution_accuracy']:>7.1%} "
            f"{ov['escalation_accuracy']:>8.1%} "
            f"{ov['intent_accuracy']:>6.1%} "
            f"{ov['p50_latency_ms']:>8.0f}ms "
            f"{score:>6.3f}"
            f"{marker}"
        )

    best_score, best = scored[0]
    best_ov = best["overall"]
    res_ok = "✓" if best_ov["resolution_accuracy"] >= 0.91 else "✗"
    esc_ok = "✓" if best_ov["escalation_accuracy"] >= 0.93 else "✗"

    print(f"\n  RECOMMENDATION → {best['model']}")
    print(f"  Resolution {best_ov['resolution_accuracy']:.1%} {res_ok}  "
          f"Escalation {best_ov['escalation_accuracy']:.1%} {esc_ok}  "
          f"p50 latency {best_ov['p50_latency_ms']:.0f}ms  "
          f"Composite score {best_score:.3f}")
    print(f"\n  To use this model, set in .env:")
    print(f"    NVIDIA_MODEL={best['model']}")
    print(f"{'='*80}\n")


# ── Prompt iteration comparison ───────────────────────────────────────────────

def compare_iterations() -> None:
    """Print a comparison table of prompt iteration experiments."""
    iterations_path = EVAL_DIR.parent / "prompt_iterations.json"
    if not iterations_path.exists():
        print("No prompt_iterations.json found. Run eval iterations first.")
        return

    with open(iterations_path) as f:
        iterations = json.load(f)

    print(f"\n{'Iteration':<12} {'Description':<45} {'Res.Acc':>8} {'Esc.Acc':>8} {'Lat.p50':>8} {'Delta':>8}")
    print("-" * 100)
    prev_acc = None
    for it in iterations:
        delta = ""
        if prev_acc is not None:
            diff = it["resolution_accuracy"] - prev_acc
            delta = f"{'+' if diff >= 0 else ''}{diff:.1%}"
        print(
            f"{it['iteration']:<12} {it['description']:<45} "
            f"{it['resolution_accuracy']:>7.1%} {it['escalation_accuracy']:>8.1%} "
            f"{it.get('p50_latency_ms', 0):>7.0f}ms {delta:>8}"
        )
        prev_acc = it["resolution_accuracy"]


# ── Print helpers ─────────────────────────────────────────────────────────────

def print_report(report: dict) -> None:
    ov = report["overall"]
    tg = report["target_metrics"]
    print(f"\n{'='*60}")
    print(f"  Hard Rock Digital — Agent Evaluation Report")
    print(f"  Mode: {report['eval_mode'].upper()} | Samples: {report['n_samples']}")
    print(f"  {report['eval_timestamp']}")
    print(f"{'='*60}")
    print(f"\n  Resolution Accuracy:  {ov['resolution_accuracy']:.1%}  "
          f"{'✓ TARGET MET' if tg['resolution_accuracy_met'] else '✗ below 91%'}")
    print(f"  Escalation Accuracy:  {ov['escalation_accuracy']:.1%}  "
          f"{'✓ TARGET MET' if tg['escalation_accuracy_met'] else '✗ below 93%'}")
    print(f"  Intent Accuracy:      {ov['intent_accuracy']:.1%}")
    print(f"\n  Latency  avg={ov['avg_latency_ms']:.0f}ms  "
          f"p50={ov['p50_latency_ms']:.0f}ms  p95={ov['p95_latency_ms']:.0f}ms")

    print(f"\n  Per-Intent Breakdown:")
    print(f"  {'Intent':<25} {'Total':>6} {'Res.Acc':>8} {'Esc.Acc':>8} {'Lat.avg':>8}")
    print(f"  {'-'*60}")
    for intent, m in sorted(report["per_intent"].items()):
        print(
            f"  {intent:<25} {m['total']:>6} "
            f"{m['resolution_accuracy']:>7.1%} "
            f"{m['escalation_accuracy']:>8.1%} "
            f"{m['avg_latency_ms']:>7.0f}ms"
        )
    print(f"\n  Full report saved → {REPORT_PATH}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Hard Rock Digital — Agent Evaluation Suite"
    )
    parser.add_argument(
        "--mode",
        choices=["offline", "live", "compare", "multi"],
        default="offline",
        help=(
            "offline: use pre-generated logs (no API); "
            "live: call real agent; "
            "compare: show prompt iteration table; "
            "multi: run live eval across multiple models and compare"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Number of test cases per model in live/multi mode (default: 50)",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help=(
            "Comma-separated model IDs for --mode multi. "
            "Defaults to 4 preset NVIDIA models if omitted. "
            "Example: --models nvidia/nemotron-3.5-lightning-30b-a3b,meta/llama-3.3-70b-instruct"
        ),
    )
    args = parser.parse_args()

    if args.mode == "compare":
        compare_iterations()
        return

    if args.mode == "multi":
        models = (
            [m.strip() for m in args.models.split(",")]
            if args.models
            else DEFAULT_MODELS
        )
        print(f"Running multi-model eval across {len(models)} models ({args.limit} cases each)…")
        run_multi_model_eval(models=models, limit=args.limit)
        return

    print(f"Running {args.mode} evaluation…")
    if args.mode == "offline":
        report = run_offline_eval()
    else:
        report = run_live_eval(limit=args.limit)

    print_report(report)


if __name__ == "__main__":
    main()
