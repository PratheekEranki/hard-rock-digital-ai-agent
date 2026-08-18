"""
Hard Rock Digital — FastAPI Customer Operations Endpoint

POST /chat          — Main agent endpoint
GET  /health        — Health check
GET  /metrics       — Aggregate performance metrics
GET  /interactions  — Recent interaction log (paginated)
"""

import os
from dotenv import load_dotenv
import json
import sqlite3
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

load_dotenv()

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Configure logging before importing agent (agent uses logger)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "data" / "interactions.db"

# ── Lazy agent import ────────────────────────────────────────────────────────
# We defer import so FastAPI can start and serve /health even if OPENAI_API_KEY
# is absent, allowing the dashboard and eval suite to run independently.

_agent = None


def _get_agent():
    global _agent
    if _agent is None:
        from agent.agent import get_agent
        _agent = get_agent(model=os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"))
    return _agent


# ── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Hard Rock Digital CS Agent API starting up…")
    yield
    logger.info("API shutting down.")


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Hard Rock Digital — AI Customer Operations Agent",
    description=(
        "LLM-powered customer support agent with intent routing, escalation logic, "
        "and performance logging for billing, account, deposit, withdrawal, promo, "
        "and fraud workflows."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    user_message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The customer's support message.",
        examples=["I was charged twice for my $50 deposit last Tuesday."],
    )
    session_id: str = Field(
        default="anonymous",
        description="Session identifier for conversation continuity.",
        examples=["sess_abc123"],
    )
    attempt_count: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Number of resolution attempts in this session (used for escalation logic).",
    )


class EscalationInfo(BaseModel):
    should_escalate: bool
    team: str
    trigger: str
    confidence: float
    urgency: str


class ChatResponse(BaseModel):
    session_id: str
    response: str
    intent: str
    resolution_status: str
    escalation: EscalationInfo
    tool_calls: list[str]
    latency_ms: int
    timestamp: str


class MetricsResponse(BaseModel):
    total_interactions: int
    resolution_rate: float
    escalation_rate: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    intent_breakdown: dict[str, int]
    escalation_by_team: dict[str, int]
    period_days: int


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    """Liveness probe — always returns 200 if the server is running."""
    return {
        "status": "ok",
        "service": "hard-rock-digital-cs-agent",
        "timestamp": datetime.utcnow().isoformat(),
        "nvidia_configured": bool(os.getenv("NVIDIA_API_KEY")),
    }


@app.post("/chat", response_model=ChatResponse, tags=["Agent"])
async def chat(request: ChatRequest):
    """
    Send a customer support message to the AI agent.

    The agent will:
    1. Classify the intent (billing_dispute, account_locked, deposit_issue,
       withdrawal_delay, promo_query, fraud_alert)
    2. Invoke relevant tools (get_account_status, check_transaction, etc.)
    3. Apply escalation detection (risk_team, human_queue, payments_team)
    4. Log the full interaction to SQLite

    Returns the agent response with intent, resolution status, escalation info,
    and latency metrics.
    """
    if not os.getenv("NVIDIA_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail=(
                "NVIDIA_API_KEY is not configured. "
                "Set it in your .env file and restart the server."
            ),
        )

    try:
        agent = _get_agent()
        result = agent.run(
            user_message=request.user_message,
            session_id=request.session_id,
            attempt_count=request.attempt_count,
        )
    except Exception as exc:
        logger.exception("Agent error for session %s: %s", request.session_id, exc)
        raise HTTPException(status_code=500, detail=f"Agent error: {str(exc)}")

    return ChatResponse(
        session_id=request.session_id,
        response=result["response"],
        intent=result["intent"],
        resolution_status=result["resolution_status"],
        escalation=EscalationInfo(**result["escalation"]),
        tool_calls=result["tool_calls"],
        latency_ms=result["latency_ms"],
        timestamp=datetime.utcnow().isoformat(),
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["Monitoring"])
async def get_metrics(
    days: int = Query(default=30, ge=1, le=365, description="Lookback window in days"),
):
    """
    Aggregate performance metrics over the specified time window.

    Returns resolution rate, escalation rate, latency percentiles,
    intent breakdown, and escalation routing by team.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        since = (datetime.utcnow() - timedelta(days=days)).isoformat()

        rows = conn.execute(
            "SELECT * FROM interactions WHERE created_at >= ?", (since,)
        ).fetchall()
        conn.close()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Database error: {exc}")

    if not rows:
        return MetricsResponse(
            total_interactions=0,
            resolution_rate=0.0,
            escalation_rate=0.0,
            avg_latency_ms=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            intent_breakdown={},
            escalation_by_team={},
            period_days=days,
        )

    total = len(rows)
    resolved = sum(1 for r in rows if r["resolution_status"] == "resolved")
    escalated = sum(1 for r in rows if r["escalated"])

    latencies = sorted(r["latency_ms"] for r in rows if r["latency_ms"])
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    p50 = latencies[int(len(latencies) * 0.50)] if latencies else 0.0
    p95 = latencies[int(len(latencies) * 0.95)] if latencies else 0.0

    intent_counts: dict[str, int] = {}
    escalation_team_counts: dict[str, int] = {}

    for r in rows:
        intent_counts[r["intent"]] = intent_counts.get(r["intent"], 0) + 1
        if r["escalated"]:
            team = r["escalation_team"] or "unknown"
            escalation_team_counts[team] = escalation_team_counts.get(team, 0) + 1

    return MetricsResponse(
        total_interactions=total,
        resolution_rate=round(resolved / total, 4) if total else 0.0,
        escalation_rate=round(escalated / total, 4) if total else 0.0,
        avg_latency_ms=round(avg_lat, 1),
        p50_latency_ms=float(p50),
        p95_latency_ms=float(p95),
        intent_breakdown=intent_counts,
        escalation_by_team=escalation_team_counts,
        period_days=days,
    )


@app.get("/interactions", tags=["Monitoring"])
async def list_interactions(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    intent: Optional[str] = Query(default=None),
    resolution_status: Optional[str] = Query(default=None),
):
    """
    Paginated list of recent agent interactions from the SQLite log.
    Filter by intent category or resolution status.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row

        where_clauses = []
        params: list = []
        if intent:
            where_clauses.append("intent = ?")
            params.append(intent)
        if resolution_status:
            where_clauses.append("resolution_status = ?")
            params.append(resolution_status)

        where = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        total = conn.execute(
            f"SELECT COUNT(*) FROM interactions {where}", params
        ).fetchone()[0]

        rows = conn.execute(
            f"SELECT * FROM interactions {where} ORDER BY id DESC LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()
        conn.close()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Database error: {exc}")

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "interactions": [dict(r) for r in rows],
    }


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
