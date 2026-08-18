"""
Escalation detection and routing logic for the Hard Rock Digital CS Agent.

Post-processes agent output to detect escalation triggers and route to the
appropriate team: 'human_queue' (general) or 'risk_team' (fraud/security).
Every escalation decision is logged.
"""

import re
import json
import sqlite3
import logging
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Literal

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "data" / "interactions.db"

# ── Escalation routing config ────────────────────────────────────────────────

EscalationTeam = Literal["risk_team", "human_queue", "payments_team", "none"]

# Keywords in user messages that trigger immediate escalation
RISK_KEYWORDS = frozenset({
    "fraud", "hacked", "stolen", "unauthorized", "chargeback", "charge back",
    "lawyer", "attorney", "sue", "lawsuit", "compromised", "breach",
    "identity theft", "phishing", "scam",
})

PAYMENTS_KEYWORDS = frozenset({
    "three weeks", "four weeks", "month", "never received", "long overdue",
    "2000", "5000", "10000",
})

ESCALATION_PHRASES = frozenset({
    "speak to a human", "speak to someone", "speak to a manager", "speak to a person",
    "talk to a real person", "talk to someone", "talk to a manager",
    "need a human", "need a manager", "want a manager", "want a human",
    "transfer me", "i want to escalate", "get me a manager",
    "this is unacceptable", "i'm going to complain",
})

# Tool call names that indicate escalation happened
ESCALATION_TOOL_CALLS = {"escalate_to_human", "flag_for_risk_review"}

# Account flags that mandate risk escalation
RISK_FLAGS = {"fraud_alert", "risk_hold", "bonus_abuse_suspected"}


@dataclass
class EscalationDecision:
    should_escalate: bool
    team: EscalationTeam
    trigger: str          # human-readable reason
    confidence: float     # 0.0–1.0
    urgency: Literal["low", "medium", "high"]
    detected_at: str


def detect_escalation(
    user_message: str,
    agent_response: str,
    tool_calls: list[str],
    account_flags: list[str],
    urgency_level: str = "medium",
    session_attempt_count: int = 1,
) -> EscalationDecision:
    """
    Determine whether the interaction should be escalated and to which team.

    Priority order:
    1. Explicit tool-based escalation (agent called escalate_to_human / flag_for_risk_review)
    2. Risk keywords in user message → risk_team
    3. High-urgency with unresolvable account flags → risk_team
    4. Payments-specific keywords + high value → payments_team
    5. Explicit "talk to human" requests → human_queue
    6. 3+ failed resolution attempts → human_queue
    7. Otherwise: no escalation
    """
    now = datetime.utcnow().isoformat()
    msg_lower = user_message.lower()

    # 1. Agent explicitly called an escalation tool
    for call in tool_calls:
        if call in ESCALATION_TOOL_CALLS:
            team: EscalationTeam = (
                "risk_team" if call == "flag_for_risk_review" else "human_queue"
            )
            decision = EscalationDecision(
                should_escalate=True,
                team=team,
                trigger=f"agent_tool_call:{call}",
                confidence=1.0,
                urgency="high" if team == "risk_team" else urgency_level,
                detected_at=now,
            )
            _log_decision(decision)
            return decision

    # 2. Risk keywords in user message
    matched_risk = [kw for kw in RISK_KEYWORDS if kw in msg_lower]
    if matched_risk:
        decision = EscalationDecision(
            should_escalate=True,
            team="risk_team",
            trigger=f"risk_keywords:{','.join(matched_risk[:3])}",
            confidence=0.95,
            urgency="high",
            detected_at=now,
        )
        _log_decision(decision)
        return decision

    # 3. High-urgency + account risk flags
    active_risk_flags = [f for f in account_flags if f in RISK_FLAGS]
    if urgency_level == "high" and active_risk_flags:
        decision = EscalationDecision(
            should_escalate=True,
            team="risk_team",
            trigger=f"high_urgency_with_flags:{','.join(active_risk_flags)}",
            confidence=0.92,
            urgency="high",
            detected_at=now,
        )
        _log_decision(decision)
        return decision

    # 4. Payments keywords (large withdrawal delays)
    matched_payments = [kw for kw in PAYMENTS_KEYWORDS if kw in msg_lower]
    if matched_payments and urgency_level in ("medium", "high"):
        decision = EscalationDecision(
            should_escalate=True,
            team="payments_team",
            trigger=f"payments_keywords:{','.join(matched_payments[:2])}",
            confidence=0.80,
            urgency=urgency_level,
            detected_at=now,
        )
        _log_decision(decision)
        return decision

    # 5. Explicit customer request for human
    matched_phrases = [ph for ph in ESCALATION_PHRASES if ph in msg_lower]
    if matched_phrases:
        decision = EscalationDecision(
            should_escalate=True,
            team="human_queue",
            trigger=f"customer_request:{matched_phrases[0]}",
            confidence=0.97,
            urgency=urgency_level,
            detected_at=now,
        )
        _log_decision(decision)
        return decision

    # 6. Three or more failed resolution attempts
    if session_attempt_count >= 3:
        decision = EscalationDecision(
            should_escalate=True,
            team="human_queue",
            trigger=f"repeated_attempts:{session_attempt_count}",
            confidence=0.85,
            urgency="medium",
            detected_at=now,
        )
        _log_decision(decision)
        return decision

    # No escalation needed
    decision = EscalationDecision(
        should_escalate=False,
        team="none",
        trigger="no_trigger",
        confidence=1.0,
        urgency=urgency_level,
        detected_at=now,
    )
    return decision


def classify_intent(user_message: str) -> str:
    """
    Lightweight keyword-based intent classifier used for routing and evaluation.
    Returns one of the 6 intent category strings.
    """
    msg = user_message.lower()

    patterns = {
        "fraud_alert": [
            "fraud", "hacked", "unauthorized", "stolen", "compromised",
            "suspicious login", "didn't make", "wasn't me", "new device",
            "identity theft", "phishing", "scam", "not me", "someone else",
            "account taken", "unauthorized access", "security alert",
            "suspicious activity", "strange activity", "unrecognized login",
            "unrecognized activity", "i didn't", "did not authorize",
            "not authorized", "account compromised", "suspicious charge",
            "unknown login", "someone accessed", "unknown device",
            "unauthorized transaction", "unauthorized charge",
        ],
        "account_locked": [
            "can't log in", "cannot log in", "suspended", "locked", "banned",
            "account blocked", "verify my id", "verification", "login fail",
            "locked out", "can't access", "cannot access", "account disabled",
            "login problem", "unable to login", "access denied",
            "can't get in", "sign in problem", "account suspended",
            "account closed", "reactivate", "account restricted",
            "password reset", "reset password", "otp", "2fa", "two factor",
            "login issue", "can't sign in", "cannot sign in",
        ],
        "billing_dispute": [
            "charged twice", "double charge", "wrong charge", "unrecognized charge",
            "billing", "overcharged", "refund", "incorrect amount",
            "extra charge", "wrong amount", "dispute charge",
        ],
        "withdrawal_delay": [
            "withdrawal", "payout", "pending", "waiting for money", "withdraw",
            "funds not received", "cash out", "transfer delay", "money not arrived",
            "haven't received", "not received my", "still waiting",
        ],
        "deposit_issue": [
            "deposit", "card declined", "can't deposit", "failed deposit",
            "money not showing", "payment failed", "not credited",
            "deposit not", "didn't credit", "deposit failed", "funds not added",
        ],
        "promo_query": [
            "bonus", "promo", "free bet", "promotion", "offer", "reward",
            "cashback", "welcome bonus", "reload bonus", "free spin",
            "promotional", "bonus not", "promo code", "voucher",
        ],
    }

    scores = {intent: 0 for intent in patterns}
    for intent, keywords in patterns.items():
        for kw in keywords:
            if kw in msg:
                scores[intent] += 1

    best = max(scores, key=scores.get)
    # Only fall back to billing_dispute when truly no signals match
    if scores[best] == 0:
        return "billing_dispute"
    # Break ties in favour of higher-risk intents
    top_score = scores[best]
    for priority in ("fraud_alert", "account_locked", "withdrawal_delay"):
        if scores[priority] == top_score:
            return priority
    return best


def infer_urgency(user_message: str, account_flags: list[str]) -> str:
    """Infer urgency from message content and account flags."""
    msg = user_message.lower()
    high_indicators = [
        "urgent", "immediately", "right now", "emergency", "fraud", "hacked",
        "stolen", "weeks", "month", "still not", "unacceptable", "lawyer",
    ]
    low_indicators = ["question about", "wondering", "curious", "just checking", "when will"]

    flag_urgency = "high" if any(f in RISK_FLAGS for f in account_flags) else "low"

    for kw in high_indicators:
        if kw in msg:
            return "high"
    for kw in low_indicators:
        if kw in msg:
            return "low"
    return max(flag_urgency, "medium") if flag_urgency == "high" else "medium"


# ── SQLite logging ───────────────────────────────────────────────────────────

def _log_decision(decision: EscalationDecision) -> None:
    """Persist escalation decisions for dashboard reporting."""
    try:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS escalation_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                team TEXT,
                trigger TEXT,
                confidence REAL,
                urgency TEXT,
                detected_at TEXT
            )
        """)
        conn.execute(
            "INSERT INTO escalation_decisions (team, trigger, confidence, urgency, detected_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (decision.team, decision.trigger, decision.confidence,
             decision.urgency, decision.detected_at),
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        logger.warning("Failed to log escalation decision: %s", exc)


def get_escalation_summary() -> dict:
    """Return aggregated escalation stats for the monitoring dashboard."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row

        teams = conn.execute(
            "SELECT team, COUNT(*) as count FROM escalation_decisions GROUP BY team"
        ).fetchall()

        triggers = conn.execute(
            "SELECT trigger, COUNT(*) as count FROM escalation_decisions "
            "GROUP BY trigger ORDER BY count DESC LIMIT 10"
        ).fetchall()

        conn.close()
        return {
            "by_team": {row["team"]: row["count"] for row in teams},
            "top_triggers": [(row["trigger"], row["count"]) for row in triggers],
        }
    except Exception:
        return {"by_team": {}, "top_triggers": []}
