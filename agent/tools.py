"""
Mock CS tool functions for the Hard Rock Digital agent.
These simulate calls to internal account, transaction, and risk APIs.
"""

import random
import sqlite3
import json
from datetime import datetime, timedelta
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "data" / "interactions.db"

# ── Mock data stores ────────────────────────────────────────────────────────

_ACCOUNTS = {
    "U1001": {"status": "active", "verified": True,  "balance": 250.00, "flags": []},
    "U1002": {"status": "suspended", "verified": False, "balance": 0.00,   "flags": ["verification_hold"]},
    "U1003": {"status": "active", "verified": True,  "balance": 1200.50, "flags": []},
    "U1004": {"status": "locked",    "verified": True,  "balance": 75.00,  "flags": ["risk_hold"]},
    "U1005": {"status": "active", "verified": True,  "balance": 5432.10, "flags": ["fraud_alert"]},
    "U1006": {"status": "active", "verified": False, "balance": 180.00,  "flags": ["id_verification_pending"]},
    "U1007": {"status": "active", "verified": True,  "balance": 900.00,  "flags": []},
    "U1008": {"status": "suspended", "verified": True,  "balance": 0.00,   "flags": ["bonus_abuse_suspected"]},
}

_TRANSACTIONS = {
    "TX8801": {"user_id": "U1001", "type": "deposit",    "amount": 100.00, "status": "completed", "created_at": "2024-11-10T14:23:00Z"},
    "TX8802": {"user_id": "U1001", "type": "deposit",    "amount": 100.00, "status": "completed", "created_at": "2024-11-10T14:24:00Z"},  # duplicate
    "TX8803": {"user_id": "U1003", "type": "withdrawal", "amount": 500.00, "status": "pending",   "created_at": "2024-11-07T09:00:00Z"},
    "TX8804": {"user_id": "U1005", "type": "withdrawal", "amount": 2000.00, "status": "pending",  "created_at": "2024-10-22T11:00:00Z"},
    "TX8805": {"user_id": "U1002", "type": "deposit",    "amount": 50.00,  "status": "failed",    "created_at": "2024-11-11T08:10:00Z"},
    "TX8806": {"user_id": "U1007", "type": "deposit",    "amount": 200.00, "status": "processing","created_at": "2024-11-11T13:00:00Z"},
    "TX8807": {"user_id": "U1004", "type": "withdrawal", "amount": 750.00, "status": "under_review","created_at": "2024-11-09T16:30:00Z"},
}


# ── Tool functions ───────────────────────────────────────────────────────────

def get_account_status(user_id: str) -> dict:
    """
    Retrieve account standing, verification status, balance, and active holds.

    Args:
        user_id: The customer's Hard Rock Digital user ID (e.g., 'U1001').

    Returns:
        dict with keys: user_id, status, verified, balance, flags, timestamp
    """
    if user_id in _ACCOUNTS:
        acct = _ACCOUNTS[user_id].copy()
        acct["user_id"] = user_id
        acct["timestamp"] = datetime.utcnow().isoformat()
        return acct

    # Simulate a plausible result for unknown IDs
    return {
        "user_id": user_id,
        "status": "active",
        "verified": True,
        "balance": round(random.uniform(0, 500), 2),
        "flags": [],
        "timestamp": datetime.utcnow().isoformat(),
    }


def check_transaction(tx_id: str) -> dict:
    """
    Look up transaction details, status, and timestamps.

    Args:
        tx_id: Transaction identifier (e.g., 'TX8801').

    Returns:
        dict with keys: tx_id, user_id, type, amount, status, created_at, age_hours
    """
    if tx_id in _TRANSACTIONS:
        tx = _TRANSACTIONS[tx_id].copy()
        tx["tx_id"] = tx_id
        created = datetime.fromisoformat(tx["created_at"].replace("Z", "+00:00"))
        age = datetime.utcnow().replace(tzinfo=created.tzinfo) - created
        tx["age_hours"] = round(age.total_seconds() / 3600, 1)
        return tx

    return {
        "tx_id": tx_id,
        "error": "Transaction not found. Verify the transaction ID and try again.",
    }


def flag_for_risk_review(reason: str) -> dict:
    """
    Flag the current session for the Risk & Fraud team with a structured reason.

    Args:
        reason: A brief description of the risk indicator detected.

    Returns:
        dict confirming the flag was recorded, with a ticket reference.
    """
    ticket_id = f"RISK-{random.randint(10000, 99999)}"
    record = {
        "ticket_id": ticket_id,
        "status": "flagged",
        "reason": reason,
        "team": "Risk & Fraud",
        "sla_hours": 1,
        "flagged_at": datetime.utcnow().isoformat(),
        "message": (
            f"Session flagged for Risk & Fraud review (ticket {ticket_id}). "
            f"SLA: response within 1 hour. Reason: {reason}"
        ),
    }
    _log_escalation(ticket_id, "risk_review", reason)
    return record


def escalate_to_human(reason: str) -> dict:
    """
    Transfer the conversation to a human agent with full context.

    Args:
        reason: The reason for escalation (e.g., 'customer_requested', 'unresolvable_issue').

    Returns:
        dict confirming escalation with queue name and estimated wait time.
    """
    ticket_id = f"ESC-{random.randint(10000, 99999)}"
    wait_minutes = random.randint(3, 12)

    queue_map = {
        "fraud": "Priority Security Queue",
        "billing": "Billing Resolution Queue",
        "withdrawal": "Payments Priority Queue",
        "account": "Account Management Queue",
        "customer_requested": "General Support Queue",
    }
    queue = next(
        (v for k, v in queue_map.items() if k.lower() in reason.lower()),
        "General Support Queue",
    )

    record = {
        "ticket_id": ticket_id,
        "status": "escalated",
        "queue": queue,
        "reason": reason,
        "estimated_wait_minutes": wait_minutes,
        "escalated_at": datetime.utcnow().isoformat(),
        "message": (
            f"You've been transferred to a {queue} agent (ticket {ticket_id}). "
            f"Estimated wait: {wait_minutes} minutes. "
            "Your conversation history has been shared with the agent."
        ),
    }
    _log_escalation(ticket_id, "human_escalation", reason)
    return record


# ── Internal logging ─────────────────────────────────────────────────────────

def _log_escalation(ticket_id: str, escalation_type: str, reason: str) -> None:
    """Persist escalation events to SQLite for dashboard reporting."""
    try:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS escalations (
                ticket_id TEXT PRIMARY KEY,
                escalation_type TEXT,
                reason TEXT,
                created_at TEXT
            )
        """)
        conn.execute(
            "INSERT OR IGNORE INTO escalations VALUES (?, ?, ?, ?)",
            (ticket_id, escalation_type, reason, datetime.utcnow().isoformat()),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass  # Non-fatal: logging should never break the agent


# ── LangChain tool definitions ───────────────────────────────────────────────

def get_tool_definitions() -> list[dict]:
    """
    Return OpenAI function-calling tool definitions for the 4 CS tools.
    Used by LangChain to bind tools to the agent.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": "get_account_status",
                "description": (
                    "Retrieve a customer's account standing, verification status, "
                    "current balance, and any active flags or holds."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "user_id": {
                            "type": "string",
                            "description": "The customer's Hard Rock Digital user ID (e.g., 'U1001').",
                        }
                    },
                    "required": ["user_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_transaction",
                "description": (
                    "Look up transaction details including type, amount, status, "
                    "and how long the transaction has been pending."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tx_id": {
                            "type": "string",
                            "description": "Transaction identifier (e.g., 'TX8801').",
                        }
                    },
                    "required": ["tx_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "flag_for_risk_review",
                "description": (
                    "Flag the current session for the Risk & Fraud team. Use when there are "
                    "fraud indicators, suspicious activity, or unauthorized access concerns."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string",
                            "description": "Brief structured description of the risk indicator (e.g., 'unauthorized_login_suspected').",
                        }
                    },
                    "required": ["reason"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "escalate_to_human",
                "description": (
                    "Transfer the conversation to a human agent. Use when the issue cannot "
                    "be resolved with available tools, the customer requests a human, or "
                    "the issue requires manual intervention."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string",
                            "description": "Reason for escalation (e.g., 'unresolvable_withdrawal_hold', 'customer_requested').",
                        }
                    },
                    "required": ["reason"],
                },
            },
        },
    ]
