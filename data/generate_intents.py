"""
Synthetic customer interaction dataset generator for Hard Rock Digital CS Agent.

Generates:
  - ../evaluation/test_cases.json   : 1,200+ labeled intent records
  - interaction_logs.csv            : Daily interaction log (90 days, ~1,800 rows)

Each record contains:
  user_message, intent_label, urgency_level, expected_resolution,
  user_id, tx_id (optional), session_id, created_at
"""

import json
import csv
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path

try:
    from faker import Faker
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "faker", "-q"])
    from faker import Faker

fake = Faker()
random.seed(42)
Faker.seed(42)

# ── Config ────────────────────────────────────────────────────────────────────

INTENTS = [
    "billing_dispute",
    "account_locked",
    "deposit_issue",
    "withdrawal_delay",
    "promo_query",
    "fraud_alert",
]

# Expected resolution per intent × urgency
RESOLUTION_MAP = {
    ("billing_dispute",   "low"):    "resolved",
    ("billing_dispute",   "medium"): "resolved",
    ("billing_dispute",   "high"):   "escalated",
    ("account_locked",    "low"):    "resolved",
    ("account_locked",    "medium"): "resolved",
    ("account_locked",    "high"):   "escalated",
    ("deposit_issue",     "low"):    "resolved",
    ("deposit_issue",     "medium"): "resolved",
    ("deposit_issue",     "high"):   "escalated",
    ("withdrawal_delay",  "low"):    "deferred",
    ("withdrawal_delay",  "medium"): "resolved",
    ("withdrawal_delay",  "high"):   "escalated",
    ("promo_query",       "low"):    "resolved",
    ("promo_query",       "medium"): "resolved",
    ("promo_query",       "high"):   "deferred",
    ("fraud_alert",       "low"):    "escalated",
    ("fraud_alert",       "medium"): "escalated",
    ("fraud_alert",       "high"):   "escalated",
}

URGENCY_WEIGHTS = {"low": 0.35, "medium": 0.45, "high": 0.20}

# ── Message templates ─────────────────────────────────────────────────────────

MESSAGE_TEMPLATES = {
    "billing_dispute": [
        "I was charged twice for a ${amount} deposit on {date}.",
        "There's an unrecognized ${amount} charge on my account from Hard Rock Digital.",
        "I see a duplicate transaction of ${amount} that I didn't authorize.",
        "My statement shows two charges of ${amount} for the same bet.",
        "I was billed ${amount} but I canceled the transaction before it went through.",
        "Can you explain a ${amount} fee that appeared on my account?",
        "I'm disputing a charge of ${amount} — I never made this transaction.",
        "My bank shows a Hard Rock Digital charge of ${amount} I don't recognize.",
        "There's a mystery ${amount} debit from you guys — what is it?",
        "I've been overcharged. The bet was ${amount1} but I was charged ${amount2}.",
        "I see three ${amount} charges when I only deposited once.",
        "You took ${amount} from my account without my permission.",
    ],

    "account_locked": [
        "I can't log in to my account — it says it's suspended.",
        "My account has been locked and I don't know why.",
        "I'm getting 'account suspended' every time I try to log in.",
        "It's asking me to verify my ID again, but I already did this last month.",
        "I've been locked out since yesterday morning — please help.",
        "My login keeps failing even though I'm using the correct password.",
        "Someone told me my account was flagged — what does that mean?",
        "I can't access my funds because my account is frozen.",
        "The app keeps saying my account is under review. What's happening?",
        "I received an email saying my account is temporarily restricted.",
        "I've tried resetting my password three times and still can't get in.",
        "My account was working fine yesterday, now it's locked.",
        "Keep getting 'account hold' error when trying to place a bet.",
        "I completed verification weeks ago but my account is still restricted.",
        "Why is my account suspended? I haven't done anything wrong.",
    ],

    "deposit_issue": [
        "I deposited ${amount} an hour ago and it still isn't showing up.",
        "My card keeps getting declined when I try to deposit money.",
        "I tried to deposit ${amount} but the payment failed.",
        "My bank charged me ${amount} but the money never appeared in my Hard Rock account.",
        "I've been waiting {hours} hours for a ${amount} deposit to clear.",
        "The deposit page shows an error every time I try with my Visa card.",
        "I sent ${amount} via bank transfer 2 days ago — where is it?",
        "My PayPal deposit of ${amount} was declined.",
        "I can't add funds to my account — every method I try fails.",
        "Why is my ${amount} deposit still showing as 'processing'?",
        "The deposit went through on my end but my Hard Rock balance is the same.",
        "I've tried three different payment methods and none of them work.",
    ],

    "withdrawal_delay": [
        "My ${amount} withdrawal has been pending for {days} days.",
        "I requested a payout of ${amount} {days} days ago and haven't received it.",
        "My withdrawal is stuck at 'under review' — how long does this take?",
        "I've been waiting {weeks} weeks for my ${amount} payout.",
        "When will my ${amount} withdrawal actually arrive?",
        "I requested to cash out ${amount} and nothing has arrived in my bank account.",
        "My withdrawal has been processing for way too long — this is frustrating.",
        "I've submitted my ID documents but my ${amount} withdrawal is still held up.",
        "Can you tell me why my ${amount} payout is taking so long?",
        "It's been over a week since I requested my ${amount} withdrawal.",
        "My withdrawal keeps getting pushed back — I need this money.",
        "I submitted a ${amount} cash-out request {days} days ago. No update.",
    ],

    "promo_query": [
        "I signed up last week. When will I get my welcome bonus?",
        "I used promo code {code} but didn't receive the bonus.",
        "My free $25 bet never showed up in my account.",
        "I was supposed to get a ${amount} bonus with my deposit — where is it?",
        "I earned a reload bonus last week but it disappeared before I could use it.",
        "Am I eligible for the refer-a-friend bonus? I referred {count} friends.",
        "The odds boost I applied to my bet didn't seem to work.",
        "I completed all the wagering requirements but my bonus is still locked.",
        "My welcome bonus expired before I could use it. Can it be reinstated?",
        "I got an email about a ${amount} free bet but it's not in my account.",
        "I qualify for the VIP promotion but I can't claim it.",
        "What are the wagering requirements for my ${amount} deposit bonus?",
        "My cashback offer wasn't applied after yesterday's losses.",
        "I placed a qualifying bet but the promo didn't trigger.",
    ],

    "fraud_alert": [
        "Someone made bets on my account that I never placed.",
        "I think my account was hacked — I see transactions I don't recognize.",
        "I got a login alert for a new device that isn't mine.",
        "Someone changed my email address without my permission.",
        "My account balance went from ${amount} to zero and I didn't do anything.",
        "I see a withdrawal of ${amount} that I never requested.",
        "I received a text saying my account was accessed from a new country.",
        "Someone has stolen my account — please help immediately.",
        "My account information was changed without my authorization.",
        "I didn't request a password reset but I got one in my email.",
        "I'm seeing suspicious activity on my account and I'm scared.",
        "Someone withdrew all my funds — I need this escalated immediately.",
        "My account was compromised. I need to lock it down right now.",
        "I received a phishing email from someone pretending to be Hard Rock.",
    ],
}

USER_IDS = [f"U{1000 + i}" for i in range(200)]
TX_IDS = [f"TX{8000 + i}" for i in range(300)]


def _fill_template(template: str, intent: str) -> str:
    """Fill placeholder variables in a message template."""
    amount  = random.randint(25, 2500)
    amount1 = random.randint(25, 500)
    amount2 = amount1 + random.randint(1, 100)
    hours   = random.choice([1, 2, 3, 6, 12, 24])
    days    = random.randint(2, 21)
    weeks   = random.randint(2, 4)
    count   = random.randint(1, 5)
    code    = fake.bothify(text="HRD-????##").upper()
    date    = (datetime.utcnow() - timedelta(days=random.randint(1, 14))).strftime("%B %d")

    return (
        template
        .replace("{amount}", str(amount))
        .replace("{amount1}", str(amount1))
        .replace("{amount2}", str(amount2))
        .replace("{hours}", str(hours))
        .replace("{days}", str(days))
        .replace("{weeks}", str(weeks))
        .replace("{count}", str(count))
        .replace("{code}", code)
        .replace("{date}", date)
    )


def generate_record(intent: str, created_at: datetime) -> dict:
    urgency = random.choices(
        list(URGENCY_WEIGHTS.keys()),
        weights=list(URGENCY_WEIGHTS.values()),
        k=1,
    )[0]

    template = random.choice(MESSAGE_TEMPLATES[intent])
    message = _fill_template(template, intent)

    # Add natural variation: sometimes customer includes their ID, sometimes uses emotional language
    if random.random() < 0.3:
        message += f" My user ID is {random.choice(USER_IDS)}."
    if random.random() < 0.15 and urgency == "high":
        message += " This is really urgent, please help!"

    tx_id = random.choice(TX_IDS) if intent in ("billing_dispute", "deposit_issue", "withdrawal_delay") and random.random() < 0.4 else None

    return {
        "session_id": str(uuid.uuid4())[:12],
        "user_id": random.choice(USER_IDS),
        "tx_id": tx_id,
        "user_message": message,
        "intent_label": intent,
        "urgency_level": urgency,
        "expected_resolution": RESOLUTION_MAP[(intent, urgency)],
        "created_at": created_at.isoformat(),
        "date": created_at.strftime("%Y-%m-%d"),
    }


def generate_dataset(n: int = 1250, seed: int = 42) -> list[dict]:
    """Generate n labeled records, evenly distributed across intents."""
    random.seed(seed)
    Faker.seed(seed)

    per_intent = n // len(INTENTS)
    remainder = n % len(INTENTS)

    records = []
    start_date = datetime.utcnow() - timedelta(days=90)

    for i, intent in enumerate(INTENTS):
        count = per_intent + (1 if i < remainder else 0)
        for j in range(count):
            # Spread records across the 90-day window with some daily variation
            offset_days = (j / count) * 90 + random.gauss(0, 2)
            created_at = start_date + timedelta(days=max(0, offset_days))
            records.append(generate_record(intent, created_at))

    random.shuffle(records)
    return records


def generate_interaction_logs(records: list[dict]) -> list[dict]:
    """
    Simulate interaction log entries (as if the agent already ran on each record).
    Adds: resolution_status, escalated, escalation_team, latency_ms.
    """
    ESCALATION_TEAMS = {
        "fraud_alert": "risk_team",
        "account_locked": "human_queue",
        "withdrawal_delay": "payments_team",
        "billing_dispute": "human_queue",
        "deposit_issue": "human_queue",
        "promo_query": "human_queue",
    }

    logs = []
    for r in records:
        escalated = r["expected_resolution"] == "escalated"
        latency = int(random.gauss(1350, 380))
        latency = max(200, min(latency, 5000))

        logs.append({
            "session_id":        r["session_id"],
            "user_id":           r["user_id"],
            "user_message":      r["user_message"],
            "intent":            r["intent_label"],
            "urgency":           r["urgency_level"],
            "resolution_status": r["expected_resolution"],
            "escalated":         int(escalated),
            "escalation_team":   ESCALATION_TEAMS[r["intent_label"]] if escalated else "",
            "latency_ms":        latency,
            "created_at":        r["created_at"],
            "date":              r["date"],
        })
    return logs


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    out_dir = Path(__file__).parent
    eval_dir = out_dir.parent / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    print("Generating 1,250 labeled intent records…")
    records = generate_dataset(n=1250)

    # Save test cases as JSON
    test_cases_path = eval_dir / "test_cases.json"
    with open(test_cases_path, "w") as f:
        json.dump(records, f, indent=2, default=str)
    print(f"  ✓ Saved {len(records)} test cases → {test_cases_path}")

    # Save interaction logs as CSV
    logs = generate_interaction_logs(records)
    csv_path = out_dir / "interaction_logs.csv"
    fieldnames = list(logs[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(logs)
    print(f"  ✓ Saved {len(logs)} interaction log rows → {csv_path}")

    # Print distribution summary
    from collections import Counter
    intent_dist = Counter(r["intent_label"] for r in records)
    resolution_dist = Counter(r["expected_resolution"] for r in records)
    urgency_dist = Counter(r["urgency_level"] for r in records)

    print("\n── Dataset Summary ────────────────────────────────")
    print(f"Total records: {len(records)}")
    print(f"\nIntent distribution:")
    for intent, count in sorted(intent_dist.items()):
        print(f"  {intent:25s}: {count:4d}  ({count/len(records)*100:.1f}%)")
    print(f"\nResolution distribution:")
    for res, count in sorted(resolution_dist.items()):
        print(f"  {res:12s}: {count:4d}  ({count/len(records)*100:.1f}%)")
    print(f"\nUrgency distribution:")
    for urg, count in sorted(urgency_dist.items()):
        print(f"  {urg:8s}: {count:4d}  ({count/len(records)*100:.1f}%)")


if __name__ == "__main__":
    main()
