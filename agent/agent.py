"""
Hard Rock Digital — LangChain OpenAI Tools Agent

Wires together:
  - ChatOpenAI (GPT-4) with function-calling
  - 4 mock CS tool functions (get_account_status, check_transaction,
    flag_for_risk_review, escalate_to_human)
  - Prompt engineering templates with few-shot examples
  - Escalation detection post-processing
  - Interaction logging to SQLite
"""

import os
import json
import time
import sqlite3
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from openai import RateLimitError
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.tools import StructuredTool
from pydantic import BaseModel, Field

from agent.tools import (
    get_account_status,
    check_transaction,
    flag_for_risk_review,
    escalate_to_human,
)
from agent.prompts import SYSTEM_PROMPT
from agent.escalation import (
    detect_escalation,
    classify_intent,
    infer_urgency,
    EscalationDecision,
)

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "data" / "interactions.db"

# ── Pydantic schemas for LangChain StructuredTool ───────────────────────────

class AccountStatusInput(BaseModel):
    user_id: str = Field(description="The customer's Hard Rock Digital user ID (e.g., 'U1001').")


class TransactionInput(BaseModel):
    tx_id: str = Field(description="Transaction identifier (e.g., 'TX8801').")


class RiskFlagInput(BaseModel):
    reason: str = Field(description="Brief description of the risk indicator detected.")


class EscalateInput(BaseModel):
    reason: str = Field(description="Reason for escalation (e.g., 'unresolvable_withdrawal_hold').")


# ── Tool bindings ────────────────────────────────────────────────────────────

def _build_tools() -> list:
    return [
        StructuredTool.from_function(
            func=get_account_status,
            name="get_account_status",
            description=(
                "Retrieve a customer's account standing, verification status, "
                "current balance, and any active flags or holds."
            ),
            args_schema=AccountStatusInput,
        ),
        StructuredTool.from_function(
            func=check_transaction,
            name="check_transaction",
            description=(
                "Look up transaction details including type, amount, status, "
                "and how long the transaction has been pending."
            ),
            args_schema=TransactionInput,
        ),
        StructuredTool.from_function(
            func=flag_for_risk_review,
            name="flag_for_risk_review",
            description=(
                "Flag the current session for the Risk & Fraud team. "
                "Use when there are fraud indicators, suspicious activity, "
                "or unauthorized access concerns."
            ),
            args_schema=RiskFlagInput,
        ),
        StructuredTool.from_function(
            func=escalate_to_human,
            name="escalate_to_human",
            description=(
                "Transfer the conversation to a human agent. Use when the issue cannot "
                "be resolved with available tools, the customer requests a human, "
                "or the issue requires manual intervention."
            ),
            args_schema=EscalateInput,
        ),
    ]


# ── Agent factory ────────────────────────────────────────────────────────────

class CustomerOpsAgent:
    """
    LangChain OpenAI tools agent for Hard Rock Digital customer operations.
    """

    def __init__(self, model: str = "nvidia/nemotron-3.5-lightning-30b-a3b", temperature: float = 0.1):
        api_key = os.getenv("NVIDIA_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "NVIDIA_API_KEY environment variable is not set. "
                "Set it in your .env file: NVIDIA_API_KEY=nvapi-..."
            )

        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            openai_api_key=api_key,
            openai_api_base=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            request_timeout=60,   # fail fast if model stalls (seconds)
            max_retries=0,        # eval.py handles 429 retries with backoff; 0 here prevents double-retry
        )
        self.tools = _build_tools()

        # Prompt template: system prompt + conversation history + agent scratchpad
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])

        self._agent = create_openai_tools_agent(self.llm, self.tools, self.prompt)
        self.executor = AgentExecutor(
            agent=self._agent,
            tools=self.tools,
            verbose=False,             # suppress per-step traceback noise
            max_iterations=6,
            return_intermediate_steps=True,
            handle_parsing_errors=True,
        )

        _init_db()

    def run(
        self,
        user_message: str,
        session_id: str = "default",
        chat_history: Optional[list] = None,
        attempt_count: int = 1,
    ) -> dict:
        """
        Run the agent on a user message.

        Returns a structured result dict with:
          - response: agent's text reply
          - intent: classified intent category
          - resolution_status: 'resolved' | 'escalated' | 'deferred'
          - escalation: EscalationDecision dict
          - tool_calls: list of tool names invoked
          - latency_ms: wall-clock time in milliseconds
        """
        start = time.perf_counter()

        # Pre-classify intent for routing and few-shot selection
        intent = classify_intent(user_message)
        account_flags: list[str] = []

        try:
            result = self.executor.invoke({
                "input": user_message,
                "chat_history": chat_history or [],
            })

            response_text: str = result.get("output", "")
            intermediate_steps = result.get("intermediate_steps", [])

            # Extract tool calls from intermediate steps
            tool_calls = [
                step[0].tool
                for step in intermediate_steps
                if hasattr(step[0], "tool")
            ]

            # Extract account flags if get_account_status was called
            for step in intermediate_steps:
                if hasattr(step[0], "tool") and step[0].tool == "get_account_status":
                    try:
                        output = step[1]
                        if isinstance(output, dict):
                            account_flags = output.get("flags", [])
                        elif isinstance(output, str):
                            parsed = json.loads(output)
                            account_flags = parsed.get("flags", [])
                    except Exception:
                        pass

        except RateLimitError:
            # Re-raise so eval.py's backoff retry loop can catch and wait
            raise
        except Exception as exc:
            logger.exception("Agent execution failed: %s", exc)
            response_text = (
                "I apologize — I encountered an issue processing your request. "
                "Let me transfer you to a human agent who can assist you right away."
            )
            tool_calls = ["escalate_to_human"]

        latency_ms = round((time.perf_counter() - start) * 1000)
        urgency = infer_urgency(user_message, account_flags)

        escalation = detect_escalation(
            user_message=user_message,
            agent_response=response_text,
            tool_calls=tool_calls,
            account_flags=account_flags,
            urgency_level=urgency,
            session_attempt_count=attempt_count,
        )

        resolution_status = _determine_resolution(escalation, tool_calls)

        interaction = {
            "session_id": session_id,
            "user_message": user_message,
            "response": response_text,
            "intent": intent,
            "resolution_status": resolution_status,
            "escalated": escalation.should_escalate,
            "escalation_team": escalation.team,
            "escalation_trigger": escalation.trigger,
            "urgency": urgency,
            "tool_calls": json.dumps(tool_calls),
            "latency_ms": latency_ms,
            "created_at": datetime.utcnow().isoformat(),
        }
        _log_interaction(interaction)

        return {
            "response": response_text,
            "intent": intent,
            "resolution_status": resolution_status,
            "escalation": {
                "should_escalate": escalation.should_escalate,
                "team": escalation.team,
                "trigger": escalation.trigger,
                "confidence": escalation.confidence,
                "urgency": escalation.urgency,
            },
            "tool_calls": tool_calls,
            "latency_ms": latency_ms,
        }


# ── Resolution status logic ──────────────────────────────────────────────────

def _determine_resolution(escalation: EscalationDecision, tool_calls: list[str]) -> str:
    if escalation.should_escalate:
        return "escalated"
    if "get_account_status" in tool_calls or "check_transaction" in tool_calls:
        return "resolved"
    return "deferred"  # responded but couldn't confirm resolution via tools


# ── Database helpers ─────────────────────────────────────────────────────────

def _init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            user_message TEXT,
            response TEXT,
            intent TEXT,
            resolution_status TEXT,
            escalated INTEGER,
            escalation_team TEXT,
            escalation_trigger TEXT,
            urgency TEXT,
            tool_calls TEXT,
            latency_ms INTEGER,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def _log_interaction(data: dict) -> None:
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""
            INSERT INTO interactions
            (session_id, user_message, response, intent, resolution_status,
             escalated, escalation_team, escalation_trigger, urgency,
             tool_calls, latency_ms, created_at)
            VALUES
            (:session_id, :user_message, :response, :intent, :resolution_status,
             :escalated, :escalation_team, :escalation_trigger, :urgency,
             :tool_calls, :latency_ms, :created_at)
        """, data)
        conn.commit()
        conn.close()
    except Exception as exc:
        logger.warning("Failed to log interaction: %s", exc)


# ── Module-level singleton (lazy) ────────────────────────────────────────────

_agent_instance: Optional[CustomerOpsAgent] = None


def get_agent(model: str = "gpt-4o") -> CustomerOpsAgent:
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = CustomerOpsAgent(model=model)
    return _agent_instance


# ── CLI smoke test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    msg = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else (
        "I was charged twice for a $50 deposit last Tuesday. My user ID is U1001."
    )
    agent = get_agent()
    result = agent.run(msg, session_id="cli-test")
    print("\n── Agent Result ──────────────────────────────")
    print(f"Response:   {result['response'][:200]}...")
    print(f"Intent:     {result['intent']}")
    print(f"Resolution: {result['resolution_status']}")
    print(f"Escalated:  {result['escalation']['should_escalate']} → {result['escalation']['team']}")
    print(f"Tools used: {result['tool_calls']}")
    print(f"Latency:    {result['latency_ms']} ms")
