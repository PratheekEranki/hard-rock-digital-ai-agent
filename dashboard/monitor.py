"""
Hard Rock Digital — Gradio Performance Monitoring Dashboard

Tabs:
  1. Overview     — KPI cards: resolution rate, escalation rate, avg latency, total interactions
  2. Daily Trends — Line chart: daily resolution rate & escalation rate over 90 days
  3. Intent Breakdown — Bar chart: interaction volume & resolution rate per intent category
  4. Escalation Analysis — Bar chart: escalation counts by team; top trigger table
  5. Latency Distribution — Histogram of response latency with p50/p95 lines
  6. Live Chat   — Real-time agent interface (requires OPENAI_API_KEY)

Usage:
  python -m dashboard.monitor          # opens on http://localhost:7860
  python -m dashboard.monitor --share  # generates a public Gradio link
"""

import os
import sys
from dotenv import load_dotenv
import json
import csv
import sqlite3
import argparse
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

load_dotenv()

try:
    import gradio as gr
    import pandas as pd
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "gradio", "pandas", "-q"])
    import gradio as gr
    import pandas as pd

DATA_DIR  = Path(__file__).parent.parent / "data"
EVAL_DIR  = Path(__file__).parent.parent / "evaluation"
DB_PATH   = DATA_DIR / "interactions.db"
LOGS_CSV  = DATA_DIR / "interaction_logs.csv"
REPORT_PATH = EVAL_DIR / "eval_report.json"

INTENT_COLORS = {
    "billing_dispute":  "#e74c3c",
    "account_locked":   "#e67e22",
    "deposit_issue":    "#f1c40f",
    "withdrawal_delay": "#2ecc71",
    "promo_query":      "#3498db",
    "fraud_alert":      "#9b59b6",
}

TEAM_COLORS = {
    "risk_team":     "#e74c3c",
    "human_queue":   "#3498db",
    "payments_team": "#2ecc71",
    "none":          "#95a5a6",
}


# ── Data loading ──────────────────────────────────────────────────────────────

def _load_logs() -> pd.DataFrame:
    """Load interaction logs from SQLite (live) or CSV (fallback)."""
    if DB_PATH.exists():
        try:
            conn = sqlite3.connect(DB_PATH)
            df = pd.read_sql_query("SELECT * FROM interactions ORDER BY id DESC", conn)
            conn.close()
            if not df.empty:
                return df
        except Exception:
            pass

    if LOGS_CSV.exists():
        df = pd.read_csv(LOGS_CSV, parse_dates=["created_at"])
        return df

    # Return empty DataFrame with expected columns
    return pd.DataFrame(columns=[
        "session_id", "user_id", "user_message", "intent", "urgency",
        "resolution_status", "escalated", "escalation_team", "latency_ms",
        "created_at", "date",
    ])


def _load_eval_report() -> dict:
    if REPORT_PATH.exists():
        with open(REPORT_PATH) as f:
            return json.load(f)
    return {}


# ── KPI computation ───────────────────────────────────────────────────────────

def compute_kpis(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "total": 0, "resolution_rate": 0.0, "escalation_rate": 0.0,
            "avg_latency": 0.0, "manual_esc_rate": 0.0,
        }
    total = len(df)
    resolved = (df["resolution_status"] == "resolved").sum()
    escalated = df["escalated"].astype(int).sum()
    avg_lat = df["latency_ms"].astype(float).mean()

    # Manual escalation rate (proxy: % escalated out of all interactions)
    return {
        "total": total,
        "resolution_rate": resolved / total,
        "escalation_rate": escalated / total,
        "avg_latency": avg_lat,
        "manual_esc_rate": escalated / total,
    }


def compute_daily_trends(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    df = df.copy()
    if "date" not in df.columns:
        df["date"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%d")

    daily = df.groupby("date").agg(
        total=("session_id", "count"),
        resolved=("resolution_status", lambda x: (x == "resolved").sum()),
        escalated=("escalated", lambda x: x.astype(int).sum()),
    ).reset_index()

    daily["resolution_rate"] = daily["resolved"] / daily["total"]
    daily["escalation_rate"] = daily["escalated"] / daily["total"]
    daily = daily.sort_values("date").tail(90)
    return daily


def compute_intent_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    intent_col = "intent" if "intent" in df.columns else "intent_label"
    grp = df.groupby(intent_col).agg(
        total=(intent_col, "count"),
        resolved=("resolution_status", lambda x: (x == "resolved").sum()),
        escalated=("escalated", lambda x: x.astype(int).sum()),
    ).reset_index().rename(columns={intent_col: "intent"})

    grp["resolution_rate"] = grp["resolved"] / grp["total"]
    grp["escalation_rate"] = grp["escalated"] / grp["total"]
    return grp.sort_values("total", ascending=False)


def compute_escalation_by_team(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    esc_df = df[df["escalated"].astype(int) == 1].copy()
    team_col = "escalation_team" if "escalation_team" in esc_df.columns else "team"
    if team_col not in esc_df.columns:
        return pd.DataFrame()
    grp = esc_df.groupby(team_col).size().reset_index(name="count")
    return grp.sort_values("count", ascending=False)


# ── Chart builders ────────────────────────────────────────────────────────────

def build_trends_chart(daily: pd.DataFrame):
    """Build a Plotly line chart for daily resolution and escalation rates."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "plotly", "-q"])
        import plotly.graph_objects as go

    if daily.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data yet — generate interaction logs first",
                           xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily["date"], y=daily["resolution_rate"],
        name="Resolution Rate", mode="lines+markers",
        line=dict(color="#2ecc71", width=2),
        hovertemplate="%{x}<br>Resolution: %{y:.1%}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=daily["date"], y=daily["escalation_rate"],
        name="Escalation Rate", mode="lines+markers",
        line=dict(color="#e74c3c", width=2, dash="dot"),
        hovertemplate="%{x}<br>Escalation: %{y:.1%}<extra></extra>",
    ))
    fig.add_hline(y=0.91, line_dash="dash", line_color="#27ae60",
                  annotation_text="91% resolution target", annotation_position="top left")
    fig.update_layout(
        title="Daily Resolution & Escalation Rate (Last 90 Days)",
        xaxis_title="Date", yaxis_title="Rate",
        yaxis=dict(tickformat=".0%", range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=400, margin=dict(l=40, r=20, t=80, b=40),
    )
    return fig


def build_intent_chart(intent_df: pd.DataFrame):
    """Build a grouped bar chart: volume and resolution rate by intent."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        import plotly.graph_objects as go

    if intent_df.empty:
        return go.Figure()

    colors = [INTENT_COLORS.get(i, "#7f8c8d") for i in intent_df["intent"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=intent_df["intent"], y=intent_df["total"],
        name="Total Interactions", marker_color=colors,
        yaxis="y", hovertemplate="%{x}<br>Total: %{y}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=intent_df["intent"], y=intent_df["resolution_rate"],
        name="Resolution Rate", mode="markers+lines",
        marker=dict(size=10, color="#2c3e50"),
        yaxis="y2",
        hovertemplate="%{x}<br>Resolution: %{y:.1%}<extra></extra>",
    ))
    fig.update_layout(
        title="Interactions & Resolution Rate by Intent Category",
        xaxis_title="Intent", yaxis_title="Count",
        yaxis2=dict(title="Resolution Rate", overlaying="y", side="right",
                    tickformat=".0%", range=[0, 1.1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=420, margin=dict(l=40, r=60, t=80, b=40),
    )
    return fig


def build_escalation_team_chart(team_df: pd.DataFrame):
    """Build a bar chart of escalation counts by team."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        import plotly.graph_objects as go

    if team_df.empty:
        return go.Figure()

    team_col = "escalation_team" if "escalation_team" in team_df.columns else "team"
    colors = [TEAM_COLORS.get(t, "#7f8c8d") for t in team_df[team_col]]

    fig = go.Figure(go.Bar(
        x=team_df[team_col], y=team_df["count"],
        marker_color=colors,
        hovertemplate="%{x}<br>Escalations: %{y}<extra></extra>",
        text=team_df["count"], textposition="outside",
    ))
    fig.update_layout(
        title="Escalation Count by Routing Team",
        xaxis_title="Team", yaxis_title="Escalations",
        height=380, margin=dict(l=40, r=20, t=80, b=40),
    )
    return fig


def build_latency_histogram(df: pd.DataFrame):
    """Build a histogram of response latency with p50 and p95 annotations."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        import plotly.graph_objects as go

    if df.empty or "latency_ms" not in df.columns:
        return go.Figure()

    latencies = df["latency_ms"].dropna().astype(float).tolist()
    if not latencies:
        return go.Figure()

    sorted_lat = sorted(latencies)
    p50 = sorted_lat[int(len(sorted_lat) * 0.50)]
    p95 = sorted_lat[int(len(sorted_lat) * 0.95)]

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=latencies, nbinsx=40, name="Response Latency",
        marker_color="#3498db", opacity=0.75,
        hovertemplate="Latency: %{x:.0f}ms<br>Count: %{y}<extra></extra>",
    ))
    fig.add_vline(x=p50, line_color="#2ecc71", line_dash="dash",
                  annotation_text=f"p50: {p50:.0f}ms", annotation_position="top")
    fig.add_vline(x=p95, line_color="#e74c3c", line_dash="dash",
                  annotation_text=f"p95: {p95:.0f}ms", annotation_position="top right")
    fig.update_layout(
        title="Response Latency Distribution",
        xaxis_title="Latency (ms)", yaxis_title="Count",
        height=380, margin=dict(l=40, r=20, t=80, b=40),
    )
    return fig


# ── Dashboard assembly ────────────────────────────────────────────────────────

def refresh_dashboard():
    """Reload all data and rebuild charts. Called on dashboard load and refresh."""
    df = _load_logs()
    kpis = compute_kpis(df)
    daily = compute_daily_trends(df)
    intent_df = compute_intent_breakdown(df)
    team_df = compute_escalation_by_team(df)
    report = _load_eval_report()

    ov = report.get("overall", {})

    # KPI strings
    kpi_total     = f"**{kpis['total']:,}**\nTotal Interactions"
    kpi_res       = f"**{kpis['resolution_rate']:.1%}**\nResolution Rate"
    kpi_esc       = f"**{kpis['escalation_rate']:.1%}**\nEscalation Rate"
    kpi_lat       = f"**{kpis['avg_latency']:.0f} ms**\nAvg Response Latency"

    # Eval metrics card (from last eval report)
    if ov:
        eval_md = (
            f"### Last Eval Report\n"
            f"- **Resolution Accuracy:** {ov.get('resolution_accuracy', 0):.1%} "
            f"{'✅' if ov.get('resolution_accuracy', 0) >= 0.91 else '⚠️'}\n"
            f"- **Escalation Accuracy:** {ov.get('escalation_accuracy', 0):.1%} "
            f"{'✅' if ov.get('escalation_accuracy', 0) >= 0.93 else '⚠️'}\n"
            f"- **p50 Latency:** {ov.get('p50_latency_ms', 0):.0f} ms\n"
            f"- **p95 Latency:** {ov.get('p95_latency_ms', 0):.0f} ms\n"
            f"- **Samples evaluated:** {report.get('n_samples', 0):,}"
        )
    else:
        eval_md = "Run `python -m evaluation.eval` to generate a report."

    return (
        kpi_total, kpi_res, kpi_esc, kpi_lat,
        eval_md,
        build_trends_chart(daily),
        build_intent_chart(intent_df),
        build_escalation_team_chart(team_df),
        build_latency_histogram(df),
    )


def chat_with_agent(user_message: str, history: list):
    """Live chat handler for the Gradio ChatInterface."""
    if not os.getenv("OPENAI_API_KEY"):
        return history + [[user_message, "⚠️ OPENAI_API_KEY not set. Export it and restart the dashboard."]]

    try:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from agent.agent import get_agent
        agent = get_agent()
        result = agent.run(user_message=user_message, session_id="dashboard-live")
        reply = (
            f"{result['response']}\n\n"
            f"---\n"
            f"*Intent: `{result['intent']}` | Resolution: `{result['resolution_status']}` | "
            f"Latency: `{result['latency_ms']} ms`*"
        )
        if result["escalation"]["should_escalate"]:
            reply += f"\n*🚨 Escalated → `{result['escalation']['team']}` (trigger: {result['escalation']['trigger']})*"
    except Exception as exc:
        reply = f"Agent error: {exc}"

    return history + [[user_message, reply]]


# ── Gradio app ────────────────────────────────────────────────────────────────

def build_app() -> gr.Blocks:
    with gr.Blocks(
        title="Hard Rock Digital — CS Agent Monitor",
        theme=gr.themes.Base(
            primary_hue="red",
            secondary_hue="slate",
            font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
        ),
        css="""
        .kpi-card { text-align: center; padding: 16px; border-radius: 8px;
                    background: var(--color-background-primary); border: 1px solid var(--color-border-primary); }
        .kpi-card p { font-size: 2rem; font-weight: 700; margin: 0; }
        """,
    ) as app:
        gr.Markdown(
            "# 🎸 Hard Rock Digital — AI Customer Operations Monitor\n"
            "Real-time performance dashboard for the LLM-powered customer support agent."
        )

        with gr.Tabs():
            # ── Tab 1: Overview ───────────────────────────────────────────
            with gr.Tab("📊 Overview"):
                with gr.Row():
                    kpi_total = gr.Markdown("Loading…", elem_classes=["kpi-card"])
                    kpi_res   = gr.Markdown("Loading…", elem_classes=["kpi-card"])
                    kpi_esc   = gr.Markdown("Loading…", elem_classes=["kpi-card"])
                    kpi_lat   = gr.Markdown("Loading…", elem_classes=["kpi-card"])

                eval_card = gr.Markdown("Loading…")
                refresh_btn = gr.Button("🔄 Refresh Metrics", variant="secondary")

            # ── Tab 2: Daily Trends ───────────────────────────────────────
            with gr.Tab("📈 Daily Trends"):
                trends_plot = gr.Plot(label="Daily Resolution & Escalation Rate")

            # ── Tab 3: Intent Breakdown ───────────────────────────────────
            with gr.Tab("🗂️ Intent Breakdown"):
                intent_plot = gr.Plot(label="Interactions & Resolution Rate by Intent")

            # ── Tab 4: Escalation Analysis ────────────────────────────────
            with gr.Tab("🚨 Escalation Analysis"):
                escalation_plot = gr.Plot(label="Escalations by Team")

            # ── Tab 5: Latency Distribution ───────────────────────────────
            with gr.Tab("⚡ Latency Distribution"):
                latency_plot = gr.Plot(label="Response Latency Histogram")

            # ── Tab 6: Live Chat ──────────────────────────────────────────
            with gr.Tab("💬 Live Chat"):
                gr.Markdown(
                    "Test the agent in real time. Requires `OPENAI_API_KEY` environment variable.\n"
                    "Interactions are logged to SQLite and will appear in the metrics above after refresh."
                )
                chatbot = gr.Chatbot(height=450, label="Hard Rock Digital CS Agent")
                msg_box = gr.Textbox(
                    placeholder="Type a customer support message (e.g. 'I was charged twice...')",
                    label="Your message",
                    lines=2,
                )
                with gr.Row():
                    send_btn   = gr.Button("Send", variant="primary")
                    clear_btn  = gr.Button("Clear", variant="secondary")

                send_btn.click(chat_with_agent, [msg_box, chatbot], chatbot)
                msg_box.submit(chat_with_agent, [msg_box, chatbot], chatbot)
                clear_btn.click(lambda: [], None, chatbot)

        # ── Wire refresh ──────────────────────────────────────────────────
        all_outputs = [
            kpi_total, kpi_res, kpi_esc, kpi_lat,
            eval_card,
            trends_plot, intent_plot, escalation_plot, latency_plot,
        ]
        refresh_btn.click(refresh_dashboard, outputs=all_outputs)
        app.load(refresh_dashboard, outputs=all_outputs)

    return app


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Hard Rock Digital CS Agent Monitor")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    parser.add_argument("--port", type=int, default=7860, help="Port to serve on (default: 7860)")
    args = parser.parse_args()

    print("Starting Hard Rock Digital performance monitoring dashboard…")
    print(f"  Interaction logs source: {'SQLite' if DB_PATH.exists() else 'CSV fallback'}")
    print(f"  Eval report available:   {REPORT_PATH.exists()}")
    if not os.getenv("OPENAI_API_KEY"):
        print("  ⚠️  OPENAI_API_KEY not set — Live Chat tab will be disabled")

    app = build_app()
    app.launch(server_port=args.port, share=args.share, show_error=True)


if __name__ == "__main__":
    main()
