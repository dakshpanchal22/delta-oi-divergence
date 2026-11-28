#!/usr/bin/env python3
"""
Paper Trading Monitor Dashboard - Real-time monitoring of live paper trading
"""

import streamlit as st
import json
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from datetime import datetime
import time
import os

st.set_page_config(
    page_title="Paper Trading Monitor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 0.5rem 0;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #f8fafc; }
    .metric-label { font-size: 0.875rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }
    .positive { color: #22c55e; }
    .negative { color: #ef4444; }
    .neutral { color: #f59e0b; }
    .stButton>button { width: 100%; }
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=30)
def load_paper_state():
    """Load paper trading state file."""
    state_file = Path("paper_trading_state.json")
    if not state_file.exists():
        return None
    try:
        with open(state_file) as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Error loading state: {e}")
        return None

@st.cache_data(ttl=30)
def load_paper_log():
    """Load paper trading log file."""
    log_file = Path("paper_trading.log")
    if not log_file.exists():
        return []
    try:
        lines = log_file.read_text().strip().split('\n')
        return lines[-200:]  # Last 200 lines
    except Exception as e:
        st.error(f"Error loading log: {e}")
        return []

def get_running_status():
    """Check if paper trading is running."""
    # Check log file modification time
    log_file = Path("paper_trading.log")
    if not log_file.exists():
        return False, "No log file"

    mtime = os.path.getmtime(log_file)
    if time.time() - mtime < 120:  # Updated within 2 minutes
        return True, "Running"
    return False, "Stopped/Stale"

def format_metric_card(label, value, cls="neutral"):
    return f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value {cls}">{value}</div>
    </div>
    """

# Sidebar
st.sidebar.title("📈 Paper Trading Monitor")
st.sidebar.markdown("**XRPUSDT | CoinDCX Pro**")

# Auto-refresh
auto_refresh = st.sidebar.checkbox("Auto-refresh (30s)", value=True)
if auto_refresh:
    st.rerun()

# Check running status
is_running, status_text = get_running_status()
status_color = "positive" if is_running else "negative"
st.sidebar.markdown(f"Status: <span class='{status_color}'>{status_text}</span>", unsafe_allow_html=True)

# Load data
state = load_paper_state()
log_lines = load_paper_log()

# ============================================================
# MAIN DASHBOARD
# ============================================================
st.title("📈 Paper Trading Monitor - XRPUSDT")

if state is None:
    st.warning("""
    **No paper trading state found yet.**

    The state file (`paper_trading_state.json`) is created after:
    - 500 iterations (~8 hours of running), OR
    - Manual shutdown (Ctrl+C)

    **To check live status now:**
    1. Look at `paper_trading.log` for real-time activity
    2. Run: `tail -f paper_trading.log`
    """)

    # Show recent log
    if log_lines:
        st.subheader("Recent Log Activity")
        st.code('\n'.join(log_lines[-50:]), language="text")
else:
    # ============================================================
    # KEY METRICS
    # ============================================================
    equity = state.get('equity', 0)
    initial = state.get('initial_capital', 5000)
    total_return = state.get('total_return_pct', 0)
    trades = state.get('trades', [])

    wins = [t for t in trades if t['pnl'] > 0]
    losses = [t for t in trades if t['pnl'] <= 0]
    win_rate = len(wins) / len(trades) * 100 if trades else 0
    profit_factor = sum(t['pnl'] for t in wins) / abs(sum(t['pnl'] for t in losses)) if losses else float('inf')

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    with col1:
        st.markdown(format_metric_card("Equity", f"${equity:,.2f}", "positive" if equity > initial else "negative"), unsafe_allow_html=True)
    with col2:
        st.markdown(format_metric_card("Return", f"{total_return:+.2f}%", "positive" if total_return > 0 else "negative"), unsafe_allow_html=True)
    with col3:
        st.markdown(format_metric_card("Trades", f"{len(trades)}", "neutral"), unsafe_allow_html=True)
    with col4:
        st.markdown(format_metric_card("Win Rate", f"{win_rate:.1f}%", "positive" if win_rate > 50 else "negative"), unsafe_allow_html=True)
    with col5:
        st.markdown(format_metric_card("Profit Factor", f"{profit_factor:.2f}" if profit_factor != float('inf') else "∞", "positive"), unsafe_allow_html=True)
    with col6:
        # Current position
        pos_info = "FLAT"
        pos_class = "neutral"
        # We'd need to track current position from state
        st.markdown(format_metric_card("Position", pos_info, pos_class), unsafe_allow_html=True)

    st.divider()

    # ============================================================
    # EQUITY CURVE
    # ============================================================
    if state.get('equity_curve'):
        st.subheader("Equity Curve")
        eq_data = state['equity_curve']
        df_eq = pd.DataFrame(eq_data, columns=['timestamp', 'equity'])
        df_eq['datetime'] = pd.to_datetime(df_eq['timestamp'], unit='ms')

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_eq['datetime'], y=df_eq['equity'],
            mode='lines', name='Equity',
            line=dict(color='#3b82f6', width=2),
            fill='tozeroy', fillcolor='rgba(59, 130, 246, 0.1)'
        ))
        fig.add_hline(y=initial, line_dash="dash", line_color="gray", annotation_text="Initial")
        fig.update_layout(
            template="plotly_dark", height=350, showlegend=False,
            margin=dict(l=0, r=0, t=30, b=0),
            xaxis_title="Time", yaxis_title="Equity ($)"
        )
        st.plotly_chart(fig, width='stretch')

        # Drawdown
        running_max = df_eq['equity'].cummax()
        drawdown = (df_eq['equity'] - running_max) / running_max * 100
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=df_eq['datetime'], y=drawdown,
            mode='lines', fill='tozeroy',
            line=dict(color='#ef4444', width=1.5),
            fillcolor='rgba(239, 68, 68, 0.2)'
        ))
        fig2.update_layout(template="plotly_dark", height=150, showlegend=False,
                           margin=dict(l=0, r=0, t=10, b=0),
                           yaxis_title="DD %")
        st.plotly_chart(fig2, width='stretch')

    # ============================================================
    # TRADES TABLE
    # ============================================================
    if trades:
        st.subheader("Trade History")
        df_trades = pd.DataFrame(trades)
        df_trades['entry_dt'] = pd.to_datetime(df_trades['entry_time'], unit='ms')
        df_trades['exit_dt'] = pd.to_datetime(df_trades['exit_time'], unit='ms')
        df_trades['duration_h'] = (df_trades['exit_dt'] - df_trades['entry_dt']).dt.total_seconds() / 3600

        # Format for display
        display_df = df_trades[['entry_dt', 'exit_dt', 'side', 'entry_price', 'exit_price',
                                 'size', 'pnl', 'pnl_pct', 'exit_reason', 'duration_h']].copy()
        display_df['pnl'] = display_df['pnl'].apply(lambda x: f"${x:+.2f}")
        display_df['pnl_pct'] = display_df['pnl_pct'].apply(lambda x: f"{x*100:+.2f}%")
        display_df['duration_h'] = display_df['duration_h'].apply(lambda x: f"{x:.1f}h")
        display_df['entry_price'] = display_df['entry_price'].apply(lambda x: f"{x:.4f}")
        display_df['exit_price'] = display_df['exit_price'].apply(lambda x: f"{x:.4f}")
        display_df['size'] = display_df['size'].apply(lambda x: f"{x:.0f}")

        st.dataframe(display_df.sort_values('entry_dt', ascending=False), width='stretch', hide_index=True)

        # PnL Distribution
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(df_trades, x='pnl', nbins=30, template="plotly_dark",
                               color_discrete_sequence=['#3b82f6'], title="PnL Distribution")
            fig.add_vline(x=0, line_dash="dash", line_color="#ef4444")
            st.plotly_chart(fig, width='stretch')
        with col2:
            exit_counts = df_trades['exit_reason'].value_counts()
            fig = px.pie(values=exit_counts.values, names=exit_counts.index,
                         template="plotly_dark", title="Exit Reasons")
            st.plotly_chart(fig, width='stretch')

    # ============================================================
    # RECENT LOG
    # ============================================================
    with st.expander("📋 Recent Activity Log", expanded=False):
        if log_lines:
            st.code('\n'.join(log_lines[-100:]), language="text")
        else:
            st.info("No log data")

# Footer
st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.caption(f"Last updated: {datetime.now().strftime('%H:%M:%S')}")
with col2:
    st.caption("Auto-refresh: ON" if auto_refresh else "Auto-refresh: OFF")
with col3:
    st.caption("Data: paper_trading_state.json (updated every 500 iterations)")