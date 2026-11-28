#!/usr/bin/env python3
"""
Streamlit Dashboard for OI Divergence Strategy
Includes: Monte Carlo, Block Bootstrap, Permutation Testing, Walk-Forward, Parameter Sensitivity
"""

import streamlit as st
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="OI Divergence Strategy Dashboard",
    page_icon="📊",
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
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .metric-label {
        font-size: 0.875rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .positive { color: #22c55e; }
    .negative { color: #ef4444; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0 24px;
        background: #1e293b;
        border-radius: 8px 8px 0 0;
    }
    .stTabs [aria-selected="true"] {
        background: #3b82f6 !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load backtest results and run all analyses."""
    import glob
    import os
    from pathlib import Path

    results_dir = Path(__file__).parent.parent / "results"
    files = glob.glob(str(results_dir / "backtest_results_*.json"))
    if not files:
        st.error("No backtest results found in results/")
        return None, None, None, None

    latest = max(files, key=os.path.getmtime)
    with open(latest) as f:
        data = json.load(f)

    trades = data['trades']
    summary = data['summary']
    config = data['config']

    df = pd.DataFrame(trades)
    df['entry_dt'] = pd.to_datetime(df['entry_time'], unit='ms')
    df['exit_dt'] = pd.to_datetime(df['exit_time'], unit='ms')
    df['duration_hours'] = (df['exit_dt'] - df['entry_dt']).dt.total_seconds() / 3600
    df['month'] = df['entry_dt'].dt.to_period('M').astype(str)
    df['week'] = df['entry_dt'].dt.to_period('W').astype(str)
    df['day_of_week'] = df['entry_dt'].dt.dayofweek
    df['hour'] = df['entry_dt'].dt.hour

    return df, summary, config, trades

@st.cache_data
def run_monte_carlo(_pnl_series: np.ndarray, n_simulations: int = 5000,
                     initial_capital: float = 100000) -> Dict[str, Any]:
    """Run Monte Carlo simulation of equity curves."""
    n_trades = len(_pnl_series)
    results = {
        'final_equity': [],
        'max_drawdown_pct': [],
        'sharpe': [],
        'win_rate': [],
        'profit_factor': [],
        'equity_curves': []
    }

    for _ in range(n_simulations):
        sampled_pnl = np.random.choice(_pnl_series, size=n_trades, replace=True)
        equity = initial_capital + np.cumsum(sampled_pnl)
        returns = np.diff(equity) / equity[:-1]
        sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252 * 24) if np.std(returns) > 0 else 0
        running_max = np.maximum.accumulate(equity)
        drawdown = (equity - running_max) / running_max
        max_dd = np.min(drawdown)
        win_rate = np.mean(sampled_pnl > 0)
        profit_factor = np.sum(sampled_pnl[sampled_pnl > 0]) / abs(np.sum(sampled_pnl[sampled_pnl < 0])) if np.sum(sampled_pnl[sampled_pnl < 0]) != 0 else np.inf

        results['final_equity'].append(equity[-1])
        results['max_drawdown_pct'].append(max_dd)
        results['sharpe'].append(sharpe)
        results['win_rate'].append(win_rate)
        results['profit_factor'].append(profit_factor)
        results['equity_curves'].append(equity.tolist())

    return results

@st.cache_data
def run_block_bootstrap(_pnl_series: np.ndarray, block_size: int = 10,
                         n_simulations: int = 3000, initial_capital: float = 100000) -> Dict[str, Any]:
    """Block bootstrap to preserve temporal dependencies."""
    n_trades = len(_pnl_series)
    n_blocks = int(np.ceil(n_trades / block_size))
    results = {
        'final_equity': [],
        'max_drawdown_pct': [],
        'sharpe': [],
        'win_rate': [],
        'profit_factor': [],
    }

    for _ in range(n_simulations):
        block_indices = np.random.randint(0, n_blocks, size=n_blocks)
        sampled_pnl = []
        for idx in block_indices:
            start = idx * block_size
            end = min((idx + 1) * block_size, n_trades)
            sampled_pnl.extend(_pnl_series[start:end])
        sampled_pnl = np.array(sampled_pnl[:n_trades])
        equity = initial_capital + np.cumsum(sampled_pnl)
        returns = np.diff(equity) / equity[:-1]
        sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252 * 24) if np.std(returns) > 0 else 0
        running_max = np.maximum.accumulate(equity)
        drawdown = (equity - running_max) / running_max
        max_dd = np.min(drawdown)
        win_rate = np.mean(sampled_pnl > 0)
        profit_factor = np.sum(sampled_pnl[sampled_pnl > 0]) / abs(np.sum(sampled_pnl[sampled_pnl < 0])) if np.sum(sampled_pnl[sampled_pnl < 0]) != 0 else np.inf

        results['final_equity'].append(equity[-1])
        results['max_drawdown_pct'].append(max_dd)
        results['sharpe'].append(sharpe)
        results['win_rate'].append(win_rate)
        results['profit_factor'].append(profit_factor)

    return results

@st.cache_data
def run_permutation_test(_pnl_series: np.ndarray, n_permutations: int = 5000) -> Dict[str, Any]:
    """Test if strategy returns are significantly different from random."""
    observed_mean = np.mean(_pnl_series)
    observed_sharpe = np.mean(_pnl_series) / (np.std(_pnl_series) + 1e-10)
    perm_means = []
    perm_sharpes = []

    for _ in range(n_permutations):
        signs = np.random.choice([-1, 1], size=len(_pnl_series))
        permuted = _pnl_series * signs
        perm_means.append(np.mean(permuted))
        perm_sharpes.append(np.mean(permuted) / (np.std(permuted) + 1e-10))

    p_value_mean = np.mean(np.array(perm_means) >= observed_mean)
    p_value_sharpe = np.mean(np.array(perm_sharpes) >= observed_sharpe)

    return {
        'observed_mean': observed_mean,
        'observed_sharpe': observed_sharpe,
        'perm_means': perm_means,
        'perm_sharpes': perm_sharpes,
        'p_value_mean': p_value_mean,
        'p_value_sharpe': p_value_sharpe,
        'significant_at_5pct': p_value_mean < 0.05 and p_value_sharpe < 0.05
    }

@st.cache_data
def run_walk_forward(_df: pd.DataFrame, train_months: int = 6, test_months: int = 3) -> List[Dict]:
    """Walk-forward analysis with expanding window."""
    results = []
    min_date = _df['entry_dt'].min()
    max_date = _df['entry_dt'].max()
    current_start = min_date

    while current_start + pd.DateOffset(months=train_months + test_months) <= max_date:
        train_end = current_start + pd.DateOffset(months=train_months)
        test_end = train_end + pd.DateOffset(months=test_months)

        train_data = _df[(_df['entry_dt'] >= current_start) & (_df['entry_dt'] < train_end)]
        test_data = _df[(_df['entry_dt'] >= train_end) & (_df['entry_dt'] < test_end)]

        if len(train_data) > 10 and len(test_data) > 5:
            train_pf = train_data[train_data['pnl'] > 0]['pnl'].sum() / abs(train_data[train_data['pnl'] < 0]['pnl'].sum()) if train_data[train_data['pnl'] < 0]['pnl'].sum() != 0 else np.inf
            test_pf = test_data[test_data['pnl'] > 0]['pnl'].sum() / abs(test_data[test_data['pnl'] < 0]['pnl'].sum()) if test_data[test_data['pnl'] < 0]['pnl'].sum() != 0 else np.inf

            results.append({
                'train_start': current_start.strftime('%Y-%m-%d'),
                'train_end': train_end.strftime('%Y-%m-%d'),
                'test_start': train_end.strftime('%Y-%m-%d'),
                'test_end': test_end.strftime('%Y-%m-%d'),
                'train_trades': len(train_data),
                'test_trades': len(test_data),
                'train_win_rate': (train_data['pnl'] > 0).mean(),
                'test_win_rate': (test_data['pnl'] > 0).mean(),
                'train_profit_factor': train_pf,
                'test_profit_factor': test_pf,
                'train_return': train_data['pnl'].sum(),
                'test_return': test_data['pnl'].sum(),
            })

        current_start += pd.DateOffset(months=test_months)

    return results

# Load data
df, summary, config, trades = load_data()
pnl_series = df['pnl'].values

# Sidebar
st.sidebar.title("📊 OI Divergence Dashboard")
st.sidebar.markdown("**XRPUSDT | 2026-01-01 to 2026-11-28**")

# Main tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Overview", "🎯 Monte Carlo", "🔄 Block Bootstrap",
    "🎲 Permutation Test", "📅 Walk-Forward", "⚙️ Parameter Sensitivity"
])

# ============================================================
# TAB 1: OVERVIEW
# ============================================================
with tab1:
    st.title("Strategy Overview")

    # Key Metrics Row
    col1, col2, col3, col4, col5, col6 = st.columns(6)

    metrics = [
        ("Total Return", f"{summary['total_return_pct']:.2%}", "positive" if summary['total_return'] > 0 else "negative"),
        ("Profit Factor", f"{summary['profit_factor']:.2f}", "positive"),
        ("Win Rate", f"{summary['win_rate']:.1%}", "positive" if summary['win_rate'] > 0.5 else "negative"),
        ("Max Drawdown", f"{summary['max_drawdown_pct']:.2%}", "negative"),
        ("Sharpe Ratio", f"{summary['sharpe_ratio']:.2f}", "positive" if summary['sharpe_ratio'] > 1 else "negative"),
        ("Total Trades", f"{summary['total_trades']}", ""),
    ]

    for col, (label, value, cls) in zip([col1, col2, col3, col4, col5, col6], metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value {cls}">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # Equity Curve
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Equity Curve")
        equity = 100000 + np.cumsum(pnl_series)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df['entry_dt'], y=equity,
            mode='lines', name='Equity',
            line=dict(color='#3b82f6', width=2),
            fill='tozeroy', fillcolor='rgba(59, 130, 246, 0.1)'
        ))
        fig.update_layout(
            template="plotly_dark",
            height=400,
            showlegend=False,
            margin=dict(l=0, r=0, t=30, b=0),
            xaxis_title="Date",
            yaxis_title="Equity ($)",
            hovermode='x unified'
        )
        st.plotly_chart(fig, width='stretch')

    with col2:
        st.subheader("Drawdown")
        running_max = np.maximum.accumulate(equity)
        drawdown = (equity - running_max) / running_max * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df['entry_dt'], y=drawdown,
            mode='lines', name='Drawdown %',
            line=dict(color='#ef4444', width=1.5),
            fill='tozeroy', fillcolor='rgba(239, 68, 68, 0.1)'
        ))
        fig.update_layout(
            template="plotly_dark",
            height=400,
            showlegend=False,
            margin=dict(l=0, r=0, t=30, b=0),
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            hovermode='x unified'
        )
        st.plotly_chart(fig, width='stretch')

    # Monthly PnL Heatmap
    st.subheader("Monthly PnL")
    monthly = df.groupby('month')['pnl'].sum().reset_index()
    monthly['month_str'] = monthly['month'].astype(str)

    fig = px.bar(monthly, x='month_str', y='pnl',
                 color=monthly['pnl'].apply(lambda x: 'Win' if x > 0 else 'Loss'),
                 color_discrete_map={'Win': '#22c55e', 'Loss': '#ef4444'},
                 template="plotly_dark")
    fig.update_layout(height=300, showlegend=False, xaxis_title="Month", yaxis_title="PnL ($)")
    st.plotly_chart(fig, width='stretch')

    # Hourly Performance
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("PnL by Hour (UTC)")
        hourly = df.groupby('hour')['pnl'].mean().reset_index()
        fig = px.bar(hourly, x='hour', y='pnl',
                     color=hourly['pnl'].apply(lambda x: 'Win' if x > 0 else 'Loss'),
                     color_discrete_map={'Win': '#22c55e', 'Loss': '#ef4444'},
                     template="plotly_dark")
        fig.update_layout(height=300, showlegend=False, xaxis_title="Hour", yaxis_title="Avg PnL ($)")
        st.plotly_chart(fig, width='stretch')

    with col2:
        st.subheader("Exit Reasons")
        exit_counts = df['exit_reason'].value_counts()
        fig = px.pie(values=exit_counts.values, names=exit_counts.index,
                     template="plotly_dark", color_discrete_sequence=['#3b82f6', '#22c55e', '#f59e0b'])
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig, width='stretch')

    # Trade Distribution
    st.subheader("Trade PnL Distribution")
    fig = px.histogram(df, x='pnl', nbins=50, template="plotly_dark",
                       color_discrete_sequence=['#3b82f6'])
    fig.add_vline(x=0, line_dash="dash", line_color="#ef4444")
    fig.update_layout(height=300, xaxis_title="PnL ($)", yaxis_title="Count")
    st.plotly_chart(fig, width='stretch')

# ============================================================
# TAB 2: MONTE CARLO
# ============================================================
with tab2:
    st.title("Monte Carlo Simulation")
    st.markdown("**5,000 simulations** - Random resampling of trades with replacement")

    if st.button("Run Monte Carlo", type="primary"):
        with st.spinner("Running 5,000 Monte Carlo simulations..."):
            mc = run_monte_carlo(pnl_series)

        # Results
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Mean Final Equity", f"${np.mean(mc['final_equity']):,.0f}")
        with col2:
            st.metric("5th Percentile", f"${np.percentile(mc['final_equity'], 5):,.0f}")
        with col3:
            st.metric("95th Percentile", f"${np.percentile(mc['final_equity'], 95):,.0f}")
        with col4:
            prob_profit = np.mean(np.array(mc['final_equity']) > 100000) * 100
            st.metric("Prob. Profit", f"{prob_profit:.1f}%")

        # Equity Curves Plot
        st.subheader("Sample Equity Curves (100 paths)")
        fig = go.Figure()
        for i, curve in enumerate(mc['equity_curves'][:100]):
            fig.add_trace(go.Scatter(
                y=curve, mode='lines', line=dict(color='rgba(59, 130, 246, 0.1)', width=0.5),
                showlegend=False, hoverinfo='skip'
            ))
        # Add original
        original_equity = 100000 + np.cumsum(pnl_series)
        fig.add_trace(go.Scatter(
            y=original_equity, mode='lines', line=dict(color='#f59e0b', width=3),
            name='Original', showlegend=True
        ))
        # Add percentiles
        curves_array = np.array(mc['equity_curves'][:500])
        p5 = np.percentile(curves_array, 5, axis=0)
        p95 = np.percentile(curves_array, 95, axis=0)
        fig.add_trace(go.Scatter(y=p5, mode='lines', line=dict(color='#ef4444', width=1, dash='dash'), name='5th %ile'))
        fig.add_trace(go.Scatter(y=p95, mode='lines', line=dict(color='#22c55e', width=1, dash='dash'), name='95th %ile'))
        fig.update_layout(template="plotly_dark", height=400, xaxis_title="Trade #", yaxis_title="Equity ($)")
        st.plotly_chart(fig, width='stretch')

        # Distribution plots
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(x=mc['final_equity'], nbins=50, template="plotly_dark",
                               title="Final Equity Distribution")
            fig.add_vline(x=100000, line_dash="dash", line_color="#ef4444")
            fig.add_vline(x=np.mean(mc['final_equity']), line_dash="dash", line_color="#22c55e")
            st.plotly_chart(fig, width='stretch')

        with col2:
            fig = px.histogram(x=mc['max_drawdown_pct'], nbins=50, template="plotly_dark",
                               title="Max Drawdown Distribution")
            fig.add_vline(x=np.mean(mc['max_drawdown_pct'])*100, line_dash="dash", line_color="#ef4444")
            st.plotly_chart(fig, width='stretch')

        # Risk Metrics Table
        st.subheader("Risk Metrics (Monte Carlo)")
        risk_df = pd.DataFrame({
            'Metric': ['Final Equity', 'Max Drawdown %', 'Sharpe Ratio', 'Win Rate', 'Profit Factor'],
            'Mean': [f"${np.mean(mc['final_equity']):,.0f}", f"{np.mean(mc['max_drawdown_pct'])*100:.2f}%",
                     f"{np.mean(mc['sharpe']):.2f}", f"{np.mean(mc['win_rate'])*100:.1f}%",
                     f"{np.mean(mc['profit_factor']):.2f}"],
            '5th %ile': [f"${np.percentile(mc['final_equity'], 5):,.0f}",
                         f"{np.percentile(mc['max_drawdown_pct'], 5)*100:.2f}%",
                         f"{np.percentile(mc['sharpe'], 5):.2f}",
                         f"{np.percentile(mc['win_rate'], 5)*100:.1f}%",
                         f"{np.percentile(mc['profit_factor'], 5):.2f}"],
            '95th %ile': [f"${np.percentile(mc['final_equity'], 95):,.0f}",
                          f"{np.percentile(mc['max_drawdown_pct'], 95)*100:.2f}%",
                          f"{np.percentile(mc['sharpe'], 95):.2f}",
                          f"{np.percentile(mc['win_rate'], 95)*100:.1f}%",
                          f"{np.percentile(mc['profit_factor'], 95):.2f}"],
        })
        st.dataframe(risk_df, width='stretch', hide_index=True)

# ============================================================
# TAB 3: BLOCK BOOTSTRAP
# ============================================================
with tab3:
    st.title("Block Bootstrap")
    st.markdown("**3,000 simulations** - Preserves temporal correlation with 10-trade blocks")

    block_size = st.slider("Block Size", 5, 20, 10)

    if st.button("Run Block Bootstrap", type="primary"):
        with st.spinner("Running Block Bootstrap..."):
            bb = run_block_bootstrap(pnl_series, block_size=block_size)

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Mean Final Equity", f"${np.mean(bb['final_equity']):,.0f}")
        with col2:
            st.metric("5th Percentile", f"${np.percentile(bb['final_equity'], 5):,.0f}")
        with col3:
            st.metric("95th Percentile", f"${np.percentile(bb['final_equity'], 95):,.0f}")
        with col4:
            prob_profit = np.mean(np.array(bb['final_equity']) > 100000) * 100
            st.metric("Prob. Profit", f"{prob_profit:.1f}%")

        # Comparison with Monte Carlo
        st.subheader("Comparison: Monte Carlo vs Block Bootstrap")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=bb['final_equity'], name='Block Bootstrap', nbinsx=50, opacity=0.6))
        fig.update_layout(template="plotly_dark", barmode='overlay',
                          xaxis_title="Final Equity ($)", yaxis_title="Frequency")
        st.plotly_chart(fig, width='stretch')

# ============================================================
# TAB 4: PERMUTATION TEST
# ============================================================
with tab4:
    st.title("Permutation Test")
    st.markdown("**5,000 permutations** - Tests if strategy edge is statistically significant")

    if st.button("Run Permutation Test", type="primary"):
        with st.spinner("Running Permutation Test..."):
            perm = run_permutation_test(pnl_series)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Observed Sharpe", f"{perm['observed_sharpe']:.4f}")
        with col2:
            st.metric("p-value (Sharpe)", f"{perm['p_value_sharpe']:.4f}")
        with col3:
            st.metric("Significant at 5%", "✅ Yes" if perm['significant_at_5pct'] else "❌ No")

        # Sharpe Distribution
        st.subheader("Sharpe Ratio Distribution Under Null")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=perm['perm_sharpes'], nbinsx=50,
                                    name='Null Distribution', opacity=0.7))
        fig.add_vline(x=perm['observed_sharpe'], line_dash="dash", line_color="#f59e0b",
                      line_width=3, annotation_text="Observed")
        fig.add_vline(x=np.mean(perm['perm_sharpes']), line_dash="dash", line_color="#64748b",
                      annotation_text="Null Mean")
        fig.update_layout(template="plotly_dark", height=400,
                          xaxis_title="Sharpe Ratio", yaxis_title="Frequency",
                          showlegend=True)
        st.plotly_chart(fig, width='stretch')

        # Mean Distribution
        st.subheader("Mean Return Distribution Under Null")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=perm['perm_means'], nbinsx=50,
                                    name='Null Distribution', opacity=0.7))
        fig.add_vline(x=perm['observed_mean'], line_dash="dash", line_color="#f59e0b",
                      line_width=3, annotation_text="Observed")
        fig.update_layout(template="plotly_dark", height=300,
                          xaxis_title="Mean PnL ($)", yaxis_title="Frequency")
        st.plotly_chart(fig, width='stretch')

        st.info(f"""
        **Interpretation:**
        - p-value (Sharpe): {perm['p_value_sharpe']:.4f} - Probability of observing this Sharpe or higher by chance
        - p-value (Mean): {perm['p_value_mean']:.4f} - Probability of observing this mean return or higher by chance
        - Strategy is **{'statistically significant' if perm['significant_at_5pct'] else 'NOT statistically significant'}** at 5% level
        """)

# ============================================================
# TAB 5: WALK-FORWARD
# ============================================================
with tab5:
    st.title("Walk-Forward Analysis")
    st.markdown("**Expanding window** - Train on 6 months, test on 3 months")

    train_m = st.slider("Train Months", 3, 12, 6)
    test_m = st.slider("Test Months", 1, 6, 3)

    if st.button("Run Walk-Forward", type="primary"):
        with st.spinner("Running Walk-Forward Analysis..."):
            wf = run_walk_forward(df, train_months=train_m, test_months=test_m)

        if wf:
            wf_df = pd.DataFrame(wf)

            # Summary metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Avg Test Profit Factor", f"{wf_df['test_profit_factor'].mean():.2f}")
            with col2:
                st.metric("Avg Test Win Rate", f"{wf_df['test_win_rate'].mean():.1%}")
            with col3:
                st.metric("Avg Test Return", f"${wf_df['test_return'].mean():.0f}")

            # Walk-forward table
            st.subheader("Walk-Forward Results")
            display_df = wf_df.copy()
            for col in ['train_return', 'test_return']:
                display_df[col] = display_df[col].apply(lambda x: f"${x:,.0f}")
            for col in ['train_win_rate', 'test_win_rate']:
                display_df[col] = display_df[col].apply(lambda x: f"{x:.1%}")
            for col in ['train_profit_factor', 'test_profit_factor']:
                display_df[col] = display_df[col].apply(lambda x: f"{x:.2f}")
            st.dataframe(display_df, width='stretch', hide_index=True)

            # Plot
            fig = go.Figure()
            fig.add_trace(go.Bar(x=wf_df['test_start'], y=wf_df['test_return'],
                                 name='Test Return', marker_color='#3b82f6'))
            fig.add_trace(go.Bar(x=wf_df['test_start'], y=wf_df['train_return'],
                                 name='Train Return', marker_color='#64748b', opacity=0.5))
            fig.update_layout(template="plotly_dark", barmode='group', height=400,
                              xaxis_title="Test Period Start", yaxis_title="Return ($)")
            st.plotly_chart(fig, width='stretch')
        else:
            st.warning("Not enough data for walk-forward analysis with selected parameters.")

# ============================================================
# TAB 6: PARAMETER SENSITIVITY
# ============================================================
with tab6:
    st.title("Parameter Sensitivity Analysis")

    # Load optimization results if available
    try:
        import glob
        from pathlib import Path
        opt_files = glob.glob(str(Path(__file__).parent.parent / "results" / "fast_optimization_results.json"))
        if not opt_files:
            opt_files = glob.glob(str(Path(__file__).parent.parent / "optimization" / "fast_optimization_results.json"))
        if opt_files:
            with open(opt_files[0]) as f:
                opt_results = json.load(f)
        else:
            opt_results = []
    except Exception as e:
        st.warning(f"Could not load optimization results: {e}")
        opt_results = []

    if opt_results:
        st.subheader("Optimization Results Summary")

        # Create summary dataframe
        opt_summary = []
        for r in opt_results:
            opt_summary.append({
                'Name': r.get('name', 'Custom'),
                'Avg Return %': f"{r['avg_return_pct']*100:.2f}%",
                'Profit Factor': f"{r['avg_profit_factor']:.2f}",
                'Win Rate': f"{r['avg_win_rate']*100:.1f}%",
                'Total Trades': r['total_trades'],
                'Max DD %': f"{r['max_drawdown_pct']*100:.2f}%",
                'Sharpe': f"{r['avg_sharpe']:.2f}",
            })

        opt_df = pd.DataFrame(opt_summary).sort_values('Profit Factor', ascending=False)
        st.dataframe(opt_df.head(20), width='stretch', hide_index=True)

        # Top configs comparison
        st.subheader("Top 10 Configs - Profit Factor vs Sharpe")
        top10 = opt_df.head(10).copy()
        top10['Profit Factor'] = top10['Profit Factor'].astype(float)
        top10['Sharpe'] = top10['Sharpe'].astype(float)

        fig = px.scatter(top10, x='Profit Factor', y='Sharpe', text='Name',
                         template="plotly_dark", size='Total Trades',
                         color='Avg Return %', color_continuous_scale='RdYlGn')
        fig.update_traces(textposition='top center')
        fig.update_layout(height=500)
        st.plotly_chart(fig, width='stretch')

        # Parameter impact heatmap
        st.subheader("Parameter Impact (Top 20)")
        param_impact = []
        for r in opt_results[:20]:
            params = r.get('params', {})
            row = {'Profit Factor': r['avg_profit_factor'], 'Sharpe': r['avg_sharpe']}
            for k, v in params.items():
                row[k] = str(v)
            param_impact.append(row)

        if param_impact:
            impact_df = pd.DataFrame(param_impact)
            # Show as table
            st.dataframe(impact_df, width='stretch', hide_index=True)
    else:
        st.warning("No optimization results found. Run optimization first.")

        # Show key parameters from current config
        st.subheader("Current Strategy Parameters")
        params_display = {
            'OI Change Threshold': config['strategy']['oi_change_threshold'],
            'Price Change Threshold': config['strategy']['price_change_threshold'],
            'Min Signal Strength': config['strategy']['min_signal_strength'],
            'Stop Loss ATR Mult': config['risk']['stop_loss_atr_mult'],
            'Take Profit RR': config['risk']['take_profit_rr'],
            'Trail Activate RR': config['position']['trailing_stop']['activate_at_rr'],
            'Trail ATR Mult': config['position']['trailing_stop']['trail_atr_mult'],
            'Risk Per Trade': config['risk']['risk_per_trade_pct'],
            'Max Daily Loss': config['risk']['max_daily_loss_pct'],
            'Trade Bearish': config['strategy']['trade_bearish_divergence'],
            'Trade Bullish': config['strategy']['trade_bullish_divergence'],
        }
        param_df = pd.DataFrame(list(params_display.items()), columns=['Parameter', 'Value'])
        st.dataframe(param_df, width='stretch', hide_index=True)

# Footer
st.divider()
st.caption("OI Divergence Strategy Dashboard | XRPUSDT Perpetual Futures | Data: Binance | Updated: " + datetime.now().strftime("%Y-%m-%d %H:%M"))