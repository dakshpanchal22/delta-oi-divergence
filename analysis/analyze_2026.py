#!/usr/bin/env python3
"""Analyze 2026 backtest trades to understand failure modes."""

import json
import datetime
from collections import defaultdict

# Find latest backtest result
import glob
import os
from pathlib import Path

results_dir = Path(__file__).parent.parent / "results"
files = glob.glob(str(results_dir / "backtest_results_*.json"))
if not files:
    print("No backtest results found")
    exit(1)

latest = max(files, key=os.path.getmtime)
print(f"Analyzing: {latest}")

with open(latest) as f:
    data = json.load(f)

trades = data['trades']
print(f"Total trades: {len(trades)}")
print()

# Exit reasons
reasons = defaultdict(int)
for t in trades:
    reasons[t['exit_reason']] += 1
print("Exit reasons:")
for r, c in sorted(reasons.items(), key=lambda x: -x[1]):
    print(f"  {r}: {c}")

print()
# PnL by reason
pnl_by_reason = defaultdict(list)
for t in trades:
    pnl_by_reason[t['exit_reason']].append(t['pnl'])

print("Avg PnL by exit reason:")
for r, pnls in pnl_by_reason.items():
    print(f"  {r}: ${sum(pnls)/len(pnls):.2f} (n={len(pnls)})")

print()
# Time of day analysis
hourly = defaultdict(list)
for t in trades:
    dt = datetime.datetime.fromtimestamp(t['entry_time'] / 1000)
    h = dt.hour
    hourly[h].append(t['pnl'])

print("Avg PnL by entry hour (UTC):")
for h in sorted(hourly.keys()):
    pnls = hourly[h]
    if len(pnls) >= 3:
        print(f"  {h:02d}:00: ${sum(pnls)/len(pnls):.2f} (n={len(pnls)})")

print()
# Side analysis
side_pnl = defaultdict(list)
for t in trades:
    side_pnl[t['side']].append(t['pnl'])
for s, pnls in side_pnl.items():
    print(f"  {s}: avg=${sum(pnls)/len(pnls):.2f}, win%={sum(1 for p in pnls if p>0)/len(pnls):.1%}, n={len(pnls)}")

print()
# Strength analysis
strength_pnl = defaultdict(list)
for t in trades:
    # Get strength from config or infer
    strength_pnl[t.get('strength', 'UNKNOWN')].append(t['pnl'])

# R:R analysis
print("R:R analysis:")
rr_bins = defaultdict(list)
for t in trades:
    if t.get('max_favorable_R', 0) > 0:
        rr = t['max_favorable_R']
        rr_bins[round(rr)].append(t['pnl'])

for r in sorted(rr_bins.keys()):
    pnls = rr_bins[r]
    if len(pnls) >= 3:
        print(f"  Max favorable {r}R: avg=${sum(pnls)/len(pnls):.2f}, win%={sum(1 for p in pnls if p>0)/len(pnls):.1%}, n={len(pnls)}")

print()
# Consecutive losses
print("Trade sequence analysis:")
wins = 0
losses = 0
for t in trades:
    if t['pnl'] > 0:
        wins += 1
        losses = 0
    else:
        losses += 1
        wins = 0
    if losses >= 3:
        print(f"  3+ consecutive losses at trade index {trades.index(t)}")
        break

# Monthly performance
monthly = defaultdict(list)
for t in trades:
    dt = datetime.datetime.fromtimestamp(t['entry_time'] / 1000)
    key = f"{dt.year}-{dt.month:02d}"
    monthly[key].append(t['pnl'])

print("\nMonthly PnL:")
for m in sorted(monthly.keys()):
    pnls = monthly[m]
    print(f"  {m}: ${sum(pnls):.2f} (n={len(pnls)}, win%={sum(1 for p in pnls if p>0)/len(pnls):.1%})")