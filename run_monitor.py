#!/usr/bin/env python3
"""
Run Paper Trading Monitor Dashboard
Usage: python run_monitor.py
"""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    print("=" * 60)
    print("PAPER TRADING MONITOR DASHBOARD")
    print("=" * 60)
    print("Starting Streamlit on http://localhost:8502")
    print("Press Ctrl+C to stop\n")

    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            "dashboard/paper_monitor.py",
            "--server.port", "8502",
            "--server.headless", "true"
        ])
    except KeyboardInterrupt:
        print("\nDashboard stopped")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)