#!/usr/bin/env python3
"""
Entry point for OI Divergence Dashboard
Run: python run_dashboard.py
"""

import sys
import subprocess
from pathlib import Path

if __name__ == "__main__":
    dashboard_path = Path(__file__).parent / "dashboard" / "streamlit_app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(dashboard_path)], check=True)