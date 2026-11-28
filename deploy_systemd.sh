#!/bin/bash
# Systemd service deployment (no Docker needed)
# Run on any Linux VM: curl -fsSL https://raw.githubusercontent.com/dakshpanchal22/delta-oi-divergence/main/deploy_systemd.sh | bash

set -e

echo "🚀 Deploying Paper Trading Bot as systemd service..."

# Install Python deps
sudo apt update && sudo apt install -y python3 python3-pip python3-venv git

# Clone repo
git clone https://github.com/dakshpanchal22/delta-oi-divergence.git
cd delta-oi-divergence

# Create venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Create systemd service
sudo tee /etc/systemd/system/paper-trader.service > /dev/null <<EOF
[Unit]
Description=XRPUSDT OI Divergence Paper Trader
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$(pwd)
ExecStart=$(pwd)/venv/bin/python -m src.delta_oi_strategy.coindcx_paper
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

# Enable and start
sudo systemctl daemon-reload
sudo systemctl enable paper-trader
sudo systemctl start paper-trader

echo ""
echo "✅ Deployed as systemd service!"
echo ""
echo "📋 Commands:"
echo "  Status:  sudo systemctl status paper-trader"
echo "  Logs:    sudo journalctl -u paper-trader -f"
echo "  Stop:    sudo systemctl stop paper-trader"
echo "  Restart: sudo systemctl restart paper-trader"
echo "  Update:  cd delta-oi-divergence && git pull && sudo systemctl restart paper-trader"