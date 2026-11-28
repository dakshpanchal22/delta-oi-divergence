#!/bin/bash
# One-command Oracle Cloud Free Tier deployment
# Run on fresh Ubuntu 22.04 VM: curl -fsSL https://raw.githubusercontent.com/dakshpanchal22/delta-oi-divergence/main/deploy_oracle.sh | bash

set -e

echo "🚀 Deploying Paper Trading Bot on Oracle Cloud Free Tier..."

# Install Docker
sudo apt update && sudo apt install -y docker.io git
sudo usermod -aG docker $USER

# Clone repo
git clone https://github.com/dakshpanchal22/delta-oi-divergence.git
cd delta-oi-divergence

# Build image
docker build -t paper-trader .

# Run with auto-restart and persistent volumes
docker run -d --restart unless-stopped \
  --name paper-trader \
  -v $(pwd)/paper_trading_state.json:/app/paper_trading_state.json \
  -v $(pwd)/paper_trading.log:/app/paper_trading.log \
  paper-trader

echo ""
echo "✅ Deployed! Running 24/7 FREE on Oracle Cloud"
echo ""
echo "📋 Useful commands:"
echo "  View logs:    docker logs -f paper-trader"
echo "  Stop:         docker stop paper-trader"
echo "  Restart:      docker restart paper-trader"
echo "  Update:       cd delta-oi-divergence && git pull && docker build -t paper-trader . && docker restart paper-trader"
echo "  State file:   cat paper_trading_state.json"
echo ""
echo "🌐 Monitor dashboard locally:"
echo "  python run_monitor.py  # http://localhost:8502"