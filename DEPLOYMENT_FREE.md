# Free 24/7 Deployment Options (No Credit Card Required)

## 🥇 Option 1: GitHub Actions (Already Configured - BEST for Scheduled)
**Cost: FREE forever**
- Runs every 15 minutes via cron
- No server management
- State saved as artifacts (30-day retention)
- **Limitation**: Not continuous - runs on schedule only

**Already set up!** Just enable in GitHub:
1. Repo → Settings → Actions → General → "Allow all actions"
2. Actions tab → "Paper Trading Bot" → Run workflow

---

## 🥈 Option 2: Oracle Cloud Free Tier (TRUE 24/7 - Always Free)
**Cost: $0 forever (Always Free tier)**
- 4 ARM CPUs (Ampere A1)
- 24 GB RAM
- 200 GB Block Storage
- **No sleep, no time limits**

### Setup (10 minutes):
```bash
# 1. Sign up: https://cloud.oracle.com/free
# 2. Create VM: Ampere A1, 4 OCPU, 24GB, Ubuntu 22.04
# 3. SSH in and run:
```

```bash
# On Oracle VM:
sudo apt update && sudo apt install -y docker.io git
sudo usermod -aG docker $USER
newgrp docker

git clone https://github.com/dakshpanchal22/delta-oi-divergence.git
cd delta-oi-divergence

# Build and run
docker build -t paper-trader .
docker run -d --restart unless-stopped \
  -v $(pwd)/paper_trading_state.json:/app/paper_trading_state.json \
  -v $(pwd)/paper_trading.log:/app/paper_trading.log \
  paper-trader
```

---

## 🥉 Option 3: Google Cloud Run (Free Tier)
**Cost: FREE (2M requests/month, 360M vCPU-seconds)**
- Container-based, scales to zero
- **Sleeps when no requests** - but you can ping it via cron

### Deploy:
```bash
# Install gcloud CLI, then:
gcloud run deploy paper-trader \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --cpu 1 --memory 1Gi \
  --max-instances 1
```

**Keep awake**: Add GitHub Actions cron to ping it every 10 min.

---

## Option 4: Koyeb (Free Tier)
**Cost: FREE (1 web service, 512MB RAM)**
- Native Docker support
- No sleep on free tier (as of 2024)
- Deploy from GitHub directly

### Setup:
1. Go to https://koyeb.com
2. Connect GitHub → Select repo
3. Builder: Dockerfile
4. Deploy!

---

## Option 5: Fly.io (Free Allowance)
**Cost: FREE (up to $5/month credit)**
- 3 shared CPU VMs free
- Global deployment

```bash
flyctl launch --dockerfile Dockerfile
flyctl deploy
```

---

## 🎯 Recommendation for You (₹5,000 capital)

| Need | Best Free Option |
|------|-----------------|
| **Simplest, zero maintenance** | GitHub Actions (already done!) |
| **True 24/7 continuous** | Oracle Cloud Free Tier |
| **Container native, easy** | Koyeb |
| **Learning containers** | Google Cloud Run |

---

## Quick Start: Oracle Cloud (Best True 24/7 Free)

```bash
# 1. Sign up at cloud.oracle.com/free (needs phone verification, no charge)
# 2. Create "Always Free" VM: AMD or Ampere, 4 OCPU, 24GB
# 3. Open port 22 (SSH) in Security Lists
# 4. SSH in and run this one-liner:

curl -fsSL https://raw.githubusercontent.com/dakshpanchal22/delta-oi-divergence/main/deploy_oracle.sh | bash
```

Create `deploy_oracle.sh`:
```bash
#!/bin/bash
set -e
sudo apt update && sudo apt install -y docker.io git
sudo usermod -aG docker $USER
git clone https://github.com/dakshpanchal22/delta-oi-divergence.git
cd delta-oi-divergence
docker build -t paper-trader .
docker run -d --restart unless-stopped \
  --name paper-trader \
  -v $(pwd)/paper_trading_state.json:/app/paper_trading_state.json \
  -v $(pwd)/paper_trading.log:/app/paper_trading.log \
  paper-trader
echo "✅ Running 24/7 free on Oracle Cloud!"
echo "Check logs: docker logs -f paper-trader"
```