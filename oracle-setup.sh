#!/bin/bash
# ============================================================
#  Oracle Cloud Ubuntu — One-time Setup Script
#  Run: bash oracle-setup.sh
# ============================================================

set -e

echo "=== Step 1: System Update ==="
sudo apt-get update -y && sudo apt-get upgrade -y

echo "=== Step 2: Install Docker ==="
sudo apt-get install -y ca-certificates curl gnupg lsb-release
sudo mkdir -p /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | \
  sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
  https://download.docker.com/linux/ubuntu \
  $(lsb_release -cs) stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt-get update -y
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin

echo "=== Step 3: Docker without sudo ==="
sudo usermod -aG docker $USER

echo "=== Step 4: Install Git ==="
sudo apt-get install -y git

echo "=== Step 5: Open Firewall Ports ==="
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 8000 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 3000 -j ACCEPT
sudo netfilter-persistent save 2>/dev/null || sudo apt-get install -y iptables-persistent && sudo netfilter-persistent save

echo ""
echo "=========================================="
echo "  Setup complete! Now run:"
echo "  newgrp docker"
echo "  Then follow the deployment steps."
echo "=========================================="
