#!/usr/bin/env bash
# One-time setup of an Ubuntu 22.04/24.04 EC2 instance: Docker, Jenkins, Kaggle CLI, swap.
set -euxo pipefail
sudo apt-get update
sudo apt-get install -y git curl wget python3 python3-venv python3-pip fontconfig openjdk-21-jre-headless docker.io
sudo systemctl enable --now docker

# 4 GB swap: stops the VM from freezing during docker build on a 4 GB machine
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

# Jenkins LTS. If apt reports NO_PUBKEY, copy the current key lines from https://pkg.jenkins.io/debian-stable/
sudo mkdir -p /etc/apt/keyrings
sudo wget -O /etc/apt/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2023.key
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
  | sudo tee /etc/apt/sources.list.d/jenkins.list >/dev/null
sudo apt-get update
sudo apt-get install -y jenkins

# Kaggle CLI in a shared venv, usable by both you and the jenkins user
sudo python3 -m venv /opt/kaggle-venv
sudo /opt/kaggle-venv/bin/pip install --upgrade pip kaggle
sudo ln -sf /opt/kaggle-venv/bin/kaggle /usr/local/bin/kaggle

# let jenkins (and you) run docker without sudo
sudo usermod -aG docker jenkins
sudo usermod -aG docker "$USER"
sudo systemctl restart jenkins

set +x
echo; echo "Done. Log out and back in (for the docker group). Jenkins initial admin password:"
sudo cat /var/lib/jenkins/secrets/initialAdminPassword
