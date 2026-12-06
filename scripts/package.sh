#!/usr/bin/env bash
# Build the submission zip (notebooks, code, weights, data, figures, demo video).
set -e
cd "$(dirname "$0")/.."
OUT=/home/claude/outputs/Arabic_Fact_Checking_Agent.zip
mkdir -p /home/claude/outputs
rm -f "$OUT"
zip -qr "$OUT" Arabic_Fact_Checking_Agent.ipynb colab_upgrade_arabert_qwen_lora.ipynb README.md requirements.txt app.py \
  afc/*.py scripts/*.py scripts/*.sh nb/*.py artifacts figures data demo_video -x "*/__pycache__/*" "demo_video/raw/*"
ls -la "$OUT"
