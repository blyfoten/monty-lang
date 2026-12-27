#!/usr/bin/env bash
# Provision a beefy GCP GPU Spot VM running local vLLM + Monty.
# Requires approved GPU quota: GPUS_ALL_REGIONS >= 1 (plus A100/H100 quota if selected).
set -euo pipefail

[ -f .env ] && set -a && source .env && set +a
PROJECT="${GOOGLE_CLOUD_PROJECT:-${GCP_PROJECT:?Set GOOGLE_CLOUD_PROJECT in .env or environment}}"
ZONE="${GCP_ZONE:-europe-west4-a}"
VM_NAME="${VM_NAME:-monty-lang-gpu}"
# Options once quotas are approved:
#   Starter L4 (24GB VRAM, 16 vCPU):   g2-standard-16
#   Beefy A100 (80GB VRAM, 12 vCPU):   a2-ultragpu-1g
#   Beefy H100 (80GB VRAM, 26 vCPU):   a3-highgpu-1g
MACHINE_TYPE="${MACHINE_TYPE:-g2-standard-16}"
PROVISIONING_MODEL="${PROVISIONING_MODEL:-SPOT}"
BUCKET="gs://${PROJECT}-monty-lang"

echo "=== Provisioning GPU VM: ${VM_NAME} (${MACHINE_TYPE}, ${PROVISIONING_MODEL}) ==="
gcloud compute instances create "${VM_NAME}" \
  --project="${PROJECT}" \
  --zone="${ZONE}" \
  --machine-type="${MACHINE_TYPE}" \
  --provisioning-model="${PROVISIONING_MODEL}" \
  --instance-termination-action="STOP" \
  --maintenance-policy="TERMINATE" \
  --image-family="pytorch-latest-gpu" \
  --image-project="deeplearning-platform-release" \
  --boot-disk-size="250GB" \
  --boot-disk-type="pd-ssd" \
  --scopes="https://www.googleapis.com/auth/cloud-platform" \
  --metadata="install-nvidia-driver=True,gcs-bucket=${BUCKET},shutdown-script=#! /bin/bash
if [ -d /opt/monty-lang/runs ]; then
  gcloud storage rsync -r /opt/monty-lang/runs ${BUCKET}/runs/ || true
fi
"

echo ""
echo "Once booted, start vLLM on the VM:"
echo "  docker compose -f infra/docker-compose.vllm.yml up -d"
echo "Then run Monty pointing at local vLLM:"
echo "  uv run monty-lang run-all --backend openai_compat --base-url http://localhost:8000/v1 --chat-model Qwen/Qwen3-32B-AWQ"
