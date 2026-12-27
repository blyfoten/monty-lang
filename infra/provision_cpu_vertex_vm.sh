#!/usr/bin/env bash
# Provision a GCP Compute Engine CPU VM for parallel Monty + Vertex AI experiments.
# Works with zero GPU quota required (uses Vertex AI over ADC).
set -euo pipefail

[ -f .env ] && set -a && source .env && set +a
PROJECT="${GOOGLE_CLOUD_PROJECT:-${GCP_PROJECT:?Set GOOGLE_CLOUD_PROJECT in .env or environment}}"
ZONE="${GCP_ZONE:-europe-west4-a}"
VM_NAME="${VM_NAME:-monty-lang-cpu}"
# Fits cleanly inside current CPUS_ALL_REGIONS=32 (or use c3-standard-22 for faster single-core)
MACHINE_TYPE="${MACHINE_TYPE:-n2-standard-16}"
BUCKET="gs://${PROJECT}-monty-lang"

echo "=== 1. Ensuring GCS checkpoint bucket exists: ${BUCKET} ==="
gcloud storage buckets describe "${BUCKET}" --project="${PROJECT}" >/dev/null 2>&1 || \
  gcloud storage buckets create "${BUCKET}" --project="${PROJECT}" --location="europe-west4"

echo "=== 2. Creating Compute Engine VM: ${VM_NAME} (${MACHINE_TYPE} in ${ZONE}) ==="
gcloud compute instances create "${VM_NAME}" \
  --project="${PROJECT}" \
  --zone="${ZONE}" \
  --machine-type="${MACHINE_TYPE}" \
  --image-family="ubuntu-2404-lts-amd64" \
  --image-project="ubuntu-os-cloud" \
  --boot-disk-size="100GB" \
  --boot-disk-type="pd-balanced" \
  --scopes="https://www.googleapis.com/auth/cloud-platform" \
  --metadata="gcs-bucket=${BUCKET},startup-script=#! /bin/bash
set -euxo pipefail
apt-get update && apt-get install -y git curl build-essential
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p /opt/monty-lang && chmod 777 /opt/monty-lang
echo 'Monty CPU+Vertex VM bootstrap complete' > /var/log/monty-bootstrap.done
"

echo ""
echo "VM created! Next steps:"
echo "  1) Copy code up:"
echo "     gcloud compute scp --recurse --zone=${ZONE} --project=${PROJECT} . ${VM_NAME}:/opt/monty-lang/"
echo "  2) SSH in and run against Vertex AI (ADC works automatically via VM service account):"
echo "     gcloud compute ssh --zone=${ZONE} --project=${PROJECT} ${VM_NAME}"
echo "     cd /opt/monty-lang && uv sync --python 3.15"
echo "     uv run monty-lang run-all --backend vertex --project ${PROJECT} --location global"
echo "  3) Remember to stop/delete when done:"
echo "     gcloud compute instances stop ${VM_NAME} --zone=${ZONE} --project=${PROJECT}"
