#!/usr/bin/env bash
# Sync local runs/ and Monty LTM checkpoints to Google Cloud Storage.
set -euo pipefail

[ -f .env ] && set -a && source .env && set +a
PROJECT="${GOOGLE_CLOUD_PROJECT:-${GCP_PROJECT:?Set GOOGLE_CLOUD_PROJECT in .env or environment}}"
BUCKET="${GCS_BUCKET:-gs://${PROJECT}-monty-lang}"

mkdir -p runs
gcloud storage rsync -r runs "${BUCKET}/runs"
echo "Synced runs/ -> ${BUCKET}/runs"
