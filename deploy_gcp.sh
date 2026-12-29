#!/usr/bin/env bash
set -euo pipefail

# Martin Luk Paper Trader — Google Cloud Run kurulum betiği (Sıfır Harici Anahtar: Web Panel + PDF + Vertex AI Gemini)
# Kullanım:
#   bash deploy_gcp.sh
# Opsiyonel:
#   export DASHBOARD_PASSWORD="ozel-sifre"   # boş bırakılırsa otomatik güvenli şifre üretilir

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project)}"
REGION="${REGION:-europe-west1}"
GCP_LOCATION="${GCP_LOCATION:-us-central1}"
SERVICE_NAME="martin-luk-trader"
BUCKET_NAME="martin-luk-trader-${PROJECT_ID}"
DASHBOARD_PASSWORD="${DASHBOARD_PASSWORD:-$(openssl rand -base64 12 | tr -d '/+=')}"
CRON_SECRET="${CRON_SECRET:-$(openssl rand -hex 24)}"

echo ">>> [1/4] GCP API'leri etkinlestiriliyor (${PROJECT_ID})..."
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  cloudscheduler.googleapis.com \
  storage.googleapis.com \
  aiplatform.googleapis.com \
  --project="${PROJECT_ID}"

echo ">>> [2/4] GCS kalici depolama kovasi hazirlaniyor: gs://${BUCKET_NAME}"
if ! gcloud storage buckets describe "gs://${BUCKET_NAME}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${BUCKET_NAME}" \
    --project="${PROJECT_ID}" \
    --location="${REGION}" \
    --uniform-bucket-level-access
fi

echo ">>> [3/4] Cloud Run servisi dagitiliyor (${SERVICE_NAME})..."
gcloud run deploy "${SERVICE_NAME}" \
  --source . \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --platform managed \
  --allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 1 \
  --timeout 300 \
  --set-env-vars "STORAGE_BACKEND=gcs,GCS_BUCKET=${BUCKET_NAME},DASHBOARD_PASSWORD=${DASHBOARD_PASSWORD},GEMINI_MODEL=gemini-2.5-flash,USE_VERTEX_AI=true,GCP_PROJECT=${PROJECT_ID},GCP_LOCATION=${GCP_LOCATION},NOTIFY_ON_TRADE=false,CRON_SECRET=${CRON_SECRET},INITIAL_CAPITAL=1000.0,BASE_RISK_PCT=0.005,MAX_MARGIN_MULT=2.0"

SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" --region="${REGION}" --project="${PROJECT_ID}" --format='value(status.url)')"
echo ">>> Servis URL: ${SERVICE_URL}"

create_or_update_job() {
  local name="$1"
  local schedule="$2"
  local tz="$3"
  local path="$4"
  if gcloud scheduler jobs describe "${name}" --location="${REGION}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
    gcloud scheduler jobs update http "${name}" \
      --location="${REGION}" \
      --project="${PROJECT_ID}" \
      --schedule="${schedule}" \
      --time-zone="${tz}" \
      --uri="${SERVICE_URL}${path}" \
      --http-method=POST \
      --update-headers="X-Cron-Secret=${CRON_SECRET}"
  else
    gcloud scheduler jobs create http "${name}" \
      --location="${REGION}" \
      --project="${PROJECT_ID}" \
      --schedule="${schedule}" \
      --time-zone="${tz}" \
      --uri="${SERVICE_URL}${path}" \
      --http-method=POST \
      --headers="X-Cron-Secret=${CRON_SECRET}"
  fi
}

echo ">>> [4/4] Cloud Scheduler 7/24 zamanlanmis gorevleri olusturuluyor..."
create_or_update_job "ml-premarket"       "0 9 * * 1-5"      "America/New_York" "/jobs/premarket-scan"
create_or_update_job "ml-intraday"        "*/5 9-15 * * 1-5" "America/New_York" "/jobs/intraday-tick"
create_or_update_job "ml-eod"             "55 15 * * 1-5"    "America/New_York" "/jobs/eod-manage"
create_or_update_job "ml-midnight-report" "0 0 * * *"        "Europe/Istanbul"  "/jobs/midnight-report"

echo ""
echo "=========================================================="
echo "KURULUM TAMAMLANDI!"
echo "Web Panel & PDF Raporlar: ${SERVICE_URL}"
echo "Kullanici Adi: martin (herhangi bir ad olur)"
echo "Panel Sifresi: ${DASHBOARD_PASSWORD}"
echo "=========================================================="
