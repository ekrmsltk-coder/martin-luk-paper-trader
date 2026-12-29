# Martin Luk Paper Trader — Windows PowerShell Google Cloud kurulum betiği (Sıfır Harici Anahtar: Web Panel + PDF + Vertex AI)
param(
    [Parameter(Mandatory = $true)][string]$ProjectId,
    [string]$DashboardPassword = ([guid]::NewGuid().ToString("N").Substring(0, 16)),
    [string]$Region = "europe-west1",
    [string]$GcpLocation = "us-central1",
    [string]$CronSecret = ([guid]::NewGuid().ToString("N"))
)

$ErrorActionPreference = "Stop"
$ServiceName = "martin-luk-trader"
$BucketName = "martin-luk-trader-$ProjectId"

Write-Host ">>> [1/4] GCP API'leri etkinlestiriliyor (aiplatform dahil)..." -ForegroundColor Cyan
gcloud services enable run.googleapis.com cloudbuild.googleapis.com cloudscheduler.googleapis.com storage.googleapis.com aiplatform.googleapis.com --project=$ProjectId

Write-Host ">>> [2/4] GCS kovasi hazirlaniyor: gs://$BucketName" -ForegroundColor Cyan
gcloud storage buckets create "gs://$BucketName" --project=$ProjectId --location=$Region --uniform-bucket-level-access 2>$null

Write-Host ">>> [3/4] Cloud Run servisi dagitiliyor..." -ForegroundColor Cyan
$envVars = "STORAGE_BACKEND=gcs,GCS_BUCKET=$BucketName,DASHBOARD_PASSWORD=$DashboardPassword,GEMINI_MODEL=gemini-2.5-flash,USE_VERTEX_AI=true,GCP_PROJECT=$ProjectId,GCP_LOCATION=$GcpLocation,NOTIFY_ON_TRADE=false,CRON_SECRET=$CronSecret,INITIAL_CAPITAL=1000.0,BASE_RISK_PCT=0.005,MAX_MARGIN_MULT=2.0"
gcloud run deploy $ServiceName `
    --source . `
    --project=$ProjectId `
    --region=$Region `
    --platform managed `
    --allow-unauthenticated `
    --memory 1Gi `
    --cpu 1 `
    --min-instances 0 `
    --max-instances 1 `
    --timeout 300 `
    --set-env-vars $envVars

$ServiceUrl = (gcloud run services describe $ServiceName --region=$Region --project=$ProjectId --format="value(status.url)").Trim()

Write-Host ">>> [4/4] Cloud Scheduler gorevleri olusturuluyor..." -ForegroundColor Cyan
$jobs = @(
    @{ Name = "ml-premarket";       Schedule = "0 9 * * 1-5";      Tz = "America/New_York"; Path = "/jobs/premarket-scan" },
    @{ Name = "ml-intraday";        Schedule = "*/5 9-15 * * 1-5"; Tz = "America/New_York"; Path = "/jobs/intraday-tick" },
    @{ Name = "ml-eod";             Schedule = "55 15 * * 1-5";    Tz = "America/New_York"; Path = "/jobs/eod-manage" },
    @{ Name = "ml-midnight-report"; Schedule = "0 0 * * *";        Tz = "Europe/Istanbul";  Path = "/jobs/midnight-report" }
)

foreach ($j in $jobs) {
    gcloud scheduler jobs create http $j.Name `
        --location=$Region `
        --project=$ProjectId `
        --schedule=$j.Schedule `
        --time-zone=$j.Tz `
        --uri="$ServiceUrl$($j.Path)" `
        --http-method=POST `
        --headers="X-Cron-Secret=$CronSecret"
}

Write-Host "`n==========================================================" -ForegroundColor Green
Write-Host "KURULUM TAMAMLANDI!" -ForegroundColor Green
Write-Host "Web Panel & PDF Raporlar: $ServiceUrl" -ForegroundColor Green
Write-Host "Kullanici Adi: martin"
Write-Host "Panel Sifresi: $DashboardPassword"
Write-Host "==========================================================" -ForegroundColor Green
