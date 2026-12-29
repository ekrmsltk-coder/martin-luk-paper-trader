"""Konfigürasyon ve Martin Luk izleme evreni tanımları."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Set

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Ortam değişkenlerinden yüklenen uygulama ayarları."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    storage_backend: str = Field(default="local", description="local veya gcs")
    local_data_dir: str = Field(default="./data")
    gcs_bucket: str = Field(default="")

    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.5-flash")
    use_vertex_ai: bool = Field(default=False)
    gcp_project: str = Field(default="")
    gcp_location: str = Field(default="us-central1")

    email_to: str = Field(default="")
    smtp_host: str = Field(default="smtp.gmail.com")
    smtp_port: int = Field(default=587)
    smtp_user: str = Field(default="")
    smtp_app_password: str = Field(default="")

    cron_secret: str = Field(default="dev-secret")
    dashboard_password: str = Field(default="")

    initial_capital: float = Field(default=1000.0)
    base_risk_pct: float = Field(default=0.005)
    chop_risk_pct: float = Field(default=0.0025)
    max_margin_mult: float = Field(default=2.0)
    slippage_pct: float = Field(default=0.0005)
    partial_trim_r: float = Field(default=3.5)
    partial_trim_fraction: float = Field(default=0.15)
    short_borrow_daily_pct: float = Field(default=0.0001)
    notify_on_trade: bool = Field(default=True)

    # Risk ve filtre sabitleri (Martin Luk 5 katmanlı hunisi)
    min_price: float = Field(default=10.0)
    min_avg_dollar_volume: float = Field(default=100_000_000.0)
    min_adr_pct: float = Field(default=4.5)
    min_stop_pct: float = Field(default=0.008)
    max_stop_pct: float = Field(default=0.025)
    max_position_equity_pct: float = Field(default=0.35)
    max_parabolic_short_equity_pct: float = Field(default=0.50)
    max_reentries_per_ticker_day: int = Field(default=1)

    alpaca_api_key: str = Field(default="")
    alpaca_secret_key: str = Field(default="")


@lru_cache
def get_settings() -> Settings:
    """Önbelleğe alınmış Settings örneği döndürür."""
    return Settings()


# Martin Luk'un odaklandığı yüksek likiditeli, yüksek ADR'li ABD hisse/tema evreni
THEME_TICKERS: Dict[str, List[str]] = {
    "Semis/Memory": [
        "NVDA", "MU", "SNDK", "AMD", "AVGO", "TSM", "MRVL", "SMCI",
        "ARM", "KLAC", "LRCX", "AMAT", "WDC", "STX",
    ],
    "Optical/AI Infra": [
        "LITE", "COHR", "ANET", "VRT", "DELL", "GLW", "CLS", "ALAB",
        "CRDO", "NBIS",
    ],
    "Software/AI/Quantum": [
        "PLTR", "APP", "NET", "CRWD", "PANW", "SNOW", "DDOG", "MDB",
        "IONQ", "RGTI", "QBTS",
    ],
    "Crypto/Fintech": [
        "COIN", "MSTR", "HOOD", "MARA", "CLSK", "IREN", "SOFI", "AFRM",
        "UPST",
    ],
    "Nuclear/Space/Energy": [
        "OKLO", "VST", "CEG", "GEV", "RKLB", "ASTS", "SMR", "CCJ",
    ],
    "Metals/Commodities": [
        "GLD", "SLV", "GDX", "URA", "USO",
    ],
    "Large-Cap Beta": [
        "TSLA", "META", "AMZN", "GOOGL", "MSFT", "AAPL", "NFLX",
    ],
}

BENCHMARK_TICKERS: List[str] = ["QQQ", "SPY", "IWM"]

COMMODITY_ETFS: Set[str] = {"GLD", "SLV", "GDX", "URA", "USO"}

# Martin Luk kuralı: Ters/volatilite ETF'leri shortlama dışı (net -10R yerine tekil liderler +185R)
EXCLUDED_INVERSE_VOL_ETFS: Set[str] = {
    "SQQQ", "SPXS", "SOXS", "SDOW", "SH", "PSQ", "UVXY", "VXX", "TVIX", "SVXY", "TZA", "FAZ",
}

TICKER_TO_THEME: Dict[str, str] = {
    ticker: theme
    for theme, tickers in THEME_TICKERS.items()
    for ticker in tickers
}

DEFAULT_UNIVERSE: List[str] = list(TICKER_TO_THEME.keys())
