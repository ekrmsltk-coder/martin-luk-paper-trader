"""Martin Luk Paper Trader — Strateji, Risk, Depolama, FastAPI ve Türkçe PDF testleri."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.app import app
from src.config import Settings, get_settings
from src.engine import TradingEngine
from src.indicators import (
    compute_adr_pct,
    compute_anchored_vwap,
    compute_ema,
    compute_relative_strength,
    compute_weekly_ema_extension,
)
from src.models import (
    MarketRegime,
    PortfolioState,
    RegimeSnapshot,
    SetupType,
    TradeSide,
    TradeSignal,
    WatchlistItem,
    WatchlistTier,
)
from src.cli import _is_in_ny_window
from src.notifier import EmailNotifier
from src.pdf_report import generate_daily_pdf
from src.site_builder import build_static_site
from src.portfolio import PortfolioManager
from src.storage import LocalStorageBackend
from src.strategy.regime import evaluate_regime
from src.strategy.risk import compute_equity_and_exposure, compute_trade_sizing
from src.strategy.setups import scan_intraday_setups


def _make_daily(closes: list[float], spread_pct: float = 0.025, vol: float = 8_000_000.0) -> pd.DataFrame:
    dates = pd.bdate_range(end=datetime(2026, 12, 29), periods=len(closes))
    c = np.array(closes, dtype=float)
    o = np.roll(c, 1)
    o[0] = c[0]
    h = np.maximum(o, c) * (1.0 + spread_pct * 0.6)
    l = np.minimum(o, c) * (1.0 - spread_pct * 0.6)
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": np.full(len(c), vol)}, index=dates)


def _make_intraday(bars: list[tuple[float, float, float, float, float]]) -> pd.DataFrame:
    start = datetime(2026, 12, 29, 9, 30)
    idx = pd.DatetimeIndex([start + timedelta(minutes=5 * i) for i in range(len(bars))])
    return pd.DataFrame(bars, columns=["Open", "High", "Low", "Close", "Volume"], index=idx)


def test_indicators_core() -> None:
    closes = [100.0 * (1.005 ** i) for i in range(90)]
    df = _make_daily(closes, spread_pct=0.05)
    ema9 = compute_ema(df["Close"], 9)
    ema21 = compute_ema(df["Close"], 21)
    assert ema9.iloc[-1] > ema21.iloc[-1]

    adr = compute_adr_pct(df, 14).iloc[-1]
    assert adr > 4.0

    avwap = compute_anchored_vwap(df)
    assert not np.isnan(avwap.iloc[-1])

    bench = pd.Series([100.0] * 90, index=df.index)
    rs = compute_relative_strength(df["Close"], bench, lookback=60)
    assert rs > 20.0

    # Parabolik uzama testi
    para_closes = [100.0] * 60 + [100.0 * (1.045 ** i) for i in range(1, 12)]
    _, w_ext = compute_weekly_ema_extension(_make_daily(para_closes), span=9)
    assert w_ext > 15.0


def test_risk_sizing_and_progressive_exposure() -> None:
    settings = Settings(initial_capital=1000.0, base_risk_pct=0.005, chop_risk_pct=0.0025, max_margin_mult=2.0)
    state = PortfolioState(initial_capital=1000.0, cash=1000.0, peak_equity=1000.0)
    sig = TradeSignal(
        ticker="MU",
        side=TradeSide.LONG,
        setup_type=SetupType.PULLBACK_LONG,
        entry_price=100.0,
        stop_price=98.0,  # %2 stop
        stop_pct=2.0,
        adr_pct=5.5,
    )
    # Normal: $1000 * %0.5 = $5 risk / $2 stop = 2.5 hisse ($250 pozisyon = %25)
    shares, risk, err = compute_trade_sizing(state, sig, MarketRegime.BULL_THRUST, settings, {})
    assert err == ""
    assert shares == pytest.approx(2.5, abs=0.01)
    assert risk == pytest.approx(5.0, abs=0.05)

    # CHOP modunda risk %0.25'e iner -> $2.5 risk = 1.25 hisse
    shares_chop, risk_chop, _ = compute_trade_sizing(state, sig, MarketRegime.CHOP, settings, {})
    assert shares_chop == pytest.approx(1.25, abs=0.01)
    assert risk_chop == pytest.approx(2.5, abs=0.05)

    # Drawdown >= %8 ise risk otomatik %0.25'e kısılır
    dd_state = PortfolioState(initial_capital=1000.0, cash=900.0, peak_equity=1000.0)
    _, risk_dd, _ = compute_trade_sizing(dd_state, sig, MarketRegime.BULL_THRUST, settings, {})
    assert risk_dd == pytest.approx(900.0 * 0.0025, abs=0.05)


def test_pullback_long_undercut_and_reclaim_signal() -> None:
    settings = Settings()
    closes = [100.0] * 40 + [100.0 + i * 0.6 for i in range(25)]
    daily_df = _make_daily(closes, spread_pct=0.05)
    last_c = float(daily_df["Close"].iloc[-1])
    ema9 = float(compute_ema(daily_df["Close"], 9).iloc[-1])
    ema21 = float(compute_ema(daily_df["Close"], 21).iloc[-1])

    item = WatchlistItem(
        ticker="MU",
        theme="Semis/Memory",
        tier=WatchlistTier.LEADING,
        price=last_c,
        adr_pct=6.0,
        dollar_vol_m=450.0,
        rs_60d=18.5,
        ema9=ema9,
        ema21=ema21,
        ema50=102.0,
        ema150=95.0,
        avwap_price=ema9,
        dist_ema9_pct=0.2,
        dist_ema21_pct=2.1,
        weekly_ema9_ext_pct=4.5,
    )
    # 5dk bar: ema9 altına sarkıp (undercut) sonra önceki 5dk tepe üstünde kapanış (reclaim)
    intra = _make_intraday([
        (ema9 + 0.4, ema9 + 0.6, ema9 + 0.1, ema9 + 0.2, 100_000),
        (ema9 + 0.2, ema9 + 0.3, ema9 - 0.6, ema9 - 0.2, 120_000),
        (ema9 - 0.2, ema9 + 0.3, ema9 - 0.5, ema9 + 0.1, 140_000),
        (ema9 + 0.1, ema9 + 0.9, ema9 + 0.0, ema9 + 0.8, 180_000),
    ])
    reg = RegimeSnapshot(regime=MarketRegime.BULL_THRUST)
    signals = scan_intraday_setups([item], {"MU": daily_df}, {"MU": intra}, reg, settings)
    assert any(s.ticker == "MU" and s.setup_type == SetupType.PULLBACK_LONG for s in signals)


def test_parabolic_short_signal() -> None:
    settings = Settings()
    closes = [200.0] * 50 + [200.0 * (1.03 ** i) for i in range(1, 12)]
    daily_df = _make_daily(closes, spread_pct=0.025)
    p = float(daily_df["Close"].iloc[-1])

    item = WatchlistItem(
        ticker="GLD",
        theme="Metals/Commodities",
        tier=WatchlistTier.PARABOLIC,
        price=p,
        adr_pct=2.5,
        dollar_vol_m=900.0,
        rs_60d=25.0,
        ema9=p * 0.94,
        ema21=p * 0.88,
        ema50=p * 0.80,
        ema150=p * 0.72,
        avwap_price=p * 0.93,
        dist_ema9_pct=6.0,
        dist_ema21_pct=12.0,
        weekly_ema9_ext_pct=17.8,
        consecutive_up_days=7,
        gap_pct=1.4,
    )
    # Gap-up açılıp ardından ORB aşağı ve VWAP kaybı
    intra = _make_intraday([
        (p * 1.005, p * 1.008, p * 0.998, p * 1.002, 200_000),
        (p * 1.002, p * 1.004, p * 0.997, p * 0.999, 190_000),
        (p * 0.999, p * 1.001, p * 0.996, p * 0.997, 210_000),
        (p * 0.997, p * 0.998, p * 0.990, p * 0.992, 300_000),
    ])
    reg = RegimeSnapshot(regime=MarketRegime.BULL_THRUST)
    signals = scan_intraday_setups([item], {"GLD": daily_df}, {"GLD": intra}, reg, settings)
    assert any(s.ticker == "GLD" and s.setup_type == SetupType.PARABOLIC_SHORT for s in signals)


def test_partial_trim_at_3_5r_and_eod_9ema_exit() -> None:
    settings = Settings(slippage_pct=0.0, partial_trim_r=3.5, partial_trim_fraction=0.15)
    pm = PortfolioManager(settings)
    state = PortfolioState(initial_capital=1000.0, cash=1000.0, peak_equity=1000.0)
    sig = TradeSignal(
        ticker="NVDA",
        side=TradeSide.LONG,
        setup_type=SetupType.PULLBACK_LONG,
        entry_price=100.0,
        stop_price=98.0,  # 1R = $2
        stop_pct=2.0,
        adr_pct=5.5,
    )
    pos = pm.open_position(state, sig, shares=10.0, risk_dollars=20.0, timestamp_iso="2026-12-28T15:00:00Z", bar_date="2026-12-28")
    assert state.cash == pytest.approx(0.0, abs=0.01)

    # Fiyat +3.5R hedefine ($107) vuruyor -> 1.5 hisse (%15) satılır, stop -> $100
    intra_hit = _make_intraday([(105.0, 107.5, 104.8, 107.0, 100_000)])
    events = pm.manage_intraday_positions(state, {"NVDA": intra_hit}, "2026-12-29T15:00:00Z", "2026-12-29")
    assert len(events) == 1
    assert events[0].is_partial is True
    assert events[0].realized_r == pytest.approx(3.5, abs=0.05)
    assert pos.trimmed_partial is True
    assert pos.shares == pytest.approx(8.5, abs=0.01)
    assert pos.current_stop == pytest.approx(100.0, abs=0.01)

    # Gün sonu kapanışı 9 EMA altına kırılıyor -> kalan 8.5 hisse kapatılıyor
    daily_drop = _make_daily([108.0] * 15 + [103.0])
    eod_events = pm.manage_eod_trailing_exits(state, {"NVDA": daily_drop}, "2026-12-29T21:00:00Z", "2026-12-29")
    assert len(eod_events) == 1
    assert eod_events[0].shares_closed == pytest.approx(8.5, abs=0.01)
    assert len(state.positions) == 0


def test_local_storage_roundtrip(tmp_path: Path) -> None:
    store = LocalStorageBackend(str(tmp_path))
    state = store.load_state(initial_capital=1000.0)
    state.cash = 1042.55
    store.save_state(state)
    loaded = store.load_state(initial_capital=1000.0)
    assert loaded.cash == pytest.approx(1042.55, abs=0.01)


def test_fastapi_health_and_auth() -> None:
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "reports_available" in body
    assert "telegram_configured" not in body

    r_unauth = client.post("/jobs/premarket-scan")
    assert r_unauth.status_code == 401


def test_email_notifier_builds_turkish_pdf_attachment() -> None:
    notifier = EmailNotifier(
        smtp_host="smtp.gmail.com",
        smtp_port=587,
        smtp_user="test@example.com",
        smtp_app_password="dummy-app-password",
        email_to="test@example.com",
    )
    assert notifier.configured is True
    msg = notifier.build_message(
        subject="Martin Luk Günlük Rapor — Türkçe Test",
        html_body="<p>Güncel durum: <b>ğüşiöç İĞÜŞÖÇ</b></p>",
        pdf_bytes=b"%PDF-1.4 sample content",
        pdf_filename="demo_daily_report.pdf",
    )
    assert msg["To"] == "test@example.com"
    assert msg["From"] == "test@example.com"
    attachments = list(msg.iter_attachments())
    assert len(attachments) == 1
    assert attachments[0].get_content_type() == "application/pdf"
    assert attachments[0].get_filename() == "demo_daily_report.pdf"


def test_turkish_educational_pdf_generation(tmp_path: Path) -> None:
    settings = Settings(storage_backend="local", local_data_dir=str(tmp_path))
    engine = TradingEngine(settings)
    res = engine.run_demo_simulation()
    assert res["status"] == "ok"
    daily_pdf = Path(res["daily_report_path"])
    monthly_pdf = Path(res["monthly_report_path"])
    assert daily_pdf.exists()
    assert monthly_pdf.exists()
    raw = daily_pdf.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert len(raw) > 25_000
    assert monthly_pdf.read_bytes().startswith(b"%PDF-")


def test_storage_list_and_read_reports_and_traversal_block(tmp_path: Path) -> None:
    store = LocalStorageBackend(str(tmp_path))
    store.save_report_bytes("martin_luk_daily_2026-12-29.pdf", b"%PDF-1.4 daily")
    store.save_report_bytes("martin_luk_monthly_2026-12.pdf", b"%PDF-1.4 monthly")

    reports = store.list_reports()
    names = [r["filename"] for r in reports]
    assert "martin_luk_daily_2026-12-29.pdf" in names
    assert "martin_luk_monthly_2026-12.pdf" in names
    assert store.read_report_bytes("martin_luk_daily_2026-12-29.pdf") == b"%PDF-1.4 daily"
    assert store.read_report_bytes("nonexistent.pdf") is None

    with pytest.raises(ValueError):
        store.read_report_bytes("../secret.pdf")
    with pytest.raises(ValueError):
        store.save_report_bytes("sub/evil.pdf", b"%PDF")


def test_web_dashboard_and_pdf_viewer_with_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASHBOARD_PASSWORD", "testpass")
    get_settings.cache_clear()
    try:
        engine = TradingEngine(get_settings())
        res = engine.run_demo_simulation()
        assert res["status"] == "ok"

        client = TestClient(app)

        # Şifresiz erişim reddedilmeli
        assert client.get("/").status_code == 401
        assert client.get("/api/status").status_code == 401
        assert client.get("/reports/demo_daily_report.pdf").status_code == 401

        # Basic Auth ile panel ve PDF görüntüleyici açılmalı
        auth = ("martin", "testpass")
        r_dash = client.get("/", auth=auth)
        assert r_dash.status_code == 200
        assert "Martin Luk Sanal Trade Paneli" in r_dash.text
        assert "demo_daily_report.pdf" in r_dash.text
        assert "Tarayıcıda Aç" in r_dash.text

        r_api = client.get("/api/status", auth=auth)
        assert r_api.status_code == 200
        assert len(r_api.json()["reports"]) >= 2

        r_pdf = client.get("/reports/demo_daily_report.pdf", auth=auth)
        assert r_pdf.status_code == 200
        assert r_pdf.headers["content-type"] == "application/pdf"
        assert "inline;" in r_pdf.headers["content-disposition"]
        assert r_pdf.content.startswith(b"%PDF-")

        r_dl = client.get("/reports/demo_daily_report.pdf?download=1", auth=auth)
        assert r_dl.status_code == 200
        assert "attachment;" in r_dl.headers["content-disposition"]

        # Geçersiz / path traversal engeli
        r_bad = client.get("/reports/..%2Fsecret.pdf", auth=auth)
        assert r_bad.status_code in (400, 404)
        r_missing = client.get("/reports/yok.pdf", auth=auth)
        assert r_missing.status_code == 404
    finally:
        get_settings.cache_clear()


def test_static_site_builder(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    docs_dir = tmp_path / "docs"
    settings = Settings(storage_backend="local", local_data_dir=str(data_dir))
    store = LocalStorageBackend(str(data_dir))
    state = store.load_state(initial_capital=1000.0)
    state.mode = "live"
    store.save_state(state)
    store.save_report_bytes("martin_luk_daily_2026-12-29.pdf", b"%PDF-1.4 live report")

    res = build_static_site(settings, docs_dir=str(docs_dir))
    assert res["status"] == "ok"
    assert res["reports_published"] == 1
    assert (docs_dir / ".nojekyll").exists()
    assert (docs_dir / "index.html").exists()
    assert (docs_dir / "status.json").exists()
    assert (docs_dir / "assets" / "equity_curve.png").exists()
    assert (docs_dir / "reports" / "martin_luk_daily_2026-12-29.pdf").exists()

    html_text = (docs_dir / "index.html").read_text(encoding="utf-8")
    assert "Martin Luk Sanal Trade Paneli" in html_text
    assert "martin_luk_daily_2026-12-29.pdf" in html_text
    assert "Tarayıcıda Aç" in html_text


def test_ny_dst_post_close_window() -> None:
    # Salı 16:15 NY -> kabul edilmeli
    ok, _ = _is_in_ny_window((16, 5), (17, 55), now_override=datetime(2026, 12, 29, 16, 15))
    assert ok is True
    # Salı 16:51 NY (GitHub Actions gecikmesi) -> kabul edilmeli
    ok_delay, _ = _is_in_ny_window((16, 5), (17, 55), now_override=datetime(2026, 12, 29, 16, 51))
    assert ok_delay is True
    # Salı 15:15 NY (diğer DST cron saati) -> atlanmalı
    ok_early, _ = _is_in_ny_window((16, 5), (17, 55), now_override=datetime(2026, 12, 29, 15, 15))
    assert ok_early is False
    # Salı 18:10 NY -> pencere dışı, atlanmalı
    ok_late, _ = _is_in_ny_window((16, 5), (17, 55), now_override=datetime(2026, 12, 29, 18, 10))
    assert ok_late is False
    # Cumartesi 16:15 NY -> hafta sonu, atlanmalı
    ok_sat, _ = _is_in_ny_window((16, 5), (17, 55), now_override=datetime(2026, 12, 26, 16, 15))
    assert ok_sat is False


def test_narrow_breadth_divergence_triggers_chop() -> None:
    # QQQ ve IWM 50 EMA üstünde, ancak evrenin sadece %25'i (1/4) 50 EMA üstünde -> CHOP (çift yönlü mod)
    bull = _make_daily([100.0 + i * 0.5 for i in range(60)])
    bear = _make_daily([150.0 - i * 0.6 for i in range(60)])
    universe = {"LEAD": bull, "LAG1": bear, "LAG2": bear, "LAG3": bear}
    snap = evaluate_regime(bull, bull, universe, [])
    assert snap.pct_above_ema50 < 35.0
    assert snap.regime == MarketRegime.CHOP
