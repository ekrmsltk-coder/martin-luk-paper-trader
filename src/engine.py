"""Ana Orkestrasyon Motoru — Tarama, Gün İçi İşlem, EOD Yönetim, Gece 00:00 Raporu ve Demo."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.ai_analyst import GeminiAnalyst
from src.config import (
    BENCHMARK_TICKERS,
    DEFAULT_UNIVERSE,
    Settings,
    TICKER_TO_THEME,
)
from src.market_data import MarketDataProvider
from src.models import (
    ClosedTrade,
    MarketRegime,
    PortfolioState,
    Position,
    SetupType,
    TradeSide,
    TradeSignal,
    WatchlistItem,
    WatchlistTier,
    utc_now_iso,
)
from src.notifier import EmailNotifier
from src.pdf_report import generate_daily_pdf, generate_monthly_pdf
from src.portfolio import PortfolioManager
from src.storage import StorageBackend, get_storage
from src.strategy.regime import evaluate_regime
from src.strategy.risk import compute_equity_and_exposure, compute_trade_sizing
from src.strategy.scanner import build_watchlist
from src.strategy.setups import scan_intraday_setups

logger = logging.getLogger(__name__)


def _today_ny_str() -> str:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    except Exception:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _today_ist_str() -> str:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d")
    except Exception:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class TradingEngine:
    """Tüm Martin Luk sanal ticaret döngüsünü yöneten sınıf."""

    def __init__(
        self,
        settings: Settings,
        storage: Optional[StorageBackend] = None,
        market_data: Optional[MarketDataProvider] = None,
        ai_analyst: Optional[GeminiAnalyst] = None,
        notifier: Optional[EmailNotifier] = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or get_storage(settings)
        self.market_data = market_data or MarketDataProvider()
        self.portfolio = PortfolioManager(settings)
        self.ai = ai_analyst or GeminiAnalyst(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            use_vertex_ai=settings.use_vertex_ai,
            gcp_project=settings.gcp_project,
            gcp_location=settings.gcp_location,
        )
        self.notifier = notifier or EmailNotifier(
            smtp_host=settings.smtp_host,
            smtp_port=settings.smtp_port,
            smtp_user=settings.smtp_user,
            smtp_app_password=settings.smtp_app_password,
            email_to=settings.email_to,
        )

    def _collect_prices(
        self, daily_map: Dict[str, pd.DataFrame], intraday_map: Optional[Dict[str, pd.DataFrame]] = None
    ) -> Dict[str, float]:
        prices: Dict[str, float] = {}
        for t, df in daily_map.items():
            if df is not None and not df.empty:
                prices[t] = round(float(df["Close"].iloc[-1]), 4)
        if intraday_map:
            for t, df in intraday_map.items():
                if df is not None and not df.empty:
                    prices[t] = round(float(df["Close"].iloc[-1]), 4)
        return prices

    def run_premarket_scan(self) -> Dict[str, Any]:
        """Açılış öncesi (09:00 NY) piyasa rejimi ve 3 kademeli izleme listesini yeniler."""
        state = self.storage.load_state(self.settings.initial_capital)
        all_tickers = list(dict.fromkeys(BENCHMARK_TICKERS + DEFAULT_UNIVERSE))
        daily_map = self.market_data.fetch_daily_bars(all_tickers, period="1y")

        qqq_df = daily_map.get("QQQ")
        iwm_df = daily_map.get("IWM")
        universe_daily = {t: daily_map[t] for t in DEFAULT_UNIVERSE if t in daily_map}

        regime_snap = evaluate_regime(qqq_df, iwm_df, universe_daily, state.closed_trades)
        watchlist = build_watchlist(universe_daily, qqq_df, TICKER_TO_THEME, self.settings)

        state.last_regime = regime_snap
        state.watchlist = watchlist
        state.last_prices.update(self._collect_prices(daily_map))
        self.storage.save_state(state)

        counts = {tier.value: sum(1 for w in watchlist if w.tier == tier) for tier in WatchlistTier}
        logger.info("Premarket tarama tamamlandı: Rejim=%s, Listeler=%s", regime_snap.regime.value, counts)
        return {
            "status": "ok",
            "regime": regime_snap.regime.value,
            "summary_tr": regime_snap.summary_tr,
            "watchlist_counts": counts,
            "top_leaders": [w.ticker for w in watchlist if w.tier == WatchlistTier.LEADING][:8],
            "parabolic": [w.ticker for w in watchlist if w.tier == WatchlistTier.PARABOLIC][:6],
        }

    def run_intraday_tick(self) -> Dict[str, Any]:
        """Her 5 dakikada bir çalışır: açık pozisyonları yönetir ve yeni sinyalleri yürütür."""
        state = self.storage.load_state(self.settings.initial_capital)
        now_iso = utc_now_iso()
        bar_date = _today_ny_str()

        # İzleme listesi boşsa önce premarket tarama çalıştır
        if not state.watchlist or state.last_regime is None:
            self.run_premarket_scan()
            state = self.storage.load_state(self.settings.initial_capital)

        focus_tickers = list(
            dict.fromkeys(
                [p.ticker for p in state.positions]
                + [w.ticker for w in state.watchlist if w.tier in (WatchlistTier.LEADING, WatchlistTier.PARABOLIC, WatchlistTier.LAGGING)][:35]
            )
        )
        if not focus_tickers:
            return {"status": "ok", "message": "Taranacak aktif hisse yok."}

        daily_map = self.market_data.fetch_daily_bars(focus_tickers + BENCHMARK_TICKERS, period="6mo")
        intraday_map = self.market_data.fetch_intraday_bars(focus_tickers, interval="5m", period="5d")
        prices = self._collect_prices(daily_map, intraday_map)
        state.last_prices.update(prices)

        # 1) Açık pozisyon yönetimi (Stop-loss + %15 @ +3.5R kısmi kâr)
        closed_events = self.portfolio.manage_intraday_positions(state, intraday_map, now_iso, bar_date)
        for ev in closed_events:
            ev.ai_lesson_tr = self.ai.analyze_closed_trade(ev, state.last_regime)
            if self.settings.notify_on_trade:
                emoji = "✅" if ev.realized_pnl > 0 else "🛑"
                self.notifier.send_email(
                    subject=f"{emoji} Martin Luk İşlem Kapandı: {ev.ticker} ({ev.realized_r:+.2f}R)",
                    html_body=(
                        f"<h3>{emoji} {ev.ticker} ({ev.side.value}) — {ev.exit_reason}</h3>"
                        f"<p>K/Z: <b>${ev.realized_pnl:+.2f} ({ev.realized_r:+.2f}R)</b><br/>"
                        f"Giriş: ${ev.entry_price:.2f} &rarr; Çıkış: ${ev.exit_price:.2f}</p>"
                        f"<p><i>{ev.ai_lesson_tr}</i></p>"
                    ),
                )

        # 2) Yeni sinyal taraması
        opened_positions: List[Position] = []
        skipped: List[str] = []
        regime_snap = state.last_regime
        if regime_snap is not None:
            signals = scan_intraday_setups(state.watchlist, daily_map, intraday_map, regime_snap, self.settings)
            for sig in signals:
                if state.reentry_used_today.get(sig.ticker, 0) > self.settings.max_reentries_per_ticker_day:
                    skipped.append(f"{sig.ticker}: günlük re-entry limiti dolu")
                    continue
                shares, risk_dollars, reject = compute_trade_sizing(
                    state, sig, regime_snap.regime, self.settings, prices
                )
                if shares <= 0:
                    skipped.append(f"{sig.ticker}: {reject}")
                    continue
                ai_note = self.ai.analyze_trade_entry(sig, regime_snap)
                pos = self.portfolio.open_position(
                    state, sig, shares, risk_dollars, now_iso, bar_date, ai_entry_note_tr=ai_note
                )
                opened_positions.append(pos)
                if self.settings.notify_on_trade:
                    self.notifier.send_email(
                        subject=f"🚀 Martin Luk Yeni {pos.side.value}: {pos.ticker} ({pos.setup_type.value})",
                        html_body=(
                            f"<h3>🚀 YENİ {pos.side.value}: {pos.ticker} ({pos.setup_type.value})</h3>"
                            f"<p>Giriş: <b>${pos.entry_price:.2f}</b> | Stop: <b>${pos.initial_stop:.2f}</b> | Risk: <b>${pos.risk_dollars:.2f}</b></p>"
                            f"<p><i>{ai_note}</i></p>"
                        ),
                    )

        equity = self.portfolio.mark_to_market(state, prices)
        self.storage.save_state(state)

        return {
            "status": "ok",
            "equity": round(equity, 2),
            "closed_events": len(closed_events),
            "opened_positions": [p.ticker for p in opened_positions],
            "skipped": skipped[:8],
            "open_count": len(state.positions),
        }

    def run_eod_manage(self) -> Dict[str, Any]:
        """Gün sonu (15:55 NY): 9 EMA kapanış bazlı trailing stop + short ödünç maliyeti."""
        state = self.storage.load_state(self.settings.initial_capital)
        now_iso = utc_now_iso()
        bar_date = _today_ny_str()

        pos_tickers = [p.ticker for p in state.positions]
        daily_map = self.market_data.fetch_daily_bars(pos_tickers + BENCHMARK_TICKERS, period="6mo") if pos_tickers else {}
        prices = self._collect_prices(daily_map)
        state.last_prices.update(prices)

        closed_events = self.portfolio.manage_eod_trailing_exits(state, daily_map, now_iso, bar_date)
        for ev in closed_events:
            ev.ai_lesson_tr = self.ai.analyze_closed_trade(ev, state.last_regime)
            if self.settings.notify_on_trade:
                self.notifier.send_email(
                    subject=f"🔔 Martin Luk EOD Çıkış: {ev.ticker} ({ev.realized_r:+.2f}R)",
                    html_body=(
                        f"<h3>🔔 EOD ÇIKIŞ: {ev.ticker} — {ev.exit_reason}</h3>"
                        f"<p>K/Z: <b>${ev.realized_pnl:+.2f} ({ev.realized_r:+.2f}R)</b></p>"
                        f"<p><i>{ev.ai_lesson_tr}</i></p>"
                    ),
                )

        equity = self.portfolio.mark_to_market(state, prices)
        self.storage.save_state(state)
        return {"status": "ok", "equity": round(equity, 2), "eod_closed": [t.ticker for t in closed_events]}

    def run_midnight_report(self, report_date: Optional[str] = None) -> Dict[str, Any]:
        """Gece 00:00 TSİ raporu: Snapshot + Gemini koçluk notu + Grafikli PDF + e-posta (Gmail) gönderimi."""
        state = self.storage.load_state(self.settings.initial_capital)
        date_str = report_date or _today_ny_str()
        ist_date = _today_ist_str()

        today_closed = [t for t in state.closed_trades if t.exit_bar_date == date_str]
        opened_today = [p for p in state.positions if p.entry_bar_date == date_str]
        chart_tickers = list(dict.fromkeys([t.ticker for t in today_closed] + [p.ticker for p in state.positions]))

        daily_map = self.market_data.fetch_daily_bars(chart_tickers, period="6mo") if chart_tickers else {}
        intraday_map = self.market_data.fetch_intraday_bars(chart_tickers, interval="5m", period="5d") if chart_tickers else {}
        prices = dict(state.last_prices)
        prices.update(self._collect_prices(daily_map, intraday_map))

        regime = state.last_regime.regime if state.last_regime else MarketRegime.CHOP
        snapshot = self.portfolio.record_daily_snapshot(state, prices, regime, date_str)
        ai_summary = self.ai.write_daily_coaching_summary(state, snapshot, today_closed, state.watchlist)
        snapshot.notes_tr = ai_summary

        pdf_bytes = generate_daily_pdf(
            state=state,
            snapshot=snapshot,
            today_trades=today_closed,
            opened_today=opened_today,
            daily_map=daily_map,
            intraday_map=intraday_map,
            ai_summary_tr=ai_summary,
        )
        filename = f"martin_luk_daily_{date_str}.pdf"
        report_path = self.storage.save_report_bytes(filename, pdf_bytes)
        self.storage.save_state(state)

        html_summary = (
            f"<h2>📊 Martin Luk Günlük Seans Raporu ({date_str})</h2>"
            f"<p><b>Özsermaye:</b> ${snapshot.equity:.2f} (Toplam: {snapshot.cumulative_return_pct:+.2f}%)<br/>"
            f"<b>Günlük K/Z:</b> ${snapshot.daily_pnl:+.2f} ({snapshot.daily_return_pct:+.2f}%)<br/>"
            f"<b>Win Rate:</b> %{snapshot.win_rate:.1f} | <b>Ort. R:</b> {snapshot.avg_r:+.2f}R | <b>Rejim:</b> {snapshot.regime.value}<br/>"
            f"<b>Bugün Kapanan:</b> {len(today_closed)} | <b>Açık Pozisyon:</b> {snapshot.open_count}</p>"
            f"<hr/><p><b>Gemini AI Günlük Koçluk Notu:</b><br/>{ai_summary}</p>"
            f"<p><small>Grafikli Türkçe eğitici PDF raporu bu e-postaya eklenmiştir ({filename}).</small></p>"
        )
        self.notifier.send_email(
            subject=f"📊 Martin Luk Günlük Rapor ({date_str}) — ${snapshot.equity:.2f} ({snapshot.daily_return_pct:+.2f}%)",
            html_body=html_summary,
            pdf_bytes=pdf_bytes,
            pdf_filename=filename,
        )

        return {
            "status": "ok",
            "date": date_str,
            "equity": snapshot.equity,
            "daily_return_pct": snapshot.daily_return_pct,
            "report_path": report_path,
            "pdf_size_bytes": len(pdf_bytes),
        }

    def run_monthly_report(self) -> Dict[str, Any]:
        """30 günlük toplu Eğitim & Performans Kitapçığı PDF'i üretir ve e-posta (Gmail) ile gönderir."""
        state = self.storage.load_state(self.settings.initial_capital)
        ai_monthly = self.ai.write_monthly_coaching_summary(state)
        pdf_bytes = generate_monthly_pdf(state, ai_monthly)
        filename = f"martin_luk_monthly_{_today_ist_str()}.pdf"
        report_path = self.storage.save_report_bytes(filename, pdf_bytes)
        self.notifier.send_email(
            subject=f"📘 Martin Luk 1 Aylık Eğitim & Performans Kitapçığı ({_today_ist_str()})",
            html_body=(
                f"<h2>📘 Martin Luk 1 Aylık Eğitim &amp; Performans Kitapçığı</h2>"
                f"<p>{ai_monthly}</p>"
                f"<p><small>Detaylı aylık kitapçık PDF olarak ektedir ({filename}).</small></p>"
            ),
            pdf_bytes=pdf_bytes,
            pdf_filename=filename,
        )
        return {"status": "ok", "report_path": report_path, "pdf_size_bytes": len(pdf_bytes)}

    def run_demo_simulation(self) -> Dict[str, Any]:
        """
        Çevrimdışı / anlık doğrulama için sentetik fakat gerçekçi bir 10 günlük Martin Luk
        simülasyonu çalıştırır ve örnek grafikli Türkçe eğitici PDF üretir.
        """
        rng = np.random.default_rng(42)

        def make_daily(base: float, drift: float, vol: float, n: int = 90) -> pd.DataFrame:
            dates = pd.bdate_range(end=datetime.now().date(), periods=n)
            closes = [base]
            for _ in range(n - 1):
                closes.append(max(5.0, closes[-1] * (1.0 + drift + rng.normal(0, vol))))
            closes_arr = np.array(closes)
            opens = closes_arr * (1.0 + rng.normal(0, vol * 0.35, n))
            highs = np.maximum(opens, closes_arr) * (1.0 + np.abs(rng.normal(0, vol * 0.7, n)))
            lows = np.minimum(opens, closes_arr) * (1.0 - np.abs(rng.normal(0, vol * 0.7, n)))
            vols = rng.integers(3_000_000, 12_000_000, n).astype(float)
            return pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes_arr, "Volume": vols}, index=dates)

        def make_intraday(ref: float, trend: float, n: int = 36) -> pd.DataFrame:
            start = datetime.now().replace(hour=9, minute=30, second=0, microsecond=0)
            idx = [start + timedelta(minutes=5 * i) for i in range(n)]
            closes = [ref * (1.0 - 0.008 if trend > 0 else 1.0 + 0.008)]
            for i in range(n - 1):
                step = trend if i > 8 else -trend * 0.8
                closes.append(closes[-1] * (1.0 + step + rng.normal(0, 0.0022)))
            c = np.array(closes)
            o = np.roll(c, 1)
            o[0] = c[0]
            h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0, 0.002, n)))
            l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0, 0.002, n)))
            v = rng.integers(50_000, 250_000, n).astype(float)
            return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}, index=pd.DatetimeIndex(idx))

        daily_map = {
            "QQQ": make_daily(500.0, 0.0022, 0.011),
            "IWM": make_daily(225.0, 0.0018, 0.013),
            "MU": make_daily(110.0, 0.0065, 0.025),
            "NVDA": make_daily(130.0, 0.0055, 0.024),
            "GLD": make_daily(250.0, 0.0075, 0.012),
            "SMCI": make_daily(65.0, -0.0045, 0.032),
        }
        # GLD son 6 gün parabolik koşu efekti
        for i in range(-6, 0):
            daily_map["GLD"].iloc[i, daily_map["GLD"].columns.get_loc("Close")] = daily_map["GLD"]["Close"].iloc[i - 1] * 1.028
            daily_map["GLD"].iloc[i, daily_map["GLD"].columns.get_loc("High")] = daily_map["GLD"]["Close"].iloc[i] * 1.01
            daily_map["GLD"].iloc[i, daily_map["GLD"].columns.get_loc("Low")] = daily_map["GLD"]["Close"].iloc[i - 1] * 1.005

        mu_p = round(float(daily_map["MU"]["Close"].iloc[-1]), 2)
        gld_p = round(float(daily_map["GLD"]["Close"].iloc[-1]), 2)
        nvda_p = round(float(daily_map["NVDA"]["Close"].iloc[-1]), 2)
        smci_p = round(float(daily_map["SMCI"]["Close"].iloc[-1]), 2)

        intraday_map = {
            "MU": make_intraday(mu_p, 0.0018),
            "GLD": make_intraday(gld_p, -0.0016),
            "NVDA": make_intraday(nvda_p, 0.0012),
            "SMCI": make_intraday(smci_p, -0.0015),
        }

        state = PortfolioState(
            initial_capital=self.settings.initial_capital,
            cash=self.settings.initial_capital,
            peak_equity=self.settings.initial_capital,
            mode="demo",
        )
        regime_snap = evaluate_regime(
            daily_map["QQQ"],
            daily_map["IWM"],
            {k: v for k, v in daily_map.items() if k not in ("QQQ", "IWM")},
            [],
        )
        state.last_regime = regime_snap
        state.watchlist = build_watchlist(
            {k: v for k, v in daily_map.items() if k not in ("QQQ", "IWM")},
            daily_map["QQQ"],
            TICKER_TO_THEME,
            self.settings,
        )

        # Örnek 10 günlük sermaye geçmişi (gerçekçi düşük win rate + yüksek R asimetrisi)
        base_dates = pd.bdate_range(end=datetime.now().date(), periods=10)
        eq_path = [1000.0, 995.1, 990.4, 1004.8, 1000.2, 1018.5, 1014.0, 1010.1, 1039.6, 1068.4]
        for i, (dt, eq) in enumerate(zip(base_dates[:-1], eq_path[:-1])):
            d_str = dt.strftime("%Y-%m-%d")
            prev = self.settings.initial_capital if i == 0 else eq_path[i - 1]
            state.daily_snapshots.append(
                self.portfolio.record_daily_snapshot(
                    PortfolioState(initial_capital=1000.0, cash=eq, peak_equity=max(eq_path[: i + 1])),
                    {},
                    regime_snap.regime,
                    d_str,
                )
            )
            state.daily_snapshots[-1].equity = eq
            state.daily_snapshots[-1].daily_pnl = round(eq - prev, 2)
            state.daily_snapshots[-1].daily_return_pct = round((eq / prev - 1) * 100, 2)
            state.daily_snapshots[-1].cumulative_return_pct = round((eq / 1000.0 - 1) * 100, 2)

        today_str = base_dates[-1].strftime("%Y-%m-%d")
        now_iso = utc_now_iso()

        # Demo İşlem 1: MU Pullback Long -> +6.8R kazanan
        mu_sig = TradeSignal(
            ticker="MU",
            theme="Semis/Memory",
            side=TradeSide.LONG,
            setup_type=SetupType.PULLBACK_LONG,
            entry_price=mu_p,
            stop_price=round(mu_p * 0.985, 2),
            stop_pct=1.5,
            adr_pct=5.4,
            checklist={
                "1_Piyasa_Rejimi": True,
                "2_Sektor_Tema": True,
                "3_Likidite_ADR": True,
                "4_Gunluk_Yapi_EMA_AVWAP": True,
                "5_Gunici_Tetik_Dar_Stop": True,
            },
            thesis_tr="Lider bellek hissesi MU, yükselen 9 EMA ve AVWAP kesişimine çekildikten sonra 5dk Undercut & Reclaim tetiği verdi.",
        )
        mu_pos = self.portfolio.open_position(state, mu_sig, shares=3.2, risk_dollars=5.0, timestamp_iso=now_iso, bar_date=today_str)
        mu_close = self.portfolio._close_shares(
            state,
            mu_pos,
            shares_to_close=3.2,
            raw_exit_price=round(mu_p * 1.102, 2),
            timestamp_iso=now_iso,
            bar_date=today_str,
            exit_reason="Günlük Kapanış 9 EMA Altında (Trailing Exit)",
        )
        state.positions.remove(mu_pos)
        mu_close.ai_lesson_tr = self.ai.analyze_closed_trade(mu_close, regime_snap)

        # Demo İşlem 2: SMCI Broken Leader Short -> -1.0R küçük stop
        smci_sig = TradeSignal(
            ticker="SMCI",
            theme="Semis/Memory",
            side=TradeSide.SHORT,
            setup_type=SetupType.BROKEN_LEADER_SHORT,
            entry_price=smci_p,
            stop_price=round(smci_p * 1.018, 2),
            stop_pct=1.8,
            adr_pct=6.8,
            checklist={
                "1_Piyasa_Rejimi": False,
                "2_Sektor_Tema": True,
                "3_Likidite_ADR": True,
                "4_Gunluk_Yapi_EMA_AVWAP": True,
                "5_Gunici_Tetik_Dar_Stop": True,
            },
            thesis_tr="50 EMA altında düşen 9 EMA direncine zayıf tepki sonrası 5dk önceki dip kırılımıyla deneme (probing) short'u.",
        )
        smci_pos = self.portfolio.open_position(state, smci_sig, shares=4.5, risk_dollars=5.0, timestamp_iso=now_iso, bar_date=today_str)
        smci_close = self.portfolio._close_shares(
            state,
            smci_pos,
            shares_to_close=4.5,
            raw_exit_price=round(smci_p * 1.018, 2),
            timestamp_iso=now_iso,
            bar_date=today_str,
            exit_reason="Initial Stop-Loss",
        )
        state.positions.remove(smci_pos)
        smci_close.ai_lesson_tr = self.ai.analyze_closed_trade(smci_close, regime_snap)

        # Demo İşlem 3: GLD Parabolic Short -> açık pozisyon
        gld_sig = TradeSignal(
            ticker="GLD",
            theme="Metals/Commodities",
            side=TradeSide.SHORT,
            setup_type=SetupType.PARABOLIC_SHORT,
            entry_price=gld_p,
            stop_price=round(gld_p * 1.012, 2),
            stop_pct=1.2,
            adr_pct=2.4,
            checklist={
                "1_Piyasa_Rejimi": True,
                "2_Sektor_Tema": True,
                "3_Likidite_ADR": True,
                "4_Gunluk_Yapi_EMA_AVWAP": True,
                "5_Gunici_Tetik_Dar_Stop": True,
            },
            thesis_tr="6 ardışık yükseliş günü sonrası haftalık 9 EMA'dan parabolik kopma. Açılış gap-up tükenmesi ve 5dk VWAP kaybıyla dar stoplu short.",
        )
        gld_pos = self.portfolio.open_position(
            state,
            gld_sig,
            shares=1.4,
            risk_dollars=5.0,
            timestamp_iso=now_iso,
            bar_date=today_str,
            ai_entry_note_tr=self.ai.analyze_trade_entry(gld_sig, regime_snap),
        )
        gld_pos.last_price = round(gld_p * 0.985, 2)

        # Cash ve equity uyumunu gerçek demo bakiyesine bağla
        prices = {"MU": mu_p, "GLD": gld_pos.last_price, "NVDA": nvda_p, "SMCI": smci_p}
        state.last_prices = prices
        state.cash = round(1000.0 + mu_close.realized_pnl + smci_close.realized_pnl + gld_pos.shares * gld_pos.entry_price, 2)
        snap = self.portfolio.record_daily_snapshot(state, prices, regime_snap.regime, today_str)
        ai_summary = self.ai.write_daily_coaching_summary(state, snap, [mu_close, smci_close], state.watchlist)
        snap.notes_tr = ai_summary

        pdf_bytes = generate_daily_pdf(
            state=state,
            snapshot=snap,
            today_trades=[mu_close, smci_close],
            opened_today=[gld_pos],
            daily_map=daily_map,
            intraday_map=intraday_map,
            ai_summary_tr=ai_summary,
        )
        report_path = self.storage.save_report_bytes("demo_daily_report.pdf", pdf_bytes)
        monthly_bytes = generate_monthly_pdf(state, self.ai.write_monthly_coaching_summary(state))
        monthly_path = self.storage.save_report_bytes("demo_monthly_report.pdf", monthly_bytes)

        return {
            "status": "ok",
            "mode": "demo",
            "equity": snap.equity,
            "daily_report_path": report_path,
            "daily_pdf_bytes": len(pdf_bytes),
            "monthly_report_path": monthly_path,
            "monthly_pdf_bytes": len(monthly_bytes),
        }
