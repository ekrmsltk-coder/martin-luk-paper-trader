"""Katman 5: Gün İçi Tetik ve 4 Martin Luk Kurulumu (Pullback, EP/Tight, Parabolic Short, Broken Leader Short)."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from src.config import Settings
from src.indicators import compute_ema, compute_intraday_vwap
from src.models import (
    MarketRegime,
    RegimeSnapshot,
    SetupType,
    TradeSide,
    TradeSignal,
    WatchlistItem,
    WatchlistTier,
)


def _last_session_bars(intraday_df: pd.DataFrame) -> pd.DataFrame:
    """5m veriden sadece son işlem gününün barlarını ayırır."""
    if intraday_df is None or intraday_df.empty:
        return pd.DataFrame()
    idx = intraday_df.index
    if not isinstance(idx, pd.DatetimeIndex):
        idx = pd.to_datetime(idx)
        intraday_df = intraday_df.copy()
        intraday_df.index = idx
    last_date = idx[-1].date()
    return intraday_df[idx.date == last_date].copy()


def _valid_stop_distance(entry: float, stop: float, adr_pct: float, settings: Settings, is_commodity: bool = False) -> tuple[bool, float]:
    """Stop mesafesinin %0,8-%2,5 ve yarım ADR kuralına uygunluğunu denetler."""
    if entry <= 0 or stop <= 0:
        return False, 0.0
    dist_pct = abs(entry - stop) / entry
    max_allowed = settings.max_stop_pct if is_commodity else min(settings.max_stop_pct, max(0.012, (adr_pct / 100.0) * 0.5))
    return settings.min_stop_pct <= dist_pct <= max_allowed, dist_pct


def scan_intraday_setups(
    watchlist: List[WatchlistItem],
    daily_map: Dict[str, pd.DataFrame],
    intraday_map: Dict[str, pd.DataFrame],
    regime_snap: RegimeSnapshot,
    settings: Settings,
) -> List[TradeSignal]:
    """
    Tüm izleme listesi için 4 Martin Luk kurulumunu gün içi 5dk barlarla tarar.
    """
    signals: List[TradeSignal] = []
    regime = regime_snap.regime

    for item in watchlist:
        t = item.ticker
        intra_all = intraday_map.get(t)
        daily_df = daily_map.get(t)
        if intra_all is None or intra_all.empty or daily_df is None or len(daily_df) < 20:
            continue

        session = _last_session_bars(intra_all)
        if len(session) < 3:
            continue

        vwap = compute_intraday_vwap(session)
        curr_bar = session.iloc[-1]
        prev_bar = session.iloc[-2]
        curr_price = float(curr_bar["Close"])
        session_low = float(session["Low"].min())
        session_high = float(session["High"].max())
        vwap_last = float(vwap.iloc[-1]) if not pd.isna(vwap.iloc[-1]) else curr_price

        # Açılış aralığı (ilk 15 dk = ilk 3 adet 5dk bar veya mevcut ilk barlar)
        or_bars = session.iloc[: min(3, len(session) - 1)]
        or_high = float(or_bars["High"].max())
        or_low = float(or_bars["Low"].min())

        is_commodity = item.theme == "Metals/Commodities"

        # ------------------------------------------------------------------
        # 1. PULLBACK_LONG (Ana Motor — işlemlerin ~%80'i)
        # ------------------------------------------------------------------
        if item.tier == WatchlistTier.LEADING and regime in (
            MarketRegime.BULL_THRUST,
            MarketRegime.BULL_PULLBACK,
            MarketRegime.CHOP,
        ):
            # Günlük destek yakınlığı: 9 EMA, 21 EMA veya AVWAP (<= 1.5 * ADR)
            near_ema9 = abs(curr_price - item.ema9) / item.ema9 * 100.0 <= item.adr_pct * 1.2
            near_ema21 = abs(curr_price - item.ema21) / item.ema21 * 100.0 <= item.adr_pct * 1.5
            near_avwap = item.avwap_price > 0 and abs(curr_price - item.avwap_price) / item.avwap_price * 100.0 <= item.adr_pct * 1.5
            support_zone = near_ema9 or near_ema21 or near_avwap

            # Undercut & Reclaim: Son 6 bar içinde 9/21 EMA veya VWAP altına sarkma, ardından önceki 5dk tepe üstü kapanış
            recent = session.iloc[-min(6, len(session)) :]
            dipped_below = (
                float(recent["Low"].min()) <= item.ema9 * 1.003
                or float(recent["Low"].min()) <= item.ema21 * 1.003
                or float(recent["Low"].min()) <= vwap_last * 1.001
            )
            reclaimed = curr_price > float(prev_bar["High"]) and curr_price >= vwap_last * 0.998

            if support_zone and dipped_below and reclaimed:
                raw_stop = min(float(recent["Low"].min()), float(curr_bar["Low"])) * 0.999
                # Stop çok genişse dar pivot stopu kullan
                stop_ok, stop_pct = _valid_stop_distance(curr_price, raw_stop, item.adr_pct, settings)
                if not stop_ok and curr_price > float(prev_bar["Low"]):
                    alt_stop = float(prev_bar["Low"]) * 0.998
                    stop_ok, stop_pct = _valid_stop_distance(curr_price, alt_stop, item.adr_pct, settings)
                    raw_stop = alt_stop

                if stop_ok:
                    checklist = {
                        "1_Piyasa_Rejimi": regime in (MarketRegime.BULL_THRUST, MarketRegime.BULL_PULLBACK),
                        "2_Sektor_Tema": item.rs_60d > 0,
                        "3_Likidite_ADR": item.dollar_vol_m >= 100.0 and item.adr_pct >= 4.5,
                        "4_Gunluk_Yapi_EMA_AVWAP": support_zone,
                        "5_Gunici_Tetik_Dar_Stop": True,
                    }
                    support_label = "9 EMA" if near_ema9 else ("21 EMA" if near_ema21 else "AVWAP")
                    signals.append(
                        TradeSignal(
                            ticker=t,
                            theme=item.theme,
                            side=TradeSide.LONG,
                            setup_type=SetupType.PULLBACK_LONG,
                            entry_price=round(curr_price, 2),
                            stop_price=round(raw_stop, 2),
                            stop_pct=round(stop_pct * 100.0, 2),
                            adr_pct=item.adr_pct,
                            checklist=checklist,
                            thesis_tr=(
                                f"Lider hissede ({item.theme}) yükselen {support_label} bölgesine geri çekilme "
                                f"sonrası 5dk Undercut & Reclaim tetiği. Stop mesafesi %{stop_pct*100:.2f} "
                                f"(ADR: %{item.adr_pct:.1f})."
                            ),
                            chart_context={"support_level": support_label, "vwap": round(vwap_last, 2)},
                            priority_score=round(item.rs_60d + (10.0 if regime == MarketRegime.BULL_THRUST else 5.0), 2),
                        )
                    )
                    continue

        # ------------------------------------------------------------------
        # 2. EP_TIGHT_LONG (Episodic Pivot / Inside Day Tight Range Kırılımı)
        # ------------------------------------------------------------------
        if item.tier == WatchlistTier.LEADING and regime in (MarketRegime.BULL_THRUST, MarketRegime.BULL_PULLBACK):
            is_ep = item.gap_pct >= 5.0 and item.rel_volume >= 2.0
            daily_range_pct = ((float(daily_df["High"].iloc[-2]) / float(daily_df["Low"].iloc[-2])) - 1.0) * 100.0
            is_tight = item.is_inside_day or (daily_range_pct < item.adr_pct * 0.65)

            if (is_ep or is_tight) and len(session) >= 4 and curr_price > or_high:
                raw_stop = max(or_low, float(prev_bar["Low"])) * 0.998
                stop_ok, stop_pct = _valid_stop_distance(curr_price, raw_stop, item.adr_pct, settings)
                if stop_ok:
                    label = "Episodic Pivot (Gap+Hacim)" if is_ep else "Inside Day / Dar Aralık"
                    checklist = {
                        "1_Piyasa_Rejimi": True,
                        "2_Sektor_Tema": item.rs_60d > 0,
                        "3_Likidite_ADR": item.dollar_vol_m >= 100.0 and item.adr_pct >= 4.5,
                        "4_Gunluk_Yapi_EMA_AVWAP": True,
                        "5_Gunici_Tetik_Dar_Stop": True,
                    }
                    signals.append(
                        TradeSignal(
                            ticker=t,
                            theme=item.theme,
                            side=TradeSide.LONG,
                            setup_type=SetupType.EP_TIGHT_LONG,
                            entry_price=round(curr_price, 2),
                            stop_price=round(raw_stop, 2),
                            stop_pct=round(stop_pct * 100.0, 2),
                            adr_pct=item.adr_pct,
                            checklist=checklist,
                            thesis_tr=(
                                f"{label} kırılımı: 5dk açılış aralığı tepesi ({or_high:.2f}) kırıldı. "
                                f"Dar stop %{stop_pct*100:.2f} ile asimetrik long kurulumu."
                            ),
                            chart_context={"or_high": round(or_high, 2), "or_low": round(or_low, 2)},
                            priority_score=round(item.rs_60d + (12.0 if is_ep else 6.0), 2),
                        )
                    )
                    continue

        # ------------------------------------------------------------------
        # 3. PARABOLIC_SHORT (Altın/Gümüş/SNDK tarzı dikey tükenme short'u)
        # ------------------------------------------------------------------
        if item.tier == WatchlistTier.PARABOLIC:
            # Açılış aralığı kırılımı (ORB aşağı) veya gün içi VWAP kaybı
            vwap_lost = float(prev_bar["Close"]) >= vwap_last * 0.999 and curr_price < vwap_last
            orb_down = len(session) >= 4 and curr_price < or_low
            gap_fade = item.gap_pct >= 0.8 and curr_price < float(session["Open"].iloc[0])

            if (orb_down or vwap_lost) and (gap_fade or item.weekly_ema9_ext_pct >= 15.0 or item.consecutive_up_days >= 5):
                raw_stop = session_high * 1.001
                stop_ok, stop_pct = _valid_stop_distance(curr_price, raw_stop, item.adr_pct, settings, is_commodity=is_commodity)
                if not stop_ok:
                    alt_stop = float(session.iloc[-min(4, len(session)) :]["High"].max()) * 1.001
                    stop_ok, stop_pct = _valid_stop_distance(curr_price, alt_stop, item.adr_pct, settings, is_commodity=is_commodity)
                    raw_stop = alt_stop

                if stop_ok:
                    checklist = {
                        "1_Piyasa_Rejimi": True,  # Parabolik tükenme her rejimde aranabilir
                        "2_Sektor_Tema": True,
                        "3_Likidite_ADR": item.dollar_vol_m >= 50.0,
                        "4_Gunluk_Yapi_EMA_AVWAP": item.weekly_ema9_ext_pct >= 15.0 or item.consecutive_up_days >= 5,
                        "5_Gunici_Tetik_Dar_Stop": True,
                    }
                    signals.append(
                        TradeSignal(
                            ticker=t,
                            theme=item.theme,
                            side=TradeSide.SHORT,
                            setup_type=SetupType.PARABOLIC_SHORT,
                            entry_price=round(curr_price, 2),
                            stop_price=round(raw_stop, 2),
                            stop_pct=round(stop_pct * 100.0, 2),
                            adr_pct=item.adr_pct,
                            checklist=checklist,
                            thesis_tr=(
                                f"Parabolik tepe tükenmesi: {item.consecutive_up_days} ardışık yükseliş / "
                                f"haftalık 9 EMA'dan %{item.weekly_ema9_ext_pct:+.1f} kopma. "
                                f"5dk {'ORB aşağı' if orb_down else 'VWAP kaybı'} tetiği; stop HOD üstünde (%{stop_pct*100:.2f})."
                            ),
                            chart_context={"hod": round(session_high, 2), "vwap": round(vwap_last, 2)},
                            priority_score=round(abs(item.weekly_ema9_ext_pct) + 10.0, 2),
                        )
                    )
                    continue

        # ------------------------------------------------------------------
        # 4. BROKEN_LEADER_SHORT (50 EMA altı zayıf tepki short'u)
        # ------------------------------------------------------------------
        if item.tier == WatchlistTier.LAGGING and regime in (MarketRegime.CHOP, MarketRegime.BEAR_DISTRIBUTION):
            # Düşen 9/21 EMA veya AVWAP direncine zayıf tepki ve 5dk reddedilme
            daily_ema9 = float(compute_ema(daily_df["Close"].astype(float), 9).iloc[-1])
            daily_ema21 = float(compute_ema(daily_df["Close"].astype(float), 21).iloc[-1])
            near_resistance = (
                abs(session_high - daily_ema9) / daily_ema9 * 100.0 <= item.adr_pct * 1.0
                or abs(session_high - daily_ema21) / daily_ema21 * 100.0 <= item.adr_pct * 1.2
                or abs(session_high - item.avwap_price) / item.avwap_price * 100.0 <= item.adr_pct * 1.2
            )
            rejected = curr_price < float(prev_bar["Low"]) and curr_price <= vwap_last * 1.002

            if near_resistance and rejected:
                raw_stop = max(float(prev_bar["High"]), float(curr_bar["High"])) * 1.001
                stop_ok, stop_pct = _valid_stop_distance(curr_price, raw_stop, item.adr_pct, settings)
                if stop_ok:
                    checklist = {
                        "1_Piyasa_Rejimi": regime == MarketRegime.BEAR_DISTRIBUTION,
                        "2_Sektor_Tema": item.rs_60d < 0,
                        "3_Likidite_ADR": item.dollar_vol_m >= 100.0 and item.adr_pct >= 4.5,
                        "4_Gunluk_Yapi_EMA_AVWAP": near_resistance,
                        "5_Gunici_Tetik_Dar_Stop": True,
                    }
                    signals.append(
                        TradeSignal(
                            ticker=t,
                            theme=item.theme,
                            side=TradeSide.SHORT,
                            setup_type=SetupType.BROKEN_LEADER_SHORT,
                            entry_price=round(curr_price, 2),
                            stop_price=round(raw_stop, 2),
                            stop_pct=round(stop_pct * 100.0, 2),
                            adr_pct=item.adr_pct,
                            checklist=checklist,
                            thesis_tr=(
                                f"50 EMA altında kırılan hissede düşen EMA/AVWAP direncine zayıf tepki "
                                f"ve 5dk önceki dip kırılımı ile short. Stop %{stop_pct*100:.2f}."
                            ),
                            chart_context={"bounce_high": round(session_high, 2), "vwap": round(vwap_last, 2)},
                            priority_score=round(abs(item.rs_60d) + (10.0 if regime == MarketRegime.BEAR_DISTRIBUTION else 3.0), 2),
                        )
                    )

    signals.sort(key=lambda s: s.priority_score, reverse=True)
    return signals
