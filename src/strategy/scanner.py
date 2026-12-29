"""Katman 2-3-4: Martin Luk 3 Kademeli Watchlist Tarayıcısı (Leading / Mediocre / Lagging / Parabolic)."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import COMMODITY_ETFS, EXCLUDED_INVERSE_VOL_ETFS, Settings
from src.indicators import (
    compute_adr_pct,
    compute_anchored_vwap,
    compute_avg_dollar_volume,
    compute_ema,
    compute_relative_strength,
    compute_relative_volume,
    compute_weekly_ema_extension,
    count_consecutive_up_days,
    is_inside_day,
)
from src.models import WatchlistItem, WatchlistTier


def build_watchlist(
    daily_map: Dict[str, pd.DataFrame],
    qqq_df: Optional[pd.DataFrame],
    theme_map: Dict[str, str],
    settings: Settings,
) -> List[WatchlistItem]:
    """
    Evreni likidite ($100M+), fiyat ($10+) ve ADR (%4,5+) filtrelerinden geçirir;
    Leading, Mediocre, Lagging ve Parabolic listelerine ayırır.
    """
    bench_close = qqq_df["Close"].astype(float) if qqq_df is not None and not qqq_df.empty else pd.Series(dtype=float)
    items: List[WatchlistItem] = []

    for ticker, df in daily_map.items():
        t = ticker.upper()
        if t in EXCLUDED_INVERSE_VOL_ETFS:
            continue
        if df is None or len(df) < 60:
            continue

        close = df["Close"].astype(float)
        price = float(close.iloc[-1])
        if price < settings.min_price:
            continue

        dv_series = compute_avg_dollar_volume(df, window=20)
        avg_dv = float(dv_series.iloc[-1]) if not np.isnan(dv_series.iloc[-1]) else 0.0
        is_commodity = t in COMMODITY_ETFS
        if not is_commodity and avg_dv < settings.min_avg_dollar_volume:
            continue
        if is_commodity and avg_dv < 50_000_000.0:
            continue

        adr_series = compute_adr_pct(df, window=14)
        adr_pct = float(adr_series.iloc[-1]) if not np.isnan(adr_series.iloc[-1]) else 0.0
        if not is_commodity and adr_pct < settings.min_adr_pct:
            continue

        ema9 = float(compute_ema(close, 9).iloc[-1])
        ema21 = float(compute_ema(close, 21).iloc[-1])
        ema50 = float(compute_ema(close, 50).iloc[-1])
        ema150_span = min(150, max(50, len(close)))
        ema150 = float(compute_ema(close, ema150_span).iloc[-1])

        avwap_series = compute_anchored_vwap(df)
        avwap_val = float(avwap_series.iloc[-1]) if not np.isnan(avwap_series.iloc[-1]) else ema21

        rs_60d = compute_relative_strength(close, bench_close, lookback=60) if not bench_close.empty else 0.0
        _, w_ext_pct = compute_weekly_ema_extension(df, span=9)
        consec_up = count_consecutive_up_days(df)
        rel_vol = compute_relative_volume(df, window=20)
        inside = is_inside_day(df)

        prev_close = float(close.iloc[-2]) if len(close) >= 2 else price
        curr_open = float(df["Open"].iloc[-1])
        gap_pct = ((curr_open / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0

        dist_ema9 = ((price / ema9) - 1.0) * 100.0 if ema9 > 0 else 0.0
        dist_ema21 = ((price / ema21) - 1.0) * 100.0 if ema21 > 0 else 0.0

        # Sınıflandırma: Parabolic > Leading > Lagging > Mediocre
        notes_parts: List[str] = []
        if consec_up >= 5 or w_ext_pct >= 15.0:
            tier = WatchlistTier.PARABOLIC
            notes_parts.append(f"Parabolik uzama: {consec_up} ardışık yeşil gün, haftalık 9 EMA %{w_ext_pct:+.1f}")
        elif price > ema50 and price >= ema150 and ema9 >= ema21 and rs_60d >= 0:
            tier = WatchlistTier.LEADING
            notes_parts.append(f"Lider yapı (50/150 EMA üstü, RS {rs_60d:+.1f}%)")
            if abs(dist_ema9) <= adr_pct * 0.9 or abs(dist_ema21) <= adr_pct * 1.1:
                notes_parts.append("9/21 EMA pullback bölgesinde")
        elif price < ema50 and rs_60d < 0:
            tier = WatchlistTier.LAGGING
            notes_parts.append(f"Zayıf / kırılan yapı (50 EMA altı, RS {rs_60d:+.1f}%)")
        else:
            tier = WatchlistTier.MEDIOCRE
            notes_parts.append("Ara/konsolidasyon bölgesi")

        if inside:
            notes_parts.append("Inside Day (dar aralık)")
        if gap_pct >= 5.0 and rel_vol >= 1.8:
            notes_parts.append(f"EP adayı (+%{gap_pct:.1f} gap, {rel_vol:.1f}x hacim)")

        items.append(
            WatchlistItem(
                ticker=t,
                theme=theme_map.get(t, "Other"),
                tier=tier,
                price=round(price, 2),
                adr_pct=round(adr_pct, 2),
                dollar_vol_m=round(avg_dv / 1_000_000.0, 1),
                rs_60d=round(rs_60d, 2),
                ema9=round(ema9, 2),
                ema21=round(ema21, 2),
                ema50=round(ema50, 2),
                ema150=round(ema150, 2),
                avwap_price=round(avwap_val, 2),
                dist_ema9_pct=round(dist_ema9, 2),
                dist_ema21_pct=round(dist_ema21, 2),
                weekly_ema9_ext_pct=round(w_ext_pct, 2),
                consecutive_up_days=consec_up,
                rel_volume=round(rel_vol, 2),
                gap_pct=round(gap_pct, 2),
                is_inside_day=inside,
                notes_tr=" | ".join(notes_parts),
            )
        )

    # Öncelik sırası: Parabolic & Leading en üstte, RS'e göre sıralı
    tier_order = {
        WatchlistTier.PARABOLIC: 0,
        WatchlistTier.LEADING: 1,
        WatchlistTier.LAGGING: 2,
        WatchlistTier.MEDIOCRE: 3,
    }
    items.sort(key=lambda x: (tier_order[x.tier], -abs(x.weekly_ema9_ext_pct) if x.tier == WatchlistTier.PARABOLIC else -x.rs_60d))
    return items
