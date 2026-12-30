"""Katman 1: Piyasa Rejimi ve Genişlik Değerlendiricisi (QQQ, IWM, Breadth, Probing P&L)."""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from src.indicators import compute_ema
from src.models import ClosedTrade, MarketRegime, RegimeSnapshot


def evaluate_regime(
    qqq_df: Optional[pd.DataFrame],
    iwm_df: Optional[pd.DataFrame],
    universe_daily: Dict[str, pd.DataFrame],
    recent_closed_trades: List[ClosedTrade],
) -> RegimeSnapshot:
    """Martin Luk'un top-down piyasa sağlığı kontrolü."""
    qqq_close = 0.0
    qqq_above_9 = False
    qqq_above_21 = False
    qqq_above_50 = False
    if qqq_df is not None and len(qqq_df) >= 50:
        c = qqq_df["Close"].astype(float)
        qqq_close = float(c.iloc[-1])
        qqq_above_9 = qqq_close > float(compute_ema(c, 9).iloc[-1])
        qqq_above_21 = qqq_close > float(compute_ema(c, 21).iloc[-1])
        qqq_above_50 = qqq_close > float(compute_ema(c, 50).iloc[-1])

    iwm_above_21 = False
    if iwm_df is not None and len(iwm_df) >= 21:
        ci = iwm_df["Close"].astype(float)
        iwm_above_21 = float(ci.iloc[-1]) > float(compute_ema(ci, 21).iloc[-1])

    # Evren genişliği (21 EMA ve 50 EMA üzerindeki hisse oranı)
    total = 0
    above_21 = 0
    above_50 = 0
    for df in universe_daily.values():
        if df is None or len(df) < 50:
            continue
        c = df["Close"].astype(float)
        last = float(c.iloc[-1])
        total += 1
        if last > float(compute_ema(c, 21).iloc[-1]):
            above_21 += 1
        if last > float(compute_ema(c, 50).iloc[-1]):
            above_50 += 1

    pct_21 = round((above_21 / total) * 100.0, 1) if total > 0 else 50.0
    pct_50 = round((above_50 / total) * 100.0, 1) if total > 0 else 50.0

    # Son 5 kapanan işlemin (probing) geri bildirimi
    last_5 = recent_closed_trades[-5:] if recent_closed_trades else []
    probing_pnl = round(sum(t.realized_pnl for t in last_5), 2)
    probing_wins = sum(1 for t in last_5 if t.realized_pnl > 0)

    # Rejim sınıflandırması (dar genişlik ayrışmasında CHOP/BEAR koruması dahil)
    if qqq_above_9 and qqq_above_21 and qqq_above_50 and iwm_above_21 and pct_21 >= 55.0:
        regime = MarketRegime.BULL_THRUST
        summary_tr = (
            f"Güçlü Boğa İvmesi (BULL_THRUST): QQQ 9/21/50 EMA üzerinde, IWM 21 EMA üstünde, "
            f"evrenin %{pct_21}'i 21 EMA üstünde. Pullback long ve EP kurulumlarına tam destek."
        )
    elif qqq_above_50 and pct_50 >= 35.0 and (qqq_above_21 or pct_50 >= 50.0) and pct_21 >= 35.0:
        regime = MarketRegime.BULL_PULLBACK
        summary_tr = (
            f"Boğa İçi Geri Çekilme (BULL_PULLBACK): QQQ 50 EMA üstünde sağlıklı nefeslenme, "
            f"evrenin %{pct_50}'si 50 EMA üstünde. Sadece en güçlü liderlerde dar stoplu pullback long."
        )
    elif (not qqq_above_50 and not qqq_above_21 and pct_50 < 40.0) or (pct_50 < 25.0 and not qqq_above_21):
        regime = MarketRegime.BEAR_DISTRIBUTION
        summary_tr = (
            f"Ayı / Dağıtım Rejimi (BEAR_DISTRIBUTION): QQQ 21 ve 50 EMA altında, evrenin sadece "
            f"%{pct_50}'si 50 EMA üstünde. Long riski kısılıyor; kırılan lider ve parabolik short odakta."
        )
    else:
        regime = MarketRegime.CHOP
        summary_tr = (
            f"Testere / Ayrışan Piyasa (CHOP): Endeks ve genişlik çelişkili "
            f"(21 EMA üstü %{pct_21}, 50 EMA üstü %{pct_50}). Risk %0,25'e düşürülüyor; "
            f"çift yönlü seçici mod (lider pullback long + kırılan lider short)."
        )

    return RegimeSnapshot(
        regime=regime,
        qqq_close=round(qqq_close, 2),
        qqq_above_ema9=qqq_above_9,
        qqq_above_ema21=qqq_above_21,
        qqq_above_ema50=qqq_above_50,
        iwm_above_ema21=iwm_above_21,
        pct_above_ema21=pct_21,
        pct_above_ema50=pct_50,
        recent_probing_pnl=probing_pnl,
        recent_probing_wins=probing_wins,
        recent_probing_count=len(last_5),
        summary_tr=summary_tr,
    )
