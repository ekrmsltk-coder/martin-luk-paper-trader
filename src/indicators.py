"""Saf fiyat/hacim bazlı göstergeler (Martin Luk kuralı: RSI/MACD YOK)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    """Üssel hareketli ortalama (EMA) hesaplar."""
    return series.astype(float).ewm(span=span, adjust=False).mean()


def compute_adr_pct(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Günlük ortalama hareket aralığını yüzde olarak hesaplar: ((H/L)-1)*100."""
    high = df["High"].astype(float)
    low = df["Low"].astype(float).replace(0, np.nan)
    daily_range_pct = ((high / low) - 1.0) * 100.0
    return daily_range_pct.rolling(window=window, min_periods=max(1, window // 2)).mean()


def compute_avg_dollar_volume(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Ortalama günlük dolar hacmini hesaplar."""
    dv = df["Close"].astype(float) * df["Volume"].astype(float)
    return dv.rolling(window=window, min_periods=max(1, window // 2)).mean()


def compute_relative_volume(df: pd.DataFrame, window: int = 20) -> float:
    """Son barın ortalama hacme oranını döndürür."""
    if len(df) < 5:
        return 1.0
    vols = df["Volume"].astype(float)
    avg = vols.iloc[-window - 1 : -1].mean() if len(vols) > window else vols.iloc[:-1].mean()
    if avg is None or np.isnan(avg) or avg <= 0:
        return 1.0
    return float(vols.iloc[-1] / avg)


def find_structural_anchor_idx(df: pd.DataFrame, lookback: int = 30) -> int:
    """
    AVWAP için yapısal başlangıç barını bulur:
    Son `lookback` bar içindeki en yüksek hacimli kırılım/olay barı veya dip barı.
    """
    n = len(df)
    if n == 0:
        return 0
    start = max(0, n - lookback)
    sub = df.iloc[start:]
    if len(sub) < 3:
        return start
    # En yüksek hacim * gün aralığı genişliği (bilanço/kırılım/EP günü tespiti)
    vol = sub["Volume"].astype(float).fillna(0)
    rng = (sub["High"].astype(float) - sub["Low"].astype(float)).clip(lower=0)
    score = vol * rng
    if score.max() <= 0:
        return int(start + int(np.argmin(sub["Low"].astype(float).values)))
    rel_pos = int(np.argmax(score.values))
    # Eğer son barın kendisiyse, daha anlamlı çok günlük referans için bir önceki tepe/dip seç
    if rel_pos == len(sub) - 1 and len(sub) > 5:
        prev_sub = sub.iloc[:-1]
        prev_score = prev_sub["Volume"].astype(float).fillna(0) * (
            prev_sub["High"].astype(float) - prev_sub["Low"].astype(float)
        ).clip(lower=0)
        rel_pos = int(np.argmax(prev_score.values))
    return start + rel_pos


def compute_anchored_vwap(df: pd.DataFrame, anchor_idx: Optional[int] = None) -> pd.Series:
    """Belirli bir bar indeksinden itibaren Anchored VWAP (AVWAP) serisini hesaplar."""
    if df.empty:
        return pd.Series(dtype=float)
    if anchor_idx is None:
        anchor_idx = find_structural_anchor_idx(df)
    anchor_idx = max(0, min(anchor_idx, len(df) - 1))

    tp = (
        df["High"].astype(float) + df["Low"].astype(float) + df["Close"].astype(float)
    ) / 3.0
    vol = df["Volume"].astype(float).fillna(0)

    avwap = pd.Series(np.nan, index=df.index, dtype=float)
    tp_slice = tp.iloc[anchor_idx:]
    vol_slice = vol.iloc[anchor_idx:]
    cum_vol = vol_slice.cumsum().replace(0, np.nan)
    cum_tpv = (tp_slice * vol_slice).cumsum()
    avwap.iloc[anchor_idx:] = (cum_tpv / cum_vol).ffill()
    return avwap


def compute_intraday_vwap(df: pd.DataFrame) -> pd.Series:
    """Gün içi tek seans için kümülatif VWAP hesaplar."""
    if df.empty:
        return pd.Series(dtype=float)
    tp = (
        df["High"].astype(float) + df["Low"].astype(float) + df["Close"].astype(float)
    ) / 3.0
    vol = df["Volume"].astype(float).fillna(0)
    cum_vol = vol.cumsum().replace(0, np.nan)
    return ((tp * vol).cumsum() / cum_vol).ffill()


def compute_relative_strength(
    stock_close: pd.Series, bench_close: pd.Series, lookback: int = 60
) -> float:
    """Hissenin referans endekse (QQQ) göre N günlük getiri farkını (%) hesaplar."""
    if len(stock_close) < 2 or len(bench_close) < 2:
        return 0.0
    lb = min(lookback, len(stock_close) - 1, len(bench_close) - 1)
    if lb <= 0:
        return 0.0
    s_start = float(stock_close.iloc[-lb - 1])
    s_end = float(stock_close.iloc[-1])
    b_start = float(bench_close.iloc[-lb - 1])
    b_end = float(bench_close.iloc[-1])
    if s_start <= 0 or b_start <= 0:
        return 0.0
    s_ret = (s_end / s_start - 1.0) * 100.0
    b_ret = (b_end / b_start - 1.0) * 100.0
    return round(s_ret - b_ret, 2)


def compute_weekly_ema_extension(df_daily: pd.DataFrame, span: int = 9) -> Tuple[float, float]:
    """
    Günlük veriden haftalık 9 EMA ve güncel fiyatın bu EMA'dan % uzaklığını döndürür.
    Parabolik tepe tespiti için kullanılır (örn. Altın > %15-17 uzakta).
    """
    if df_daily.empty or len(df_daily) < 15:
        last_close = float(df_daily["Close"].iloc[-1]) if not df_daily.empty else 0.0
        return last_close, 0.0

    close = df_daily["Close"].astype(float).copy()
    if not isinstance(close.index, pd.DatetimeIndex):
        close.index = pd.to_datetime(close.index)

    weekly_close = close.resample("W-FRI").last().dropna()
    if len(weekly_close) < 3:
        last_close = float(close.iloc[-1])
        return last_close, 0.0

    w_ema = compute_ema(weekly_close, span=span)
    last_w_ema = float(w_ema.iloc[-1])
    last_price = float(close.iloc[-1])
    if last_w_ema <= 0:
        return last_w_ema, 0.0
    ext_pct = ((last_price / last_w_ema) - 1.0) * 100.0
    return round(last_w_ema, 4), round(ext_pct, 2)


def count_consecutive_up_days(df: pd.DataFrame) -> int:
    """Ardışık yükseliş (kapanış > önceki kapanış) gün sayısını döndürür."""
    if len(df) < 2:
        return 0
    closes = df["Close"].astype(float).values
    count = 0
    for i in range(len(closes) - 1, 0, -1):
        if closes[i] > closes[i - 1]:
            count += 1
        else:
            break
    return count


def is_inside_day(df: pd.DataFrame) -> bool:
    """Son günün bir önceki günün aralığı içinde (tight range / inside day) olup olmadığını kontrol eder."""
    if len(df) < 2:
        return False
    prev_h = float(df["High"].iloc[-2])
    prev_l = float(df["Low"].iloc[-2])
    curr_h = float(df["High"].iloc[-1])
    curr_l = float(df["Low"].iloc[-1])
    return curr_h <= prev_h and curr_l >= prev_l
