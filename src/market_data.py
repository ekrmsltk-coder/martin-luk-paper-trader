"""yfinance tabanlı ABD borsası piyasa verisi sağlayıcısı (MultiIndex uyumlu ve cache'li)."""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

EXPECTED_COLS = ["Open", "High", "Low", "Close", "Volume"]


def _normalize_single_df(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance çıktısını standart [Open, High, Low, Close, Volume] kolonlarına indirger."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        # İlk seviyede Open/High/Low/Close varsa onu al
        lvl0 = [str(c) for c in out.columns.get_level_values(0)]
        if any(col in lvl0 for col in EXPECTED_COLS):
            out.columns = out.columns.get_level_values(0)
        else:
            out.columns = out.columns.get_level_values(-1)

    # Tekrar eden kolonları temizle
    out = out.loc[:, ~out.columns.duplicated()]
    missing = [c for c in EXPECTED_COLS if c not in out.columns]
    if missing:
        return pd.DataFrame()

    out = out[EXPECTED_COLS].copy()
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out["Volume"] = out["Volume"].fillna(0.0)
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    out = out.sort_index()
    return out


def _split_batch_df(raw: pd.DataFrame, tickers: List[str]) -> Dict[str, pd.DataFrame]:
    """Toplu yfinance download DataFrame'ini hisse bazlı sözlüğe ayırır."""
    result: Dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return result

    if not isinstance(raw.columns, pd.MultiIndex):
        if len(tickers) == 1:
            norm = _normalize_single_df(raw)
            if not norm.empty:
                result[tickers[0]] = norm
        return result

    # yfinance >= 0.2.50 varsayılan olarak group_by='ticker' veya ('Price', 'Ticker') verebilir
    lvl0_set = set(str(x) for x in raw.columns.get_level_values(0))
    lvl1_set = set(str(x) for x in raw.columns.get_level_values(1))

    for t in tickers:
        try:
            if t in lvl0_set:
                sub = raw[t]
            elif t in lvl1_set:
                sub = raw.xs(t, axis=1, level=1)
            else:
                continue
            norm = _normalize_single_df(sub)
            if not norm.empty:
                result[t] = norm
        except Exception as exc:
            logger.debug("Ticker ayrıştırma hatası (%s): %s", t, exc)
    return result


class MarketDataProvider:
    """Retry ve bellek içi TTL cache destekli yfinance veri katmanı."""

    def __init__(self, cache_ttl_sec: int = 180) -> None:
        self.cache_ttl_sec = cache_ttl_sec
        self._daily_cache: Dict[str, Tuple[float, pd.DataFrame]] = {}
        self._intraday_cache: Dict[str, Tuple[float, pd.DataFrame]] = {}

    def _download_batch(
        self,
        tickers: List[str],
        period: str,
        interval: str,
        retries: int = 3,
    ) -> Dict[str, pd.DataFrame]:
        import yfinance as yf

        for attempt in range(1, retries + 1):
            try:
                raw = yf.download(
                    tickers=tickers,
                    period=period,
                    interval=interval,
                    group_by="ticker",
                    auto_adjust=True,
                    progress=False,
                    threads=True,
                )
                parsed = _split_batch_df(raw, tickers)
                if parsed:
                    return parsed
            except Exception as exc:
                logger.warning(
                    "yfinance indirme denemesi %d/%d başarısız (%s, %s): %s",
                    attempt,
                    retries,
                    interval,
                    tickers[:5],
                    exc,
                )
                time.sleep(1.5 * attempt)
        return {}

    def fetch_daily_bars(
        self, tickers: List[str], period: str = "1y", chunk_size: int = 30
    ) -> Dict[str, pd.DataFrame]:
        """Günlük OHLCV verilerini parça parça çeker ve önbelleğe alır."""
        now = time.time()
        unique = list(dict.fromkeys(t.upper().strip() for t in tickers if t))
        result: Dict[str, pd.DataFrame] = {}
        missing: List[str] = []

        for t in unique:
            cached = self._daily_cache.get(t)
            if cached and (now - cached[0]) < self.cache_ttl_sec:
                result[t] = cached[1]
            else:
                missing.append(t)

        for i in range(0, len(missing), chunk_size):
            batch = missing[i : i + chunk_size]
            parsed = self._download_batch(batch, period=period, interval="1d")
            for t, df in parsed.items():
                self._daily_cache[t] = (now, df)
                result[t] = df

        return result

    def fetch_intraday_bars(
        self,
        tickers: List[str],
        interval: str = "5m",
        period: str = "5d",
        chunk_size: int = 25,
    ) -> Dict[str, pd.DataFrame]:
        """Gün içi (varsayılan 5m) OHLCV verilerini çeker."""
        now = time.time()
        unique = list(dict.fromkeys(t.upper().strip() for t in tickers if t))
        result: Dict[str, pd.DataFrame] = {}
        missing: List[str] = []

        for t in unique:
            cached = self._intraday_cache.get(f"{interval}:{t}")
            if cached and (now - cached[0]) < min(self.cache_ttl_sec, 60):
                result[t] = cached[1]
            else:
                missing.append(t)

        for i in range(0, len(missing), chunk_size):
            batch = missing[i : i + chunk_size]
            parsed = self._download_batch(batch, period=period, interval=interval)
            for t, df in parsed.items():
                self._intraday_cache[f"{interval}:{t}"] = (now, df)
                result[t] = df

        return result

    def get_latest_price(self, ticker: str) -> Optional[float]:
        """Tek bir hisse için son fiyatı döndürür."""
        data = self.fetch_intraday_bars([ticker], interval="5m", period="1d")
        df = data.get(ticker.upper())
        if df is not None and not df.empty:
            return float(df["Close"].iloc[-1])
        daily = self.fetch_daily_bars([ticker], period="5d")
        df_d = daily.get(ticker.upper())
        if df_d is not None and not df_d.empty:
            return float(df_d["Close"].iloc[-1])
        return None
