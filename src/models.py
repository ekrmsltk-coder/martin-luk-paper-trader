"""Pydantic v2 veri modelleri — portföy, sinyaller, piyasa rejimi ve raporlar."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MarketRegime(str, Enum):
    BULL_THRUST = "BULL_THRUST"
    BULL_PULLBACK = "BULL_PULLBACK"
    CHOP = "CHOP"
    BEAR_DISTRIBUTION = "BEAR_DISTRIBUTION"


class WatchlistTier(str, Enum):
    LEADING = "LEADING"
    MEDIOCRE = "MEDIOCRE"
    LAGGING = "LAGGING"
    PARABOLIC = "PARABOLIC"


class SetupType(str, Enum):
    PULLBACK_LONG = "PULLBACK_LONG"
    EP_TIGHT_LONG = "EP_TIGHT_LONG"
    PARABOLIC_SHORT = "PARABOLIC_SHORT"
    BROKEN_LEADER_SHORT = "BROKEN_LEADER_SHORT"


class TradeSide(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class RegimeSnapshot(BaseModel):
    regime: MarketRegime
    qqq_close: float = 0.0
    qqq_above_ema9: bool = False
    qqq_above_ema21: bool = False
    qqq_above_ema50: bool = False
    iwm_above_ema21: bool = False
    pct_above_ema21: float = 0.0
    pct_above_ema50: float = 0.0
    recent_probing_pnl: float = 0.0
    recent_probing_wins: int = 0
    recent_probing_count: int = 0
    summary_tr: str = ""
    evaluated_at: str = Field(default_factory=utc_now_iso)


class WatchlistItem(BaseModel):
    ticker: str
    theme: str
    tier: WatchlistTier
    price: float
    adr_pct: float
    dollar_vol_m: float
    rs_60d: float
    ema9: float
    ema21: float
    ema50: float
    ema150: float
    avwap_price: float
    dist_ema9_pct: float
    dist_ema21_pct: float
    weekly_ema9_ext_pct: float
    consecutive_up_days: int = 0
    rel_volume: float = 1.0
    gap_pct: float = 0.0
    is_inside_day: bool = False
    notes_tr: str = ""


class TradeSignal(BaseModel):
    ticker: str
    theme: str = "Unknown"
    side: TradeSide
    setup_type: SetupType
    entry_price: float
    stop_price: float
    stop_pct: float
    adr_pct: float
    checklist: Dict[str, bool] = Field(default_factory=dict)
    thesis_tr: str = ""
    chart_context: Dict[str, Any] = Field(default_factory=dict)
    priority_score: float = 0.0
    generated_at: str = Field(default_factory=utc_now_iso)


class Position(BaseModel):
    id: str
    ticker: str
    theme: str = "Unknown"
    side: TradeSide
    setup_type: SetupType
    entry_time: str
    entry_bar_date: str
    entry_price: float
    initial_stop: float
    current_stop: float
    shares: float
    initial_shares: float
    trimmed_partial: bool = False
    partial_realized_pnl: float = 0.0
    risk_dollars: float
    entry_r_price_diff: float
    last_price: float = 0.0
    thesis_tr: str = ""
    ai_entry_note_tr: str = ""
    checklist: Dict[str, bool] = Field(default_factory=dict)
    borrow_fees_paid: float = 0.0


class ClosedTrade(BaseModel):
    id: str
    ticker: str
    theme: str = "Unknown"
    side: TradeSide
    setup_type: SetupType
    entry_time: str
    exit_time: str
    entry_bar_date: str
    exit_bar_date: str
    entry_price: float
    exit_price: float
    initial_stop: float
    shares_closed: float
    initial_shares: float
    risk_dollars: float
    realized_pnl: float
    realized_r: float
    exit_reason: str
    is_partial: bool = False
    thesis_tr: str = ""
    ai_lesson_tr: str = ""
    checklist: Dict[str, bool] = Field(default_factory=dict)


class DailySnapshot(BaseModel):
    date_str: str
    equity: float
    cash: float
    gross_exposure: float
    margin_ratio: float = 0.0
    daily_pnl: float
    daily_return_pct: float
    cumulative_return_pct: float
    regime: MarketRegime
    win_rate: float
    avg_r: float
    profit_factor: float = 0.0
    open_count: int
    closed_today_count: int
    notes_tr: str = ""


class PortfolioState(BaseModel):
    initial_capital: float = 1000.0
    cash: float = 1000.0
    peak_equity: float = 1000.0
    positions: List[Position] = Field(default_factory=list)
    closed_trades: List[ClosedTrade] = Field(default_factory=list)
    daily_snapshots: List[DailySnapshot] = Field(default_factory=list)
    watchlist: List[WatchlistItem] = Field(default_factory=list)
    last_regime: Optional[RegimeSnapshot] = None
    reentry_used_today: Dict[str, int] = Field(default_factory=dict)
    reentry_date: str = ""
    last_updated: str = Field(default_factory=utc_now_iso)
    # Raporlama için son fiyat cache'i
    last_prices: Dict[str, float] = Field(default_factory=dict)
    # Demo / canlı ayrımı
    mode: str = "live"
