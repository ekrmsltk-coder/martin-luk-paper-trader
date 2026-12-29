"""Sanal Portföy ve İşlem Yürütme Motoru (Slippage, +3.5R Kısmi Kâr, 9 EMA Trailing, Short Borrow)."""

from __future__ import annotations

import uuid
from typing import Dict, List, Tuple

import pandas as pd

from src.config import Settings
from src.indicators import compute_ema
from src.models import (
    ClosedTrade,
    DailySnapshot,
    MarketRegime,
    PortfolioState,
    Position,
    TradeSide,
    TradeSignal,
)
from src.strategy.risk import compute_equity_and_exposure


class PortfolioManager:
    """Martin Luk sanal portföy kurallarını uygulayan durum yöneticisi."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def reset_reentries_if_new_day(self, state: PortfolioState, date_str: str) -> None:
        if state.reentry_date != date_str:
            state.reentry_date = date_str
            state.reentry_used_today = {}

    def mark_to_market(self, state: PortfolioState, current_prices: Dict[str, float]) -> float:
        for pos in state.positions:
            if pos.ticker in current_prices:
                pos.last_price = round(float(current_prices[pos.ticker]), 4)
                state.last_prices[pos.ticker] = pos.last_price
        equity, _, _ = compute_equity_and_exposure(state, current_prices)
        if equity > state.peak_equity:
            state.peak_equity = equity
        return equity

    def open_position(
        self,
        state: PortfolioState,
        signal: TradeSignal,
        shares: float,
        risk_dollars: float,
        timestamp_iso: str,
        bar_date: str,
        ai_entry_note_tr: str = "",
    ) -> Position:
        """Slippage uygulayarak LONG veya SHORT sanal pozisyon açar."""
        slip = self.settings.slippage_pct
        if signal.side == TradeSide.LONG:
            fill_price = round(signal.entry_price * (1.0 + slip), 4)
            state.cash -= shares * fill_price
        else:
            fill_price = round(signal.entry_price * (1.0 - slip), 4)
            state.cash += shares * fill_price

        r_diff = max(0.01, abs(fill_price - signal.stop_price))
        actual_risk = round(shares * r_diff, 4)

        pos = Position(
            id=f"{signal.ticker}-{uuid.uuid4().hex[:8]}",
            ticker=signal.ticker,
            theme=signal.theme,
            side=signal.side,
            setup_type=signal.setup_type,
            entry_time=timestamp_iso,
            entry_bar_date=bar_date,
            entry_price=fill_price,
            initial_stop=signal.stop_price,
            current_stop=signal.stop_price,
            shares=shares,
            initial_shares=shares,
            trimmed_partial=False,
            risk_dollars=actual_risk,
            entry_r_price_diff=round(r_diff, 4),
            last_price=fill_price,
            thesis_tr=signal.thesis_tr,
            ai_entry_note_tr=ai_entry_note_tr,
            checklist=signal.checklist,
        )
        state.positions.append(pos)
        state.last_prices[pos.ticker] = fill_price
        return pos

    def _close_shares(
        self,
        state: PortfolioState,
        pos: Position,
        shares_to_close: float,
        raw_exit_price: float,
        timestamp_iso: str,
        bar_date: str,
        exit_reason: str,
        is_partial: bool = False,
    ) -> ClosedTrade:
        slip = self.settings.slippage_pct
        if pos.side == TradeSide.LONG:
            fill_exit = round(raw_exit_price * (1.0 - slip), 4)
            state.cash += shares_to_close * fill_exit
            pnl = (fill_exit - pos.entry_price) * shares_to_close
        else:
            fill_exit = round(raw_exit_price * (1.0 + slip), 4)
            state.cash -= shares_to_close * fill_exit
            pnl = (pos.entry_price - fill_exit) * shares_to_close

        pnl = round(pnl, 4)
        denom_risk = max(0.01, pos.entry_r_price_diff * shares_to_close)
        realized_r = round(pnl / denom_risk, 2)

        trade = ClosedTrade(
            id=f"{pos.id}-{'P' if is_partial else 'X'}",
            ticker=pos.ticker,
            theme=pos.theme,
            side=pos.side,
            setup_type=pos.setup_type,
            entry_time=pos.entry_time,
            exit_time=timestamp_iso,
            entry_bar_date=pos.entry_bar_date,
            exit_bar_date=bar_date,
            entry_price=pos.entry_price,
            exit_price=fill_exit,
            initial_stop=pos.initial_stop,
            shares_closed=round(shares_to_close, 4),
            initial_shares=pos.initial_shares,
            risk_dollars=round(pos.entry_r_price_diff * shares_to_close, 4),
            realized_pnl=pnl,
            realized_r=realized_r,
            exit_reason=exit_reason,
            is_partial=is_partial,
            thesis_tr=pos.thesis_tr,
            checklist=pos.checklist,
        )
        state.closed_trades.append(trade)
        return trade

    def manage_intraday_positions(
        self,
        state: PortfolioState,
        intraday_map: Dict[str, pd.DataFrame],
        timestamp_iso: str,
        bar_date: str,
    ) -> List[ClosedTrade]:
        """
        Açık pozisyonlarda gün içi:
          1) Stop-loss kontrolü
          2) +3.5R hedefine ulaşınca %15 kısmi kâr alıp stopu başabaşa çekme ("Stop'u Finanse Etme")
        """
        events: List[ClosedTrade] = []
        remaining_positions: List[Position] = []
        self.reset_reentries_if_new_day(state, bar_date)

        for pos in state.positions:
            df = intraday_map.get(pos.ticker)
            if df is None or df.empty:
                remaining_positions.append(pos)
                continue

            bar = df.iloc[-1]
            b_high = float(bar["High"])
            b_low = float(bar["Low"])
            b_close = float(bar["Close"])
            pos.last_price = round(b_close, 4)
            state.last_prices[pos.ticker] = pos.last_price

            # 1) Stop-loss kontrolü
            hit_stop = (pos.side == TradeSide.LONG and b_low <= pos.current_stop) or (
                pos.side == TradeSide.SHORT and b_high >= pos.current_stop
            )
            if hit_stop:
                reason = "Breakeven Stop (Kâr Koruma)" if pos.trimmed_partial else "Initial Stop-Loss"
                closed = self._close_shares(
                    state, pos, pos.shares, pos.current_stop, timestamp_iso, bar_date, reason, is_partial=False
                )
                events.append(closed)
                if not pos.trimmed_partial:
                    state.reentry_used_today[pos.ticker] = state.reentry_used_today.get(pos.ticker, 0) + 1
                continue

            # 2) +3.5R kısmi kâr alma (%15 sat, stop -> breakeven)
            if not pos.trimmed_partial:
                target_r = self.settings.partial_trim_r
                if pos.side == TradeSide.LONG:
                    target_price = pos.entry_price + pos.entry_r_price_diff * target_r
                    hit_partial = b_high >= target_price
                else:
                    target_price = pos.entry_price - pos.entry_r_price_diff * target_r
                    hit_partial = b_low <= target_price

                if hit_partial:
                    trim_shares = round(pos.shares * self.settings.partial_trim_fraction, 4)
                    if trim_shares > 0 and trim_shares < pos.shares:
                        partial_trade = self._close_shares(
                            state,
                            pos,
                            trim_shares,
                            target_price,
                            timestamp_iso,
                            bar_date,
                            f"+{target_r:.1f}R Kısmi Kâr (%{int(self.settings.partial_trim_fraction*100)}) — Stop Başabaş",
                            is_partial=True,
                        )
                        events.append(partial_trade)
                        pos.shares = round(pos.shares - trim_shares, 4)
                        pos.trimmed_partial = True
                        pos.partial_realized_pnl = round(pos.partial_realized_pnl + partial_trade.realized_pnl, 4)
                        pos.current_stop = pos.entry_price

            remaining_positions.append(pos)

        state.positions = remaining_positions
        return events

    def manage_eod_trailing_exits(
        self,
        state: PortfolioState,
        daily_map: Dict[str, pd.DataFrame],
        timestamp_iso: str,
        bar_date: str,
    ) -> List[ClosedTrade]:
        """
        Gün sonu kapanış bazlı 9 EMA trailing çıkışı (sadece giriş gününden sonraki günlerde).
        Ayrıca short pozisyonlara günlük %0,01 ödünç maliyeti uygular.
        """
        events: List[ClosedTrade] = []
        remaining: List[Position] = []

        for pos in state.positions:
            df = daily_map.get(pos.ticker)
            if df is None or len(df) < 12:
                remaining.append(pos)
                continue

            close_series = df["Close"].astype(float)
            last_close = float(close_series.iloc[-1])
            ema9 = float(compute_ema(close_series, 9).iloc[-1])
            pos.last_price = round(last_close, 4)
            state.last_prices[pos.ticker] = pos.last_price

            # Short borrow ücreti (gerçekçilik)
            if pos.side == TradeSide.SHORT:
                fee = round(pos.shares * last_close * self.settings.short_borrow_daily_pct, 4)
                state.cash -= fee
                pos.borrow_fees_paid = round(pos.borrow_fees_paid + fee, 4)

            # Giriş gününde EOD 9 EMA ile erken atılma yok
            if pos.entry_bar_date == bar_date:
                remaining.append(pos)
                continue

            broken_ema9 = (pos.side == TradeSide.LONG and last_close < ema9) or (
                pos.side == TradeSide.SHORT and last_close > ema9
            )
            if broken_ema9:
                reason = "Günlük Kapanış 9 EMA Altında (Trailing Exit)" if pos.side == TradeSide.LONG else "Günlük Kapanış 9 EMA Üstünde (Short Trailing Exit)"
                closed = self._close_shares(
                    state, pos, pos.shares, last_close, timestamp_iso, bar_date, reason, is_partial=False
                )
                events.append(closed)
                continue

            remaining.append(pos)

        state.positions = remaining
        return events

    def record_daily_snapshot(
        self,
        state: PortfolioState,
        current_prices: Dict[str, float],
        regime: MarketRegime,
        date_str: str,
        notes_tr: str = "",
    ) -> DailySnapshot:
        """Gün sonu özet metriklerini hesaplar ve portföy tarihçesine ekler."""
        equity, gross_exp, _ = compute_equity_and_exposure(state, current_prices)
        if equity > state.peak_equity:
            state.peak_equity = equity

        prev_equity = (
            state.daily_snapshots[-1].equity
            if state.daily_snapshots and state.daily_snapshots[-1].date_str != date_str
            else (
                state.daily_snapshots[-2].equity
                if len(state.daily_snapshots) >= 2 and state.daily_snapshots[-1].date_str == date_str
                else state.initial_capital
            )
        )
        daily_pnl = round(equity - prev_equity, 2)
        daily_ret = round(((equity / prev_equity) - 1.0) * 100.0, 2) if prev_equity > 0 else 0.0
        cum_ret = round(((equity / state.initial_capital) - 1.0) * 100.0, 2) if state.initial_capital > 0 else 0.0
        margin_ratio = round(gross_exp / equity, 2) if equity > 0 else 0.0

        # Sadece tam kapanmış işlemler üzerinden Win Rate / Avg R / Profit Factor
        full_closed = [t for t in state.closed_trades if not t.is_partial]
        if full_closed:
            wins = [t for t in full_closed if t.realized_pnl > 0]
            losses = [t for t in full_closed if t.realized_pnl <= 0]
            win_rate = round((len(wins) / len(full_closed)) * 100.0, 1)
            avg_r = round(sum(t.realized_r for t in full_closed) / len(full_closed), 2)
            gross_win = sum(t.realized_pnl for t in wins)
            gross_loss = abs(sum(t.realized_pnl for t in losses))
            pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
        else:
            win_rate = 0.0
            avg_r = 0.0
            pf = 0.0

        closed_today = sum(1 for t in state.closed_trades if t.exit_bar_date == date_str)

        snap = DailySnapshot(
            date_str=date_str,
            equity=round(equity, 2),
            cash=round(state.cash, 2),
            gross_exposure=round(gross_exp, 2),
            margin_ratio=margin_ratio,
            daily_pnl=daily_pnl,
            daily_return_pct=daily_ret,
            cumulative_return_pct=cum_ret,
            regime=regime,
            win_rate=win_rate,
            avg_r=avg_r,
            profit_factor=pf,
            open_count=len(state.positions),
            closed_today_count=closed_today,
            notes_tr=notes_tr,
        )

        # Aynı tarih varsa güncelle, yoksa ekle
        if state.daily_snapshots and state.daily_snapshots[-1].date_str == date_str:
            state.daily_snapshots[-1] = snap
        else:
            state.daily_snapshots.append(snap)
        return snap
