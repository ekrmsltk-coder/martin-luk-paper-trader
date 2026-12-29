"""Martin Luk Pozisyon Boyutu, Dinamik Risk ve Progressive Exposure (Kazanılmış Kaldıraç) Motoru."""

from __future__ import annotations

from typing import Dict, Tuple

from src.config import Settings
from src.models import MarketRegime, PortfolioState, SetupType, TradeSide, TradeSignal


def compute_equity_and_exposure(
    state: PortfolioState, current_prices: Dict[str, float]
) -> Tuple[float, float, float]:
    """
    Güncel toplam özsermaye, brüt pozisyon büyüklüğü ve gerçekleşmemiş K/Z'yi hesaplar.
    LONG:  cash + (shares * price)
    SHORT: cash - (shares * price)  [short açılırken satış tutarı cash'e eklenir]
    """
    long_value = 0.0
    short_liability = 0.0
    unrealized_pnl = 0.0

    for pos in state.positions:
        price = current_prices.get(pos.ticker, pos.last_price or pos.entry_price)
        if pos.side == TradeSide.LONG:
            long_value += pos.shares * price
            unrealized_pnl += (price - pos.entry_price) * pos.shares
        else:
            short_liability += pos.shares * price
            unrealized_pnl += (pos.entry_price - price) * pos.shares

    equity = state.cash + long_value - short_liability
    gross_exposure = long_value + short_liability
    return round(equity, 4), round(gross_exposure, 4), round(unrealized_pnl, 4)


def compute_trade_sizing(
    state: PortfolioState,
    signal: TradeSignal,
    regime: MarketRegime,
    settings: Settings,
    current_prices: Dict[str, float] | None = None,
) -> Tuple[float, float, str]:
    """
    Martin Luk pozisyon boyutlandırma kurallarını uygular:
      Position Size = (Sizing Base * Risk %) / Stop Mesafesi (%)
    Döndürür: (shares, risk_dollars, reject_reason)
    """
    prices = current_prices or state.last_prices
    equity, gross_exposure, unrealized_pnl = compute_equity_and_exposure(state, prices)
    if equity <= 0:
        return 0.0, 0.0, "Özsermaye sıfır veya negatif."

    # Aynı hissede açık pozisyon var mı?
    if any(p.ticker == signal.ticker for p in state.positions):
        return 0.0, 0.0, f"{signal.ticker} için zaten açık pozisyon var."

    # Drawdown ve rejim bazlı dinamik risk
    peak = max(state.peak_equity, equity)
    drawdown_pct = ((peak - equity) / peak) * 100.0 if peak > 0 else 0.0
    if regime == MarketRegime.CHOP or drawdown_pct >= 8.0:
        risk_pct = settings.chop_risk_pct
    else:
        risk_pct = settings.base_risk_pct

    # Martin Luk kuralı: Hesap > %50 büyüdükten sonra boyutlandırmayı hesap büyümesinden yavaş büyüt
    sizing_base = equity * 0.85 if equity > state.initial_capital * 1.5 else equity
    risk_dollars = sizing_base * risk_pct

    stop_dist = abs(signal.entry_price - signal.stop_price)
    if stop_dist <= 0 or signal.entry_price <= 0:
        return 0.0, 0.0, "Geçersiz giriş/stop fiyatı."

    stop_pct = stop_dist / signal.entry_price
    if stop_pct < settings.min_stop_pct * 0.9 or stop_pct > settings.max_stop_pct * 1.05:
        return 0.0, 0.0, f"Stop mesafesi sınır dışı (%{stop_pct*100:.2f})."

    # İstenen pozisyon tutarı
    desired_notional = risk_dollars / stop_pct

    # Tekil pozisyon üst sınırı (%35, parabolik short ve kâr yastığı varsa %50)
    realized_cushion = max(0.0, equity - state.initial_capital)
    total_cushion = unrealized_pnl + realized_cushion

    max_pos_pct = (
        settings.max_parabolic_short_equity_pct
        if signal.setup_type == SetupType.PARABOLIC_SHORT and total_cushion > 0
        else settings.max_position_equity_pct
    )
    max_single_notional = equity * max_pos_pct
    notional = min(desired_notional, max_single_notional)

    # Progressive Exposure: Sadece kazanılmış kâr yastığı ve uygun rejimle 1.0x -> 2.0x margin
    if total_cushion > 0 and regime in (MarketRegime.BULL_THRUST, MarketRegime.BEAR_DISTRIBUTION):
        # Her %5 kâr yastığında +0.5x maruziyet hakkı, maks settings.max_margin_mult
        cushion_pct = total_cushion / equity
        allowed_mult = min(settings.max_margin_mult, 1.0 + (cushion_pct / 0.05) * 0.5)
    elif total_cushion > 0 and regime == MarketRegime.BULL_PULLBACK:
        cushion_pct = total_cushion / equity
        allowed_mult = min(1.5, 1.0 + (cushion_pct / 0.05) * 0.25)
    else:
        allowed_mult = 1.0

    max_gross = equity * allowed_mult
    remaining_capacity = max_gross - gross_exposure
    if remaining_capacity < 25.0:
        return (
            0.0,
            0.0,
            f"Progressive Exposure limiti dolu (Kapasite: ${remaining_capacity:.2f}, Limit: {allowed_mult:.2f}x).",
        )

    notional = min(notional, remaining_capacity)
    if notional < 25.0:
        return 0.0, 0.0, f"Hesaplanan pozisyon çok küçük (${notional:.2f})."

    shares = round(notional / signal.entry_price, 4)
    actual_risk = round(shares * stop_dist, 4)
    return shares, actual_risk, ""
