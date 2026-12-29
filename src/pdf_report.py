"""Matplotlib grafikli ve ReportLab tabanlı Türkçe Eğitici PDF Rapor Üreticisi."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.indicators import compute_anchored_vwap, compute_ema, compute_intraday_vwap
from src.models import (
    ClosedTrade,
    DailySnapshot,
    PortfolioState,
    Position,
    TradeSide,
    WatchlistTier,
)

# Renk paleti (modern, yüksek kontrastlı finansal eğitim teması)
NAVY = colors.HexColor("#0F172A")
SLATE = colors.HexColor("#334155")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
GREEN = colors.HexColor("#047857")
RED = colors.HexColor("#B91C1C")
BLUE = colors.HexColor("#1D4ED8")
AMBER = colors.HexColor("#B45309")

FONT_REG = "DejaVuSansTR"
FONT_BOLD = "DejaVuSansTR-Bold"
_FONTS_REGISTERED = False


def _ensure_turkish_fonts() -> None:
    """Matplotlib içindeki DejaVuSans fontlarını ReportLab'e kaydeder (ğ, ü, ş, ı, İ, ö, ç tam destek)."""
    global _FONTS_REGISTERED
    if _FONTS_REGISTERED:
        return
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    reg_path = font_dir / "DejaVuSans.ttf"
    bold_path = font_dir / "DejaVuSans-Bold.ttf"
    if not reg_path.exists():
        raise FileNotFoundError(f"Türkçe font bulunamadı: {reg_path}")
    pdfmetrics.registerFont(TTFont(FONT_REG, str(reg_path)))
    pdfmetrics.registerFont(TTFont(FONT_BOLD, str(bold_path if bold_path.exists() else reg_path)))
    registerFontFamily(
        FONT_REG,
        normal=FONT_REG,
        bold=FONT_BOLD,
        italic=FONT_REG,
        boldItalic=FONT_BOLD,
    )
    _FONTS_REGISTERED = True


def _build_styles() -> Dict[str, ParagraphStyle]:
    _ensure_turkish_fonts()
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TRTitle",
            parent=base["Title"],
            fontName=FONT_BOLD,
            fontSize=17,
            leading=22,
            textColor=colors.white,
            alignment=0,
        ),
        "subtitle": ParagraphStyle(
            "TRSubtitle",
            parent=base["Normal"],
            fontName=FONT_REG,
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#CBD5E1"),
        ),
        "h2": ParagraphStyle(
            "TRH2",
            parent=base["Heading2"],
            fontName=FONT_BOLD,
            fontSize=12,
            leading=16,
            textColor=NAVY,
            spaceBefore=8,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "TRBody",
            parent=base["Normal"],
            fontName=FONT_REG,
            fontSize=8.8,
            leading=13,
            textColor=colors.HexColor("#1E293B"),
        ),
        "small": ParagraphStyle(
            "TRSmall",
            parent=base["Normal"],
            fontName=FONT_REG,
            fontSize=7.8,
            leading=11,
            textColor=SLATE,
        ),
        "cell_b": ParagraphStyle(
            "TRCellB",
            parent=base["Normal"],
            fontName=FONT_BOLD,
            fontSize=8.2,
            leading=10.5,
            textColor=NAVY,
        ),
        "cell": ParagraphStyle(
            "TRCell",
            parent=base["Normal"],
            fontName=FONT_REG,
            fontSize=7.8,
            leading=10,
            textColor=colors.HexColor("#1E293B"),
        ),
    }


def _safe_xml(text: str) -> str:
    """ReportLab Paragraph içinde XML özel karakterlerini kaçışlar."""
    return (
        str(text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )


def render_equity_curve_chart(snapshots: List[DailySnapshot], initial_capital: float) -> io.BytesIO:
    """Sermaye eğrisi grafiğini PNG BytesIO olarak üretir."""
    fig, ax = plt.subplots(figsize=(7.6, 2.6), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8FAFC")

    if snapshots:
        dates = [s.date_str for s in snapshots]
        equities = [s.equity for s in snapshots]
        x = np.arange(len(dates))
        ax.plot(x, equities, color="#1D4ED8", linewidth=2.2, marker="o", markersize=4, label="Özsermaye ($)")
        ax.fill_between(
            x,
            initial_capital,
            equities,
            where=[e >= initial_capital for e in equities],
            color="#10B981",
            alpha=0.14,
            interpolate=True,
        )
        ax.fill_between(
            x,
            initial_capital,
            equities,
            where=[e < initial_capital for e in equities],
            color="#EF4444",
            alpha=0.14,
            interpolate=True,
        )
        step = max(1, len(dates) // 8)
        ax.set_xticks(x[::step])
        ax.set_xticklabels(dates[::step], fontsize=7.5, color="#334155")
    else:
        ax.plot([0, 1], [initial_capital, initial_capital], color="#1D4ED8", linewidth=2.0)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Başlangıç", "Bugün"], fontsize=7.5, color="#334155")

    ax.axhline(initial_capital, color="#64748B", linestyle="--", linewidth=1.0, label=f"Başlangıç (${initial_capital:.0f})")
    ax.set_title("Sanal Portföy Sermaye Eğrisi ($1.000 Başlangıç)", fontsize=10, fontweight="bold", color="#0F172A", pad=8)
    ax.set_ylabel("Değer ($)", fontsize=8, color="#334155")
    ax.grid(True, linestyle=":", alpha=0.5, color="#CBD5E1")
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="best")
    ax.tick_params(axis="y", labelsize=7.5, colors="#334155")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf


def render_r_distribution_chart(closed_trades: List[ClosedTrade]) -> io.BytesIO:
    """Aylık rapor için R-katı dağılım histogramı."""
    full = [t.realized_r for t in closed_trades if not t.is_partial]
    fig, ax = plt.subplots(figsize=(7.6, 2.5), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8FAFC")

    if full:
        bar_colors = ["#059669" if r > 0 else "#DC2626" for r in full]
        x = np.arange(len(full))
        ax.bar(x, full, color=bar_colors, alpha=0.85, width=0.7)
        ax.axhline(0, color="#0F172A", linewidth=0.9)
        ax.set_xticks(x[:: max(1, len(x) // 12)])
        ax.set_xlabel("İşlem Sırası", fontsize=8, color="#334155")
        ax.set_ylabel("Gerçekleşen R", fontsize=8, color="#334155")
    else:
        ax.text(0.5, 0.5, "Henüz kapanmış işlem yok", ha="center", va="center", transform=ax.transAxes, fontsize=9, color="#64748B")

    ax.set_title("İşlem Bazlı R-Katı Dağılımı (Asimetri Analizi)", fontsize=10, fontweight="bold", color="#0F172A", pad=8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#CBD5E1")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf


def _draw_candles(ax, df: pd.DataFrame) -> None:
    """Basit ve keskin OHLC mum çizici."""
    x = np.arange(len(df))
    opens = df["Open"].astype(float).values
    highs = df["High"].astype(float).values
    lows = df["Low"].astype(float).values
    closes = df["Close"].astype(float).values

    for i in range(len(df)):
        up = closes[i] >= opens[i]
        color = "#059669" if up else "#DC2626"
        ax.plot([x[i], x[i]], [lows[i], highs[i]], color=color, linewidth=0.8, zorder=2)
        body_low = min(opens[i], closes[i])
        body_h = max(abs(closes[i] - opens[i]), (highs[i] - lows[i]) * 0.04 + 1e-4)
        rect = plt.Rectangle((x[i] - 0.3, body_low), 0.6, body_h, facecolor=color, edgecolor=color, linewidth=0.5, zorder=3)
        ax.add_patch(rect)


def render_trade_dual_chart(
    ticker: str,
    daily_df: Optional[pd.DataFrame],
    intraday_df: Optional[pd.DataFrame],
    entry_price: float,
    stop_price: float,
    exit_price: Optional[float],
    side: TradeSide,
    setup_label: str,
) -> io.BytesIO:
    """Günlük (9/21/50 EMA + AVWAP) ve 5dk Gün İçi (VWAP + Giriş/Stop/Çıkış) çift panel grafik."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.7, 3.0), dpi=150)
    fig.patch.set_facecolor("white")

    # Sol Panel: Günlük grafik (son 50 bar)
    ax1.set_facecolor("#F8FAFC")
    if daily_df is not None and len(daily_df) >= 10:
        sub = daily_df.iloc[-55:].copy()
        ema9 = compute_ema(daily_df["Close"], 9).iloc[-len(sub) :].values
        ema21 = compute_ema(daily_df["Close"], 21).iloc[-len(sub) :].values
        ema50 = compute_ema(daily_df["Close"], 50).iloc[-len(sub) :].values
        avwap = compute_anchored_vwap(daily_df).iloc[-len(sub) :].values

        x = np.arange(len(sub))
        _draw_candles(ax1, sub)
        ax1.plot(x, ema9, color="#2563EB", linewidth=1.1, label="9 EMA")
        ax1.plot(x, ema21, color="#D97706", linewidth=1.1, label="21 EMA")
        ax1.plot(x, ema50, color="#7C3AED", linewidth=1.1, label="50 EMA")
        if not np.all(np.isnan(avwap)):
            ax1.plot(x, avwap, color="#0F172A", linewidth=1.1, linestyle="--", label="AVWAP")

        ax1.axhline(entry_price, color="#0284C7", linestyle=":", linewidth=1.0, label=f"Giriş {entry_price:.2f}")
        ax1.axhline(stop_price, color="#DC2626", linestyle=":", linewidth=1.0, label=f"Stop {stop_price:.2f}")
        if exit_price is not None:
            ax1.axhline(exit_price, color="#059669", linestyle="-.", linewidth=1.0, label=f"Çıkış {exit_price:.2f}")

        idx_labels = [pd.to_datetime(d).strftime("%d/%m") for d in sub.index]
        step = max(1, len(idx_labels) // 6)
        ax1.set_xticks(x[::step])
        ax1.set_xticklabels(idx_labels[::step], fontsize=6.5, color="#334155")
        ax1.legend(fontsize=5.8, loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.85, edgecolor="#CBD5E1")
    else:
        ax1.text(0.5, 0.5, "Günlük veri yok", ha="center", va="center", transform=ax1.transAxes, fontsize=8, color="#64748B")

    ax1.set_title(f"{ticker} — Günlük (EMA 9/21/50 + AVWAP)", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax1.grid(True, linestyle=":", alpha=0.45, color="#CBD5E1")
    ax1.tick_params(axis="y", labelsize=6.8, colors="#334155")
    for spine in ["top", "right"]:
        ax1.spines[spine].set_visible(False)

    # Sağ Panel: 5dk Gün İçi grafik
    ax2.set_facecolor("#F8FAFC")
    if intraday_df is not None and len(intraday_df) >= 3:
        intra = intraday_df.iloc[-40:].copy()
        xi = np.arange(len(intra))
        _draw_candles(ax2, intra)
        vwap = compute_intraday_vwap(intra).values
        ax2.plot(xi, vwap, color="#0F172A", linewidth=1.1, linestyle="--", label="VWAP")
        ax2.axhline(entry_price, color="#0284C7", linestyle="-", linewidth=1.0, label="Giriş")
        ax2.axhline(stop_price, color="#DC2626", linestyle="--", linewidth=1.0, label="Stop")
        if exit_price is not None:
            ax2.axhline(exit_price, color="#059669", linestyle="-.", linewidth=1.0, label="Çıkış")
        marker = "^" if side == TradeSide.LONG else "v"
        mcol = "#059669" if side == TradeSide.LONG else "#DC2626"
        ax2.scatter([xi[len(xi) // 2]], [entry_price], color=mcol, marker=marker, s=55, zorder=5)

        t_labels = [pd.to_datetime(d).strftime("%H:%M") for d in intra.index]
        step2 = max(1, len(t_labels) // 6)
        ax2.set_xticks(xi[::step2])
        ax2.set_xticklabels(t_labels[::step2], fontsize=6.5, color="#334155")
        ax2.legend(fontsize=6.0, loc="best", frameon=True, facecolor="white", framealpha=0.85, edgecolor="#CBD5E1")
    else:
        ax2.text(0.5, 0.5, "5dk gün içi veri yok", ha="center", va="center", transform=ax2.transAxes, fontsize=8, color="#64748B")

    ax2.set_title(f"5dk Tetik — {setup_label}", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax2.grid(True, linestyle=":", alpha=0.45, color="#CBD5E1")
    ax2.tick_params(axis="y", labelsize=6.8, colors="#334155")
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf


def _header_banner(title: str, subtitle: str, styles: Dict[str, ParagraphStyle]) -> Table:
    tbl = Table(
        [[Paragraph(_safe_xml(title), styles["title"])], [Paragraph(_safe_xml(subtitle), styles["subtitle"])]],
        colWidths=[18.2 * cm],
    )
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (0, 0), 12),
                ("BOTTOMPADDING", (0, 0), (0, 0), 2),
                ("TOPPADDING", (0, 1), (0, 1), 0),
                ("BOTTOMPADDING", (0, 1), (0, 1), 11),
            ]
        )
    )
    return tbl


def _checklist_table(checklist: Dict[str, bool], styles: Dict[str, ParagraphStyle]) -> Table:
    labels = {
        "1_Piyasa_Rejimi": "1. Piyasa Rejimi (QQQ/IWM)",
        "2_Sektor_Tema": "2. Sektör / Göreli Güç",
        "3_Likidite_ADR": "3. Likidite ($100M+) & ADR",
        "4_Gunluk_Yapi_EMA_AVWAP": "4. Günlük Yapı (EMA / AVWAP)",
        "5_Gunici_Tetik_Dar_Stop": "5. 5dk Tetik & Dar Stop",
    }
    rows = []
    for k, label in labels.items():
        ok = checklist.get(k, False)
        badge = '<font color="#047857"><b>GEÇTİ ✓</b></font>' if ok else '<font color="#B91C1C"><b>ZAYIF ✗</b></font>'
        rows.append([Paragraph(label, styles["cell"]), Paragraph(badge, styles["cell"])])
    tbl = Table(rows, colWidths=[6.2 * cm, 2.6 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return tbl


def generate_daily_pdf(
    state: PortfolioState,
    snapshot: DailySnapshot,
    today_trades: List[ClosedTrade],
    opened_today: List[Position],
    daily_map: Dict[str, pd.DataFrame],
    intraday_map: Dict[str, pd.DataFrame],
    ai_summary_tr: str,
) -> bytes:
    """Günlük Türkçe eğitici PDF raporu (grafikli işlem ders kartları dahil)."""
    styles = _build_styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.4 * cm,
        rightMargin=1.4 * cm,
        topMargin=1.2 * cm,
        bottomMargin=1.2 * cm,
        title=f"Martin Luk Gunluk Rapor - {snapshot.date_str}",
    )
    story = []

    # 1. SAYFA: ÖZET & SERMAYE EĞRİSİ
    story.append(
        _header_banner(
            "Martin Luk Sanal Trade Günlüğü & Eğitim Raporu",
            f"Tarih: {snapshot.date_str}  |  ABD Borsası Paper Trading ($1.000 Başlangıç)  |  Mod: {state.mode.upper()}",
            styles,
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    ret_color = "#047857" if snapshot.daily_pnl >= 0 else "#B91C1C"
    cum_color = "#047857" if snapshot.cumulative_return_pct >= 0 else "#B91C1C"
    kpi_data = [
        [
            Paragraph("<b>Özsermaye</b>", styles["small"]),
            Paragraph("<b>Günlük K/Z</b>", styles["small"]),
            Paragraph("<b>Toplam Getiri</b>", styles["small"]),
            Paragraph("<b>Kazanma Oranı</b>", styles["small"]),
            Paragraph("<b>Ort. R-Katı</b>", styles["small"]),
            Paragraph("<b>Margin Oranı</b>", styles["small"]),
        ],
        [
            Paragraph(f"<b>${snapshot.equity:.2f}</b>", styles["cell_b"]),
            Paragraph(f'<font color="{ret_color}"><b>${snapshot.daily_pnl:+.2f} ({snapshot.daily_return_pct:+.2f}%)</b></font>', styles["cell"]),
            Paragraph(f'<font color="{cum_color}"><b>{snapshot.cumulative_return_pct:+.2f}%</b></font>', styles["cell"]),
            Paragraph(f"<b>%{snapshot.win_rate:.1f}</b>", styles["cell_b"]),
            Paragraph(f"<b>{snapshot.avg_r:+.2f}R</b>", styles["cell_b"]),
            Paragraph(f"<b>{snapshot.margin_ratio:.2f}x</b>", styles["cell_b"]),
        ],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[3.0 * cm, 3.6 * cm, 2.8 * cm, 3.0 * cm, 2.8 * cm, 3.0 * cm])
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                ("BACKGROUND", (0, 1), (-1, 1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 0.3 * cm))

    # Piyasa rejimi kutusu
    reg_text = state.last_regime.summary_tr if state.last_regime else f"Rejim: {snapshot.regime.value}"
    reg_tbl = Table(
        [[Paragraph(f"<b>Piyasa Rejimi:</b> {_safe_xml(reg_text)}", styles["body"])]],
        colWidths=[18.2 * cm],
    )
    reg_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
                ("BOX", (0, 0), (-1, -1), 0.8, BLUE),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(reg_tbl)
    story.append(Spacer(1, 0.3 * cm))

    # Sermaye eğrisi grafiği
    eq_buf = render_equity_curve_chart(state.daily_snapshots, state.initial_capital)
    story.append(Image(eq_buf, width=18.0 * cm, height=6.1 * cm))
    story.append(Spacer(1, 0.25 * cm))

    # AI Günlük Koçluk Notu
    story.append(Paragraph("Gemini AI Günlük Koçluk Değerlendirmesi", styles["h2"]))
    ai_tbl = Table([[Paragraph(_safe_xml(ai_summary_tr), styles["body"])]], colWidths=[18.2 * cm])
    ai_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, GREEN),
                ("BOX", (0, 0), (-1, -1), 0.4, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(ai_tbl)
    story.append(Spacer(1, 0.3 * cm))

    # Watchlist özeti (ilk 10 lider / parabolik)
    story.append(Paragraph("Öne Çıkan İzleme Listesi (Leading &amp; Parabolic)", styles["h2"]))
    wl_rows = [[
        Paragraph("<b>Hisse</b>", styles["small"]),
        Paragraph("<b>Tema</b>", styles["small"]),
        Paragraph("<b>Kategori</b>", styles["small"]),
        Paragraph("<b>Fiyat</b>", styles["small"]),
        Paragraph("<b>ADR%</b>", styles["small"]),
        Paragraph("<b>RS 60G</b>", styles["small"]),
        Paragraph("<b>Hft 9EMA</b>", styles["small"]),
    ]]
    top_wl = [
        w for w in state.watchlist
        if w.tier in (WatchlistTier.LEADING, WatchlistTier.PARABOLIC, WatchlistTier.LAGGING)
    ][:10]
    if top_wl:
        for w in top_wl:
            tier_tr = {
                WatchlistTier.LEADING: "Lider",
                WatchlistTier.PARABOLIC: "Parabolik",
                WatchlistTier.LAGGING: "Zayıf/Short",
                WatchlistTier.MEDIOCRE: "Orta",
            }[w.tier]
            wl_rows.append([
                Paragraph(f"<b>{w.ticker}</b>", styles["cell"]),
                Paragraph(w.theme, styles["cell"]),
                Paragraph(tier_tr, styles["cell"]),
                Paragraph(f"${w.price:.2f}", styles["cell"]),
                Paragraph(f"%{w.adr_pct:.1f}", styles["cell"]),
                Paragraph(f"{w.rs_60d:+.1f}%", styles["cell"]),
                Paragraph(f"{w.weekly_ema9_ext_pct:+.1f}%", styles["cell"]),
            ])
    else:
        wl_rows.append([Paragraph("Henüz tarama verisi yok.", styles["cell"])] + [Paragraph("", styles["cell"])] * 6)

    wl_tbl = Table(wl_rows, colWidths=[1.8 * cm, 3.6 * cm, 2.5 * cm, 2.3 * cm, 2.2 * cm, 2.8 * cm, 3.0 * cm])
    wl_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    story.append(wl_tbl)

    # Açık pozisyonlar özeti (varsa)
    if state.positions:
        story.append(Spacer(1, 0.3 * cm))
        story.append(Paragraph(f"Güncel Açık Pozisyonlar ({len(state.positions)})", styles["h2"]))
        op_rows = [[
            Paragraph("<b>Hisse</b>", styles["small"]),
            Paragraph("<b>Yön</b>", styles["small"]),
            Paragraph("<b>Kurulum</b>", styles["small"]),
            Paragraph("<b>Giriş</b>", styles["small"]),
            Paragraph("<b>Güncel</b>", styles["small"]),
            Paragraph("<b>Stop</b>", styles["small"]),
            Paragraph("<b>Açık K/Z</b>", styles["small"]),
        ]]
        for p in state.positions:
            cur = p.last_price or p.entry_price
            upnl = (cur - p.entry_price) * p.shares if p.side == TradeSide.LONG else (p.entry_price - cur) * p.shares
            uc = "#047857" if upnl >= 0 else "#B91C1C"
            op_rows.append([
                Paragraph(f"<b>{p.ticker}</b>", styles["cell"]),
                Paragraph(p.side.value, styles["cell"]),
                Paragraph(p.setup_type.value, styles["cell"]),
                Paragraph(f"${p.entry_price:.2f}", styles["cell"]),
                Paragraph(f"${cur:.2f}", styles["cell"]),
                Paragraph(f"${p.current_stop:.2f}", styles["cell"]),
                Paragraph(f'<font color="{uc}"><b>${upnl:+.2f}</b></font>', styles["cell"]),
            ])
        op_tbl = Table(op_rows, colWidths=[1.8 * cm, 1.5 * cm, 4.1 * cm, 2.3 * cm, 2.3 * cm, 2.3 * cm, 3.9 * cm])
        op_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                    ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ]
            )
        )
        story.append(op_tbl)

    # 2+ SAYFALAR: HER İŞLEM İÇİN ÖĞRETİCİ DERS KARTI
    for idx, trade in enumerate(today_trades, start=1):
        story.append(PageBreak())
        pnl_col = "#047857" if trade.realized_pnl >= 0 else "#B91C1C"
        tag = "KISMİ KÂR" if trade.is_partial else "KAPANAN İŞLEM"
        story.append(
            _header_banner(
                f"İşlem Ders Kartı #{idx}: {trade.ticker} ({trade.side.value} — {trade.setup_type.value})",
                f"{tag}  |  K/Z: ${trade.realized_pnl:+.2f} ({trade.realized_r:+.2f}R)  |  Çıkış: {trade.exit_reason}",
                styles,
            )
        )
        story.append(Spacer(1, 0.3 * cm))

        chart_buf = render_trade_dual_chart(
            ticker=trade.ticker,
            daily_df=daily_map.get(trade.ticker),
            intraday_df=intraday_map.get(trade.ticker),
            entry_price=trade.entry_price,
            stop_price=trade.initial_stop,
            exit_price=trade.exit_price,
            side=trade.side,
            setup_label=trade.setup_type.value,
        )
        story.append(Image(chart_buf, width=18.2 * cm, height=7.1 * cm))
        story.append(Spacer(1, 0.3 * cm))

        metrics_rows = [
            [Paragraph("<b>Giriş Fiyatı</b>", styles["cell"]), Paragraph(f"${trade.entry_price:.2f}", styles["cell"])],
            [Paragraph("<b>Çıkış Fiyatı</b>", styles["cell"]), Paragraph(f"${trade.exit_price:.2f}", styles["cell"])],
            [Paragraph("<b>İlk Stop-Loss</b>", styles["cell"]), Paragraph(f"${trade.initial_stop:.2f}", styles["cell"])],
            [Paragraph("<b>Riske Edilen ($)</b>", styles["cell"]), Paragraph(f"${trade.risk_dollars:.2f}", styles["cell"])],
            [Paragraph("<b>Sonuç ($ / R)</b>", styles["cell"]), Paragraph(f'<font color="{pnl_col}"><b>${trade.realized_pnl:+.2f} ({trade.realized_r:+.2f}R)</b></font>', styles["cell"])],
        ]
        m_tbl = Table(metrics_rows, colWidths=[4.2 * cm, 4.6 * cm])
        m_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        dual_info = Table(
            [
                [Paragraph("<b>İşlem Matematiği</b>", styles["small"]), Paragraph("<b>5 Katmanlı Martin Luk Hunisi</b>", styles["small"])],
                [m_tbl, _checklist_table(trade.checklist, styles)],
            ],
            colWidths=[9.1 * cm, 9.1 * cm],
        )
        dual_info.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        story.append(dual_info)
        story.append(Spacer(1, 0.35 * cm))

        story.append(Paragraph("Giriş Tezi (Neden Girdik?)", styles["h2"]))
        story.append(Paragraph(_safe_xml(trade.thesis_tr or "Martin Luk kural seti tetiklendi."), styles["body"]))
        story.append(Spacer(1, 0.25 * cm))

        story.append(Paragraph("Bu İşlemden Ne Öğrendik? (Gemini AI Analizi)", styles["h2"]))
        lesson_tbl = Table([[Paragraph(_safe_xml(trade.ai_lesson_tr or "Planlı risk yönetimi uygulandı."), styles["body"])]], colWidths=[18.2 * cm])
        lesson_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEFCE8")),
                    ("LINEBEFORE", (0, 0), (0, -1), 3.0, AMBER),
                    ("BOX", (0, 0), (-1, -1), 0.4, BORDER),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ]
            )
        )
        story.append(lesson_tbl)

    # Bugün açılan ama hâlâ açık olan pozisyonların ders kartları
    for p_idx, pos in enumerate(opened_today, start=1):
        story.append(PageBreak())
        story.append(
            _header_banner(
                f"Açık İşlem Kartı #{p_idx}: {pos.ticker} ({pos.side.value} — {pos.setup_type.value})",
                f"Giriş: ${pos.entry_price:.2f}  |  Stop: ${pos.current_stop:.2f}  |  Risk: ${pos.risk_dollars:.2f}",
                styles,
            )
        )
        story.append(Spacer(1, 0.3 * cm))
        chart_buf = render_trade_dual_chart(
            ticker=pos.ticker,
            daily_df=daily_map.get(pos.ticker),
            intraday_df=intraday_map.get(pos.ticker),
            entry_price=pos.entry_price,
            stop_price=pos.initial_stop,
            exit_price=None,
            side=pos.side,
            setup_label=pos.setup_type.value,
        )
        story.append(Image(chart_buf, width=18.2 * cm, height=7.1 * cm))
        story.append(Spacer(1, 0.3 * cm))
        story.append(_checklist_table(pos.checklist, styles))
        story.append(Spacer(1, 0.3 * cm))
        story.append(Paragraph("Giriş Tezi &amp; AI Yorumu", styles["h2"]))
        story.append(Paragraph(_safe_xml(pos.ai_entry_note_tr or pos.thesis_tr), styles["body"]))

    doc.build(story)
    buf.seek(0)
    return buf.read()


def generate_monthly_pdf(state: PortfolioState, ai_monthly_summary_tr: str) -> bytes:
    """30 günlük toplu Martin Luk Eğitim & Performans Kitapçığı PDF'i."""
    styles = _build_styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.4 * cm,
        rightMargin=1.4 * cm,
        topMargin=1.2 * cm,
        bottomMargin=1.2 * cm,
        title="Martin Luk Aylik Performans ve Egitim Raporu",
    )
    story = []
    final_eq = state.daily_snapshots[-1].equity if state.daily_snapshots else state.initial_capital
    tot_ret = ((final_eq / state.initial_capital) - 1.0) * 100.0 if state.initial_capital > 0 else 0.0

    story.append(
        _header_banner(
            "Martin Luk 1 Aylık Eğitim & Performans Kitapçığı",
            f"Başlangıç: ${state.initial_capital:.2f}  →  Bitiş: ${final_eq:.2f} ({tot_ret:+.2f}%)  |  Toplam Snapshot: {len(state.daily_snapshots)} gün",
            styles,
        )
    )
    story.append(Spacer(1, 0.35 * cm))
    story.append(Image(render_equity_curve_chart(state.daily_snapshots, state.initial_capital), width=18.0 * cm, height=6.0 * cm))
    story.append(Spacer(1, 0.25 * cm))
    story.append(Image(render_r_distribution_chart(state.closed_trades), width=18.0 * cm, height=5.8 * cm))
    story.append(Spacer(1, 0.3 * cm))

    # Kurulum bazlı kırılım tablosu
    story.append(Paragraph("Kurulum Tipi Bazlı Performans", styles["h2"]))
    stats: Dict[str, List[ClosedTrade]] = {}
    for t in state.closed_trades:
        if t.is_partial:
            continue
        stats.setdefault(t.setup_type.value, []).append(t)

    s_rows = [[
        Paragraph("<b>Kurulum</b>", styles["small"]),
        Paragraph("<b>İşlem</b>", styles["small"]),
        Paragraph("<b>Win Rate</b>", styles["small"]),
        Paragraph("<b>Ort. R</b>", styles["small"]),
        Paragraph("<b>Toplam K/Z</b>", styles["small"]),
    ]]
    if stats:
        for setup_name, trades in stats.items():
            wins = sum(1 for t in trades if t.realized_pnl > 0)
            wr = wins / len(trades) * 100.0
            avg_r = sum(t.realized_r for t in trades) / len(trades)
            tot_pnl = sum(t.realized_pnl for t in trades)
            s_rows.append([
                Paragraph(setup_name, styles["cell"]),
                Paragraph(str(len(trades)), styles["cell"]),
                Paragraph(f"%{wr:.1f}", styles["cell"]),
                Paragraph(f"{avg_r:+.2f}R", styles["cell"]),
                Paragraph(f"${tot_pnl:+.2f}", styles["cell"]),
            ])
    else:
        s_rows.append([Paragraph("Henüz tamamlanmış işlem yok.", styles["cell"])] + [Paragraph("", styles["cell"])] * 4)

    s_tbl = Table(s_rows, colWidths=[5.2 * cm, 2.5 * cm, 3.0 * cm, 3.5 * cm, 4.0 * cm])
    s_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(s_tbl)
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Aylık Baş Trader Değerlendirmesi", styles["h2"]))
    story.append(Paragraph(_safe_xml(ai_monthly_summary_tr), styles["body"]))

    doc.build(story)
    buf.seek(0)
    return buf.read()
