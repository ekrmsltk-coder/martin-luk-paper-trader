"""GitHub Pages için statik Türkçe Web Paneli ve PDF Görüntüleyici üreticisi."""

from __future__ import annotations

import html
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from src.config import Settings
from src.models import PortfolioState, TradeSide, WatchlistTier
from src.pdf_report import render_equity_curve_chart
from src.storage import LocalStorageBackend


def _fmt_size_kb(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.2f} MB"
    return f"{max(1, round(size_bytes / 1024))} KB"


def _render_static_html(state: PortfolioState, reports: List[Dict[str, Any]], built_at: str) -> str:
    snap = state.daily_snapshots[-1] if state.daily_snapshots else None
    equity = snap.equity if snap else state.cash
    cum_ret = snap.cumulative_return_pct if snap else ((equity / state.initial_capital) - 1.0) * 100.0 if state.initial_capital > 0 else 0.0
    daily_pnl = snap.daily_pnl if snap else 0.0
    daily_ret = snap.daily_return_pct if snap else 0.0
    win_rate = snap.win_rate if snap else 0.0
    avg_r = snap.avg_r if snap else 0.0
    margin_ratio = snap.margin_ratio if snap else 0.0
    regime_label = snap.regime.value if snap else (state.last_regime.regime.value if state.last_regime else "BEKLEMEDE")
    regime_summary = html.escape(state.last_regime.summary_tr if state.last_regime else "İlk canlı tarama bekleniyor; piyasa verisi çekildiğinde güncellenecektir.")
    ai_note = html.escape(snap.notes_tr if snap and snap.notes_tr else "Henüz günlük koçluk notu oluşturulmadı.")

    def color_cls(val: float) -> str:
        return "pos" if val > 0 else ("neg" if val < 0 else "neu")

    # PDF rapor satırları
    if reports:
        report_rows = []
        for r in reports:
            fname = str(r["filename"])
            efname = html.escape(fname)
            updated = html.escape(str(r.get("updated_at", ""))[:19].replace("T", " "))
            size_txt = _fmt_size_kb(int(r.get("size_bytes", 0)))
            kind = "Aylık Kitapçık" if "monthly" in fname.lower() else "Günlük Rapor"
            report_rows.append(
                f"<tr>"
                f"<td><strong>{efname}</strong></td>"
                f"<td><span class='badge'>{kind}</span></td>"
                f"<td>{updated}</td>"
                f"<td>{size_txt}</td>"
                f"<td class='actions'>"
                f"<a class='btn btn-primary' href='reports/{efname}' target='_blank' rel='noopener'>Tarayıcıda Aç</a> "
                f"<a class='btn btn-ghost' href='reports/{efname}' download='{efname}'>İndir</a>"
                f"</td>"
                f"</tr>"
            )
        reports_html = "\n".join(report_rows)
    else:
        reports_html = "<tr><td colspan='5' class='empty'>Henüz oluşturulmuş canlı PDF raporu yok. İlk görev tamamlandığında burada görünecektir.</td></tr>"

    # Açık pozisyonlar
    if state.positions:
        pos_rows = []
        for p in state.positions:
            cur = p.last_price or p.entry_price
            upnl = (cur - p.entry_price) * p.shares if p.side == TradeSide.LONG else (p.entry_price - cur) * p.shares
            pos_rows.append(
                f"<tr>"
                f"<td><strong>{html.escape(p.ticker)}</strong></td>"
                f"<td>{html.escape(p.side.value)}</td>"
                f"<td>{html.escape(p.setup_type.value)}</td>"
                f"<td>${p.entry_price:.2f}</td>"
                f"<td>${cur:.2f}</td>"
                f"<td>${p.current_stop:.2f}</td>"
                f"<td class='{color_cls(upnl)}'><strong>${upnl:+.2f}</strong></td>"
                f"</tr>"
            )
        pos_html = "\n".join(pos_rows)
    else:
        pos_html = "<tr><td colspan='7' class='empty'>Şu an açık pozisyon yok.</td></tr>"

    # Son kapanan işlemler
    recent_closed = list(reversed(state.closed_trades[-20:]))
    if recent_closed:
        closed_rows = []
        for t in recent_closed:
            closed_rows.append(
                f"<tr>"
                f"<td><strong>{html.escape(t.ticker)}</strong></td>"
                f"<td>{html.escape(t.side.value)}</td>"
                f"<td>{html.escape(t.setup_type.value)}</td>"
                f"<td>${t.entry_price:.2f} &rarr; ${t.exit_price:.2f}</td>"
                f"<td class='{color_cls(t.realized_pnl)}'><strong>${t.realized_pnl:+.2f} ({t.realized_r:+.2f}R)</strong></td>"
                f"<td>{html.escape(t.exit_reason)}</td>"
                f"</tr>"
            )
        closed_html = "\n".join(closed_rows)
    else:
        closed_html = "<tr><td colspan='6' class='empty'>Henüz kapanmış işlem yok.</td></tr>"

    # İzleme listesi
    top_wl = [
        w for w in state.watchlist
        if w.tier in (WatchlistTier.LEADING, WatchlistTier.PARABOLIC, WatchlistTier.LAGGING)
    ][:18]
    if top_wl:
        wl_rows = []
        tier_map = {
            WatchlistTier.LEADING: "Lider",
            WatchlistTier.PARABOLIC: "Parabolik",
            WatchlistTier.LAGGING: "Zayıf / Short",
            WatchlistTier.MEDIOCRE: "Orta",
        }
        for w in top_wl:
            wl_rows.append(
                f"<tr>"
                f"<td><strong>{html.escape(w.ticker)}</strong></td>"
                f"<td>{html.escape(w.theme)}</td>"
                f"<td><span class='badge'>{tier_map[w.tier]}</span></td>"
                f"<td>${w.price:.2f}</td>"
                f"<td>%{w.adr_pct:.1f}</td>"
                f"<td class='{color_cls(w.rs_60d)}'>{w.rs_60d:+.1f}%</td>"
                f"<td>{w.weekly_ema9_ext_pct:+.1f}%</td>"
                f"</tr>"
            )
        wl_html = "\n".join(wl_rows)
    else:
        wl_html = "<tr><td colspan='7' class='empty'>Henüz tarama verisi yok.</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Martin Luk Sanal Trade Paneli</title>
  <style>
    :root {{
      --bg: #0b1120;
      --card: #111827;
      --border: #1f2937;
      --text: #e5e7eb;
      --muted: #9ca3af;
      --accent: #3b82f6;
      --green: #10b981;
      --red: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; padding: 24px 16px 48px; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 20px; padding-bottom: 16px; border-bottom: 1px solid var(--border);
    }}
    h1 {{ margin: 0; font-size: 1.45rem; }}
    .sub {{ color: var(--muted); font-size: 0.9rem; margin-top: 2px; }}
    .regime-pill {{
      background: rgba(59, 130, 246, 0.16); color: #93c5fd;
      border: 1px solid rgba(59, 130, 246, 0.35);
      padding: 6px 12px; border-radius: 999px; font-weight: 600; font-size: 0.85rem;
    }}
    .kpis {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 12px; margin-bottom: 18px;
    }}
    .kpi {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px;
    }}
    .kpi .label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .value {{ font-size: 1.25rem; font-weight: 700; margin-top: 4px; }}
    .banner {{
      background: rgba(59, 130, 246, 0.08); border: 1px solid rgba(59, 130, 246, 0.28);
      border-radius: 10px; padding: 12px 14px; margin-bottom: 18px; font-size: 0.92rem;
    }}
    .coach {{
      background: rgba(16, 185, 129, 0.07); border-left: 3px solid var(--green);
      border-radius: 8px; padding: 12px 14px; margin-bottom: 18px; font-size: 0.9rem;
    }}
    section {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 16px; margin-bottom: 18px; overflow-x: auto;
    }}
    h2 {{ margin: 0 0 12px; font-size: 1.05rem; }}
    .chart-img {{
      width: 100%; height: auto; border-radius: 8px; background: #fff; display: block;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
    tr:last-child td {{ border-bottom: none; }}
    .empty {{ text-align: center; color: var(--muted); padding: 18px; }}
    .pos {{ color: var(--green); }}
    .neg {{ color: var(--red); }}
    .neu {{ color: var(--text); }}
    .badge {{
      display: inline-block; padding: 2px 8px; border-radius: 6px;
      background: #1f2937; color: #d1d5db; font-size: 0.76rem;
    }}
    .btn {{
      display: inline-block; padding: 5px 11px; border-radius: 7px;
      text-decoration: none; font-size: 0.8rem; font-weight: 600;
    }}
    .btn-primary {{ background: var(--accent); color: #fff; }}
    .btn-ghost {{ border: 1px solid var(--border); color: var(--text); }}
    .btn:hover {{ opacity: 0.9; }}
    .actions {{ display: flex; gap: 6px; }}
    .schedule {{ color: var(--muted); font-size: 0.82rem; margin-top: 8px; }}
    footer {{ text-align: center; color: var(--muted); font-size: 0.8rem; margin-top: 24px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Martin Luk Sanal Trade Paneli</h1>
        <div class="sub">ABD Borsası ($1.000 Paper Trading) &bull; %100 Ücretsiz 7/24 GitHub Actions &amp; Eğitici PDF Raporları</div>
      </div>
      <div class="regime-pill">Rejim: {html.escape(regime_label)}</div>
    </header>

    <div class="kpis">
      <div class="kpi"><div class="label">Özsermaye</div><div class="value">${equity:.2f}</div></div>
      <div class="kpi"><div class="label">Toplam Getiri</div><div class="value {color_cls(cum_ret)}">{cum_ret:+.2f}%</div></div>
      <div class="kpi"><div class="label">Günlük K/Z</div><div class="value {color_cls(daily_pnl)}">${daily_pnl:+.2f} ({daily_ret:+.2f}%)</div></div>
      <div class="kpi"><div class="label">Kazanma Oranı</div><div class="value">%{win_rate:.1f}</div></div>
      <div class="kpi"><div class="label">Ort. R-Katı</div><div class="value {color_cls(avg_r)}">{avg_r:+.2f}R</div></div>
      <div class="kpi"><div class="label">Margin Oranı</div><div class="value">{margin_ratio:.2f}x</div></div>
    </div>

    <div class="banner"><strong>Piyasa Durumu:</strong> {regime_summary}</div>
    <div class="coach"><strong>Son Günlük Koçluk Notu:</strong> {ai_note}</div>

    <section>
      <h2>PDF Raporları (Günlük &amp; Aylık)</h2>
      <table>
        <thead>
          <tr><th>Dosya</th><th>Tür</th><th>Güncellenme (UTC)</th><th>Boyut</th><th>İşlem</th></tr>
        </thead>
        <tbody>{reports_html}</tbody>
      </table>
      <div class="schedule">Otomatik takvim (ABD Yaz/Kış saati uyumlu, Pzt–Cum): Premarket 09:00 NY (16:00/17:00 TSİ) &bull; Gün içi her 15 dk (16:30–22:50 / 17:30–23:50 TSİ) &bull; 9 EMA çıkış 15:50 NY &bull; Günlük Türkçe PDF raporu 16:15 NY (Yaz 23:15 TSİ / Kış 00:15 TSİ, kapanıştan 15 dk sonra).</div>
    </section>

    <section>
      <h2>Sermaye Eğrisi</h2>
      <img class="chart-img" src="assets/equity_curve.png" alt="Sanal Portföy Sermaye Eğrisi" />
    </section>

    <section>
      <h2>Açık Pozisyonlar ({len(state.positions)})</h2>
      <table>
        <thead>
          <tr><th>Hisse</th><th>Yön</th><th>Kurulum</th><th>Giriş</th><th>Güncel</th><th>Stop</th><th>Açık K/Z</th></tr>
        </thead>
        <tbody>{pos_html}</tbody>
      </table>
    </section>

    <section>
      <h2>Son Kapanan İşlemler</h2>
      <table>
        <thead>
          <tr><th>Hisse</th><th>Yön</th><th>Kurulum</th><th>Giriş &rarr; Çıkış</th><th>Sonuç</th><th>Çıkış Nedeni</th></tr>
        </thead>
        <tbody>{closed_html}</tbody>
      </table>
    </section>

    <section>
      <h2>Öne Çıkan İzleme Listesi (Leading / Parabolic / Lagging)</h2>
      <table>
        <thead>
          <tr><th>Hisse</th><th>Tema</th><th>Kategori</th><th>Fiyat</th><th>ADR%</th><th>RS 60G</th><th>Hft 9 EMA</th></tr>
        </thead>
        <tbody>{wl_html}</tbody>
      </table>
    </section>

    <footer>Sanal işlem laboratuvarıdır; gerçek yatırım tavsiyesi değildir. Son derleme: {html.escape(built_at)} UTC</footer>
  </div>
</body>
</html>"""


def build_static_site(settings: Settings, docs_dir: str = "./docs") -> Dict[str, Any]:
    """Portföy durumunu ve PDF raporlarını GitHub Pages uyumlu statik siteye derler."""
    storage = LocalStorageBackend(settings.local_data_dir)
    state = storage.load_state(settings.initial_capital)

    out = Path(docs_dir)
    reports_out = out / "reports"
    assets_out = out / "assets"
    reports_out.mkdir(parents=True, exist_ok=True)
    assets_out.mkdir(parents=True, exist_ok=True)
    (out / ".nojekyll").write_text("", encoding="utf-8")

    # PDF raporlarını senkronize et (canlı modda demo_*.pdf dosyalarını atla)
    src_reports = storage.list_reports()
    live_reports = [r for r in src_reports if not str(r["filename"]).startswith("demo_")]
    selected_reports = live_reports if (state.mode == "live" and live_reports) else (
        [] if state.mode == "live" else src_reports
    )

    synced_names = {str(r["filename"]) for r in selected_reports}
    for existing in reports_out.glob("*.pdf"):
        if existing.name not in synced_names:
            existing.unlink()

    for r in selected_reports:
        fname = str(r["filename"])
        src_path = storage.reports_dir / fname
        if src_path.exists():
            shutil.copy2(src_path, reports_out / fname)

    # Sermaye eğrisi grafiğini kaydet
    eq_buf = render_equity_curve_chart(state.daily_snapshots, state.initial_capital)
    (assets_out / "equity_curve.png").write_bytes(eq_buf.getvalue())

    built_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    snap = state.daily_snapshots[-1] if state.daily_snapshots else None
    status_payload = {
        "equity": snap.equity if snap else state.cash,
        "initial_capital": state.initial_capital,
        "cumulative_return_pct": snap.cumulative_return_pct if snap else 0.0,
        "win_rate": snap.win_rate if snap else 0.0,
        "avg_r": snap.avg_r if snap else 0.0,
        "regime": state.last_regime.regime.value if state.last_regime else None,
        "open_positions": len(state.positions),
        "closed_trades": len(state.closed_trades),
        "reports": selected_reports,
        "built_at_utc": built_at,
    }
    (out / "status.json").write_text(json.dumps(status_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "index.html").write_text(_render_static_html(state, selected_reports, built_at), encoding="utf-8")

    return {
        "status": "ok",
        "docs_dir": str(out.resolve()),
        "reports_published": len(selected_reports),
    }
