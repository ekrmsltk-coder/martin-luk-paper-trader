"""Google Gemini API destekli Türkçe işlem koçu ve eğitici analiz modülü (güvenli fallback'li)."""

from __future__ import annotations

import logging
from typing import List, Optional

from src.models import (
    ClosedTrade,
    DailySnapshot,
    PortfolioState,
    RegimeSnapshot,
    TradeSignal,
    WatchlistItem,
    WatchlistTier,
)

logger = logging.getLogger(__name__)


class GeminiAnalyst:
    """
    Google AI Studio Gemini API ile Türkçe işlem gerekçesi ve günlük eğitim notları üretir.
    API anahtarı yoksa veya hata oluşursa deterministik eğitici şablonlara düşer.
    """

    def __init__(
        self,
        api_key: str = "",
        model: str = "gemini-2.5-flash",
        use_vertex_ai: bool = False,
        gcp_project: str = "",
        gcp_location: str = "us-central1",
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.use_vertex_ai = bool(use_vertex_ai)
        self.gcp_project = (gcp_project or "").strip()
        self.gcp_location = (gcp_location or "us-central1").strip()
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        if self.api_key:
            try:
                from google import genai

                self._client = genai.Client(api_key=self.api_key)
                return self._client
            except Exception as exc:
                logger.warning("Gemini API Key Client başlatılamadı: %s", exc)
                return None
        if self.use_vertex_ai and self.gcp_project:
            try:
                from google import genai

                self._client = genai.Client(
                    vertexai=True,
                    project=self.gcp_project,
                    location=self.gcp_location,
                )
                return self._client
            except Exception as exc:
                logger.warning("Vertex AI Gemini Client başlatılamadı: %s", exc)
                return None
        return None

    def _generate(self, prompt: str) -> Optional[str]:
        client = self._get_client()
        if client is None:
            return None
        try:
            resp = client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
            text = (resp.text or "").strip()
            return text if text else None
        except Exception as exc:
            logger.warning("Gemini API çağrısı başarısız (%s), fallback kullanılıyor: %s", self.model, exc)
            return None

    def analyze_trade_entry(self, signal: TradeSignal, regime: RegimeSnapshot) -> str:
        prompt = (
            "Sen Martin Luk'un momentum/pullback ve parabolik short stratejisini öğreten bir Türkçe trading koçusun.\n"
            f"Piyasa rejimi: {regime.regime.value} ({regime.summary_tr})\n"
            f"İşlem: {signal.ticker} | Yön: {signal.side.value} | Kurulum: {signal.setup_type.value}\n"
            f"Giriş: ${signal.entry_price:.2f} | Stop: ${signal.stop_price:.2f} (%{signal.stop_pct:.2f}) | ADR: %{signal.adr_pct:.1f}\n"
            f"Tez: {signal.thesis_tr}\n"
            "2-3 kısa, net ve öğretici Türkçe cümleyle bu işleme neden girildiğini ve risk asimetrisini açıkla. "
            "Markdown başlık kullanma."
        )
        ai_text = self._generate(prompt)
        if ai_text:
            return ai_text
        return (
            f"{signal.ticker} ({signal.setup_type.value}): {signal.thesis_tr} "
            f"Dar stop (%{signal.stop_pct:.2f}) sayesinde küçük riskle yüksek R-katı potansiyeli hedefleniyor."
        )

    def analyze_closed_trade(self, trade: ClosedTrade, regime: Optional[RegimeSnapshot]) -> str:
        reg_str = regime.regime.value if regime else "BILINMIYOR"
        prompt = (
            "Sen Martin Luk trading metodolojisini öğreten bir Türkçe mentorsun. Aşağıdaki kapanan işlemi değerlendir:\n"
            f"Hisse: {trade.ticker} | Yön: {trade.side.value} | Kurulum: {trade.setup_type.value}\n"
            f"Giriş: ${trade.entry_price:.2f} -> Çıkış: ${trade.exit_price:.2f} | İlk Stop: ${trade.initial_stop:.2f}\n"
            f"K/Z: ${trade.realized_pnl:+.2f} ({trade.realized_r:+.2f}R) | Çıkış Nedeni: {trade.exit_reason}\n"
            f"Piyasa Rejimi: {reg_str}\n"
            "Kısa ve net şekilde 3 madde yaz: (1) Ne doğru yapıldı? (2) Ne geliştirilebilir? "
            "(3) Martin Luk prensibi (tek cümle). Toplam 110 kelimeyi geçme."
        )
        ai_text = self._generate(prompt)
        if ai_text:
            return ai_text

        if trade.realized_pnl > 0:
            return (
                f"• Ne doğru yapıldı? {trade.setup_type.value} kurulumunda planlı çıkış ({trade.exit_reason}) "
                f"ile {trade.realized_r:+.2f}R ({trade.realized_pnl:+.2f}$) kazanç kilitlendi.\n"
                "• Ne geliştirilebilir? Kalan çekirdek pozisyonu günlük 9 EMA kırılımına kadar taşıyarak "
                "trendi erken kesmemeye dikkat edilmeli.\n"
                "• Martin Luk prensibi: Düşük kazanma oranı (%20-25), ancak büyük R-katlı kazananlarla kârlıdır."
            )
        return (
            f"• Ne doğru yapıldı? Risk kuralına sadık kalınarak {trade.exit_reason} ile zarar "
            f"{trade.realized_r:+.2f}R ({trade.realized_pnl:+.2f}$) seviyesinde kesildi.\n"
            "• Ne geliştirilebilir? Giriş öncesi 5dk Undercut & Reclaim veya endeks teyidinin daha net olup "
            "olmadığı grafik üzerinden kontrol edilmeli.\n"
            "• Martin Luk prensibi: Küçük ve hızlı zarar kesmek, bir sonraki büyük trende sermaye bırakmanın tek yoludur."
        )

    def write_daily_coaching_summary(
        self,
        state: PortfolioState,
        snapshot: DailySnapshot,
        today_trades: List[ClosedTrade],
        watchlist: List[WatchlistItem],
    ) -> str:
        leaders = [w.ticker for w in watchlist if w.tier == WatchlistTier.LEADING][:6]
        parabolics = [w.ticker for w in watchlist if w.tier == WatchlistTier.PARABOLIC][:5]
        prompt = (
            "Sen Martin Luk stilinde işlem yapan sanal $1.000 portföyünün günlük Türkçe koçusun.\n"
            f"Tarih: {snapshot.date_str} | Özsermaye: ${snapshot.equity:.2f} | "
            f"Günlük: {snapshot.daily_return_pct:+.2f}% (${snapshot.daily_pnl:+.2f}) | "
            f"Toplam: {snapshot.cumulative_return_pct:+.2f}%\n"
            f"Rejim: {snapshot.regime.value} | Açık Pozisyon: {snapshot.open_count} | "
            f"Bugün Kapanan: {len(today_trades)} | Win Rate: %{snapshot.win_rate:.1f} | Ort. R: {snapshot.avg_r:+.2f}R\n"
            f"Öne çıkan liderler: {', '.join(leaders) or 'Yok'} | Parabolik adaylar: {', '.join(parabolics) or 'Yok'}\n"
            "Gece 00:00 raporu için kullanıcıya 4-5 cümlelik akıcı, öğretici ve gerçekçi bir değerlendirme yaz. "
            "Bugünün risk disiplinini, yarın izlenecek lider/parabolik adayları ve bir Martin Luk dersini vurgula."
        )
        ai_text = self._generate(prompt)
        if ai_text:
            return ai_text

        leaders_txt = ", ".join(leaders) if leaders else "belirgin lider yok"
        para_txt = ", ".join(parabolics) if parabolics else "yok"
        return (
            f"{snapshot.date_str} kapanışında sanal portföyümüz ${snapshot.equity:.2f} seviyesinde "
            f"(günlük {snapshot.daily_return_pct:+.2f}%, toplam {snapshot.cumulative_return_pct:+.2f}%). "
            f"Piyasa rejimi {snapshot.regime.value} olarak ölçüldü ve risk disiplini "
            f"kaldıraç/margin oranını {snapshot.margin_ratio:.2f}x düzeyinde tuttu. "
            f"Yarın odaklanacağımız lider hisseler: {leaders_txt}. Parabolik takip listesi: {para_txt}. "
            "Unutma: Martin Luk'un %3.600'lük başarısı her işlemi bilmekten değil, "
            "zararları -1R civarında hızla kesip +10R/+20R kazananlara alan tanımaktan gelir."
        )

    def write_monthly_coaching_summary(self, state: PortfolioState) -> str:
        full_closed = [t for t in state.closed_trades if not t.is_partial]
        eq = state.daily_snapshots[-1].equity if state.daily_snapshots else state.initial_capital
        tot_ret = ((eq / state.initial_capital) - 1.0) * 100.0 if state.initial_capital > 0 else 0.0
        prompt = (
            "Sen Martin Luk metodolojisiyle 1 aylık sanal $1.000 deneyini değerlendiren Türkçe baş tradersın.\n"
            f"Başlangıç: ${state.initial_capital:.2f} -> Bitiş: ${eq:.2f} (Toplam: {tot_ret:+.2f}%)\n"
            f"Toplam Tam Kapanan İşlem: {len(full_closed)}\n"
            "5-6 cümlelik dürüst, eğitici ve profesyonel bir aylık performans değerlendirmesi yaz."
        )
        ai_text = self._generate(prompt)
        if ai_text:
            return ai_text
        return (
            f"1 aylık sanal deneyde ${state.initial_capital:.2f} başlangıç sermayesi ${eq:.2f} seviyesine ulaştı "
            f"(toplam {tot_ret:+.2f}%, toplam {len(full_closed)} kapanan işlem). "
            "Bu rapor, düşük kazanma oranıyla bile dar stop ve asimetrik R-katı yönetiminin sermaye eğrisini nasıl "
            "şekillendirdiğini görsel olarak göstermektedir. Bir sonraki ay için en kritik odak: "
            "testerede (CHOP) risk kısmak, sadece lider ve parabolik kurulumlarda işlem açmak ve "
            "+3.5R kısmi kâr sonrası çekirdek pozisyonu 9 EMA ile taşımaktır."
        )
