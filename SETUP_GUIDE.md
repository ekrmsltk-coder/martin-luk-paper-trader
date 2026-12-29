# Martin Luk Otonom Sanal Trade Sistemi — %100 Ücretsiz 7/24 (GitHub Actions + Pages)

Bu proje, **sanal \$1.000** ile ABD Borsası'nda (Nasdaq/NYSE) Martin Luk metodolojisini **kredi kartı gerekmeden, kesin \$0 maliyetle ve bilgisayarınız tamamen kapalıyken 7/24 GitHub Actions üzerinde** çalıştırır.

Tüm günlük ve aylık grafikli Türkçe eğitici PDF raporları **GitHub Pages canlı web panelinde** otomatik yayınlanır.

---

## Otomatik Çalışma Takvimi (GitHub Actions)
* **Premarket (09:00 NY, Pzt-Cum):** QQQ/IWM rejimi ve 3 kademeli watchlist taraması (`Leading / Parabolic / Lagging`)
* **Gün İçi (09:30–15:50 NY, her 15 dk, Pzt-Cum):** Açık pozisyon stop/+3.5R yönetimi + yeni sinyal taraması
* **Gün Sonu (15:55 NY civarı, Pzt-Cum):** 9 EMA kapanış bazlı trailing stop çıkışı + short ödünç maliyeti
* **Her Gece TSİ 00:00 (21:00 UTC):** Grafikli Türkçe eğitici PDF üretimi ve canlı web panelinin güncellenmesi

---

## Opsiyonel: Ücretsiz Gemini AI Koçluk Notları (\$0)
Varsayılan olarak sistem yerleşik deterministik Türkçe koçluk şablonlarıyla eksiksiz çalışır. İsterseniz her işlem için **Google Gemini AI** tarafından özel yazılmış yorumlar almak için:
1. [aistudio.google.com/apikey](https://aistudio.google.com/apikey) adresinden ücretsiz API anahtarı alın.
2. GitHub reposunda **Settings → Secrets and variables → Actions → New repository secret** yolunu izleyin.
3. Name: `GEMINI_API_KEY`, Secret: anahtarınızı yapıştırıp kaydedin.

---

## Yerel Test ve Demo
```bash
python -m pytest -v
python -m src.cli demo
python -m src.cli build-site
```
