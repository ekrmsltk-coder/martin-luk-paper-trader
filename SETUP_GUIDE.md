# Martin Luk Otonom Sanal Trade Sistemi — %100 Ücretsiz 7/24 (GitHub Actions + Pages)

Bu proje, **sanal \$1.000** ile ABD Borsası'nda (Nasdaq/NYSE) Martin Luk metodolojisini **kredi kartı gerekmeden, kesin \$0 maliyetle ve bilgisayarınız tamamen kapalıyken 7/24 GitHub Actions üzerinde** çalıştırır.

Tüm günlük ve aylık grafikli Türkçe eğitici PDF raporları **GitHub Pages canlı web panelinde** otomatik yayınlanır.

---

## Otomatik Çalışma Takvimi (ABD Yaz/Kış Saati Uyumlu, Pzt–Cum)
| Görev | New York (ET) | Yaz Saati (EDT → TSİ) | Kış Saati (EST → TSİ) |
| :--- | :--- | :--- | :--- |
| Premarket Rejim & Watchlist | `09:00` | `16:00` | `17:00` |
| Gün İçi 15 dk Tarama & Yönetim | `09:30–15:50` | `16:30–22:50` | `17:30–23:50` |
| Gün Sonu 9 EMA Trailing Çıkış | `15:50` | `22:50` | `23:50` |
| **Günlük Eğitici PDF Raporu** | **`16:15` (Kapanış +15 dk)** | **`23:15`** | **`00:15`** |

Her PDF, ABD işlem seans tarihine göre (`martin_luk_daily_YYYY-MM-DD.pdf`) adlandırılır ve hafta sonları gereksiz rapor üretilmez.

---

## Opsiyonel: Ücretsiz Gemini AI Koçluk Notları (\$0)
Varsayılan olarak sistem yerleşik Türkçe koçluk motoruyla eksiksiz çalışır. İsterseniz her işlem için **Google Gemini AI** yorumu eklemek için:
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
