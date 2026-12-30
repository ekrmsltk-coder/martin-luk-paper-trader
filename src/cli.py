"""Komut satırı arayüzü: yerel test, GitHub Actions 7/24 otomasyon ve statik site derleme."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

from src.config import get_settings
from src.engine import TradingEngine
from src.site_builder import build_static_site


def _now_ny() -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        return datetime.now(timezone.utc)


def _is_in_ny_window(
    start_hm: tuple[int, int],
    end_hm: tuple[int, int],
    now_override: datetime | None = None,
) -> tuple[bool, str]:
    now = now_override if now_override is not None else _now_ny()
    if now.weekday() >= 5:
        return False, now.strftime("%Y-%m-%d %H:%M NY (Hafta sonu)")
    cur_min = now.hour * 60 + now.minute
    s_min = start_hm[0] * 60 + start_hm[1]
    e_min = end_hm[0] * 60 + end_hm[1]
    return s_min <= cur_min <= e_min, now.strftime("%Y-%m-%d %H:%M NY")


def main() -> None:
    cmd = sys.argv[1].lower() if len(sys.argv) > 1 else "demo"
    settings = get_settings()
    engine = TradingEngine(settings)

    if cmd == "demo":
        res = engine.run_demo_simulation()
    elif cmd == "premarket":
        res = engine.run_premarket_scan()
        build_static_site(settings, "./docs")
    elif cmd == "auto-premarket":
        in_win, ts = _is_in_ny_window((8, 40), (9, 40))
        if not in_win:
            res = {"status": "skipped", "reason": f"Premarket penceresi dışında ({ts})."}
        else:
            ny_date = _now_ny().strftime("%Y-%m-%d")
            state = engine.storage.load_state(settings.initial_capital)
            if state.last_regime and state.last_regime.evaluated_at.startswith(ny_date):
                res = {"status": "skipped", "reason": f"Bugünkü premarket taraması zaten yapıldı ({ny_date})."}
            else:
                res = engine.run_premarket_scan()
                build_static_site(settings, "./docs")
    elif cmd == "tick":
        res = engine.run_intraday_tick()
        build_static_site(settings, "./docs")
    elif cmd == "auto-tick":
        in_win, ts = _is_in_ny_window((9, 30), (15, 50))
        if not in_win:
            res = {"status": "skipped", "reason": f"ABD seans saatleri dışında ({ts})."}
        else:
            res = engine.run_intraday_tick()
            build_static_site(settings, "./docs")
    elif cmd == "eod":
        res = engine.run_eod_manage()
        build_static_site(settings, "./docs")
    elif cmd == "auto-eod":
        in_win, ts = _is_in_ny_window((15, 35), (16, 30))
        if not in_win:
            res = {"status": "skipped", "reason": f"EOD penceresi dışında ({ts})."}
        else:
            res = engine.run_eod_manage()
            build_static_site(settings, "./docs")
    elif cmd == "report":
        res = engine.run_midnight_report()
        build_static_site(settings, "./docs")
    elif cmd == "auto-report":
        in_win, ts = _is_in_ny_window((16, 5), (17, 55))
        if not in_win:
            res = {"status": "skipped", "reason": f"Kapanış sonrası rapor penceresi dışında ({ts})."}
        else:
            ny_date = _now_ny().strftime("%Y-%m-%d")
            state = engine.storage.load_state(settings.initial_capital)
            report_file = f"martin_luk_daily_{ny_date}.pdf"
            already_generated = (
                any(s.date_str == ny_date for s in state.daily_snapshots)
                and engine.storage.read_report_bytes(report_file) is not None
                and state.last_regime is not None
                and state.last_updated >= f"{ny_date}T20:00:00"
            )
            if already_generated:
                res = {"status": "skipped", "reason": f"{ny_date} kapanış PDF raporu zaten oluşturuldu ({report_file})."}
            else:
                res = engine.run_midnight_report(report_date=ny_date)
                build_static_site(settings, "./docs")
    elif cmd == "monthly":
        res = engine.run_monthly_report()
        build_static_site(settings, "./docs")
    elif cmd == "premarket_and_report":
        pre = engine.run_premarket_scan()
        rep = engine.run_midnight_report()
        site = build_static_site(settings, "./docs")
        res = {"status": "ok", "premarket": pre, "report": rep, "site": site}
    elif cmd == "build-site":
        res = build_static_site(settings, "./docs")
    else:
        print(
            "Kullanım: python -m src.cli "
            "[demo|premarket|auto-premarket|tick|auto-tick|eod|auto-eod|report|auto-report|monthly|premarket_and_report|build-site]"
        )
        sys.exit(1)

    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
