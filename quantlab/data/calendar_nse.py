"""NSE trading calendar for the E2E Networks (E2E) market.

Verified facts [ESTABLISHED]:
  - NSE continuous trading session: 09:15–15:30 IST, Monday–Friday.
  - Pre-open session: 09:00–09:08 IST (order entry/collection; price discovery
    at 09:08; execution 09:08–09:15).
  - IST = UTC+05:30, no DST.
  - Statutory fixed-date holidays on which NSE does not open: Jan 26 (Republic
    Day), Aug 15 (Independence Day), Oct 2 (Gandhi Jayanti), Dec 25 (Christmas),
    Apr 14 (Dr. Ambedkar Jayanti), May 1 (Maharashtra Day). When these fall on
    a weekend the market is closed anyway.

Movable holidays (Holi, Good Friday, Eid, Ganesh Chaturthi, Diwali/Balipratipada,
Gurunanak Jayanti, Muhurat trading special session, ...): the official list is
published by NSE each year at https://www.nseindia.com/api/holiday-master?type=1
(bot-blocked in this sandbox — verified Access Denied on 2026-11-27).
Handling [ENGINEERING CHOICE, honest]:
  1. At fetch time QuantLab tries the NSE holiday master and caches the result
     in data_store/nse_holidays.json.
  2. If unavailable, only the fixed statutory list is applied and the cache
     records `movable_holidays_unverified: true`.
  3. The validated data layer's gap detection then flags any exchange closure
     we did not model — missing data is reported, never filled.
"""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import date, datetime, time as dtime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))

PRE_OPEN_START = dtime(9, 0)
CONTINUOUS_START = dtime(9, 15)
CONTINUOUS_END = dtime(15, 30)

FIXED_HOLIDAYS_MMDD = {(1, 26), (8, 15), (10, 2), (12, 25), (4, 14), (5, 1)}

HOLIDAY_CACHE_PATH_FROM = __name__  # keeps linters quiet; path resolved in functions


def _cache_path() -> "object":
    from .. import config
    return config.DATA_STORE / "nse_holidays.json"


def load_holiday_cache() -> dict:
    p = _cache_path()
    if p.exists():
        return json.loads(p.read_text())
    return {"movable": {}, "movable_holidays_unverified": True, "fetched_at": None}


def try_fetch_holiday_master(years: tuple[int, ...] = (2025, 2026)) -> dict:
    """Fetch NSE holiday master (Segment FO includes CM). Honest failure:
    returns the cache unchanged with unverified=True."""
    cache = load_holiday_cache()
    try:
        req = urllib.request.Request(
            "https://www.nseindia.com/api/holiday-master?type=1",
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read().decode())
        movable = {}
        for seg in ("CM", "FO", "CD"):
            for row in data.get(seg, []) or []:
                for y in years:
                    try:
                        d = datetime.strptime(f"{row['tradingDate']} {y}", "%d-%b-%Y").date()
                    except Exception:
                        continue
                    if d.year == y and str(row.get("description", "")):
                        movable[d.isoformat()] = row.get("description", "")
        if movable:
            cache = {"movable": movable, "movable_holidays_unverified": False,
                     "fetched_at": pd_utc_now()}
            _cache_path().write_text(json.dumps(cache, indent=2))
    except Exception:
        cache["movable_holidays_unverified"] = True
    return cache


def pd_utc_now() -> str:
    from datetime import datetime as _dt
    return _dt.now(timezone.utc).isoformat()


def holiday_dates(year: int) -> set[date]:
    cache = load_holiday_cache()
    out = {date(year, m, d) for (m, d) in FIXED_HOLIDAYS_MMDD}
    for iso in cache.get("movable", {}):
        d = date.fromisoformat(iso)
        if d.year == year:
            out.add(d)
    return out


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in holiday_dates(d.year)


def _as_ist(ts_utc: datetime) -> datetime:
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.replace(tzinfo=timezone.utc)
    return ts_utc.astimezone(IST)


def session_bounds_utc(d: date) -> tuple[datetime, datetime] | None:
    """Continuous session (09:15–15:30 IST) as UTC datetimes, or None."""
    if not is_trading_day(d):
        return None
    start = datetime(d.year, d.month, d.day, CONTINUOUS_START.hour,
                     CONTINUOUS_START.minute, tzinfo=IST)
    end = datetime(d.year, d.month, d.day, CONTINUOUS_END.hour,
                   CONTINUOUS_END.minute, tzinfo=IST)
    return (start.astimezone(timezone.utc), end.astimezone(timezone.utc))


def is_session_open(ts_utc: datetime) -> bool:
    """True during the continuous session (decisions allowed)."""
    b = session_bounds_utc(_as_ist(ts_utc).date())
    if b is None:
        return False
    t = _as_ist(ts_utc)
    return b[0] <= t < b[1]


def next_session_start_utc(ts_utc: datetime) -> datetime:
    """Next continuous-session start strictly after ts (same day if before open)."""
    d = _as_ist(ts_utc).date()
    t = _as_ist(ts_utc)
    for _ in range(400):                       # bounded scan over calendar
        b = session_bounds_utc(d)
        if b is not None and t < b[0]:
            return b[0]
        d += timedelta(days=1)
    raise RuntimeError("no session found within 400 days")


def count_sessions(start: date, end: date) -> int:
    n, d = 0, start
    while d <= end:
        n += int(is_trading_day(d))
        d += timedelta(days=1)
    return n


def expected_60m_bars(start: date, end: date) -> int:
    """Expected number of 60m bars between dates (6 full hours 09:15-15:15
    plus a 15m close-out bar -> Yahoo publishes ~7 bars; we count 6 full +
    1 partial conservatively). Used by the gap validator."""
    n, d, total = 0, start, 0
    while d <= end:
        if is_trading_day(d):
            total += 7
            n += 1
        d += timedelta(days=1)
    return total
