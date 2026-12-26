"""Data layer: NBA schedule/scores from ESPN, sportsbook lines (DraftKings first) from ESPN's odds feed.

DraftKings' own API refuses datacenter traffic, but ESPN republishes DraftKings' prices
(provider id 100 now, 40 in older seasons), with open and close for ML / spread / total.
"""
from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d}&limit=50"
CORE_ODDS = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{e}/competitions/{e}/odds?limit=50"
INJURIES = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"

# Provider preference: DraftKings, then ESPN BET (the book ESPN showed in 2024-25), then anyone with closing lines.
PROVIDER_PREF = ["100", "40", "58"]

_session = requests.Session()
_session.headers["User-Agent"] = "Mozilla/5.0 (nba-paper-parlay research script)"


def _get(url: str, retries: int = 4) -> dict:
    for i in range(retries):
        try:
            r = _session.get(url, timeout=30)
            if r.status_code == 404:
                return {}
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if i == retries - 1:
                raise
            time.sleep(1.5 * (i + 1))
    return {}


def _cached(path: Path, url: str, fresh: bool) -> dict:
    if path.exists() and not fresh:
        return json.loads(path.read_text())
    data = _get(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


# ---------------------------------------------------------------- arenas (for travel distance)
ARENAS = {  # ESPN abbreviation: (lat, lon, altitude_ft)
    "ATL": (33.757, -84.396, 1050), "BOS": (42.366, -71.062, 20), "BKN": (40.683, -73.976, 30),
    "CHA": (35.225, -80.839, 750), "CHI": (41.881, -87.674, 600), "CLE": (41.496, -81.688, 650),
    "DAL": (32.790, -96.810, 430), "DEN": (39.749, -105.008, 5280), "DET": (42.341, -83.055, 600),
    "GS": (37.768, -122.388, 10), "HOU": (29.751, -95.362, 50), "IND": (39.764, -86.156, 715),
    "LAC": (33.945, -118.343, 100), "LAL": (34.043, -118.267, 300), "MEM": (35.138, -90.051, 340),
    "MIA": (25.781, -80.188, 10), "MIL": (43.045, -87.917, 620), "MIN": (44.979, -93.276, 830),
    "NO": (29.949, -90.082, 10), "NY": (40.751, -73.993, 30), "OKC": (35.463, -97.515, 1200),
    "ORL": (28.539, -81.384, 100), "PHI": (39.901, -75.172, 40), "PHX": (33.446, -112.071, 1100),
    "POR": (45.532, -122.667, 50), "SAC": (38.580, -121.500, 30), "SA": (29.427, -98.437, 650),
    "TOR": (43.643, -79.379, 250), "UTAH": (40.768, -111.901, 4300), "WSH": (38.898, -77.021, 50),
}


# ---------------------------------------------------------------- scoreboard
def scoreboard(day: date, fresh: bool = False) -> list[dict]:
    """Games on a US calendar date. Past days are cached forever; today/future always refetched."""
    d = day.strftime("%Y%m%d")
    recent = day >= (datetime.now(timezone.utc).date() - timedelta(days=2))
    raw = _cached(CACHE / "scoreboard" / f"{d}.json", SCOREBOARD.format(d=d), fresh or recent)
    out = []
    for ev in raw.get("events", []):
        c = ev["competitions"][0]
        st = ev.get("season", {}).get("type")
        if st not in (2, 3):  # regular season + playoffs only (skip preseason, all-star, play-in=5)
            if st != 5:
                continue
        home = next(t for t in c["competitors"] if t["homeAway"] == "home")
        away = next(t for t in c["competitors"] if t["homeAway"] == "away")
        status = c["status"]["type"]
        g = {
            "event_id": ev["id"],
            "date": d,
            "start_utc": ev["date"],
            "season": ev.get("season", {}).get("year"),
            "season_type": st,
            "home": home["team"]["abbreviation"],
            "away": away["team"]["abbreviation"],
            "home_score": int(home.get("score") or 0),
            "away_score": int(away.get("score") or 0),
            "state": status.get("state"),  # pre / in / post
            "completed": bool(status.get("completed")),
            "neutral": bool(c.get("neutralSite")),
            "status_detail": status.get("shortDetail"),
        }
        # Live DraftKings lines on the scoreboard (present for today's games)
        for o in c.get("odds") or []:
            if str(o.get("provider", {}).get("id")) == "100":
                g.update(_parse_scoreboard_odds(o))
                break
        if g["home"] in ARENAS and g["away"] in ARENAS:  # drops All-Star / Rising Stars exhibitions
            out.append(g)
    return out


def _am(x):
    if x in (None, "", "OFF", "EVEN"):
        return 100.0 if x == "EVEN" else None
    try:
        return float(str(x).replace("+", ""))
    except ValueError:
        return None


def _line(x):
    if x in (None, ""):
        return None
    s = str(x).lstrip("ou")
    try:
        return float(s)
    except ValueError:
        return None


def _parse_scoreboard_odds(o: dict) -> dict:
    ml, ps, tot = o.get("moneyline", {}), o.get("pointSpread", {}), o.get("total", {})
    g = lambda d, side, k: (d.get(side, {}).get("close") or {}).get(k)
    return {
        "book": "DraftKings",
        "ml_home": _am(g(ml, "home", "odds")), "ml_away": _am(g(ml, "away", "odds")),
        "spread_home": _line(g(ps, "home", "line")),
        "spread_home_odds": _am(g(ps, "home", "odds")), "spread_away_odds": _am(g(ps, "away", "odds")),
        "total": _line(g(tot, "over", "line")),
        "over_odds": _am(g(tot, "over", "odds")), "under_odds": _am(g(tot, "under", "odds")),
        "open_spread_home": _line(g({"home": {"close": (ps.get("home", {}).get("open") or {})}}, "home", "line")),
        "open_total": _line((tot.get("over", {}).get("open") or {}).get("line")),
    }


# ---------------------------------------------------------------- historical closing odds
def closing_odds(event_id: str, fresh: bool = False) -> dict:
    raw = _cached(CACHE / "odds" / f"{event_id}.json", CORE_ODDS.format(e=event_id), fresh)
    items = [i for i in raw.get("items", []) if "Live" not in i.get("provider", {}).get("name", "")]
    if not items:
        return {}
    by_id = {str(i["provider"]["id"]): i for i in items}
    pick = next((by_id[p] for p in PROVIDER_PREF if p in by_id), items[0])
    h, a = pick.get("homeTeamOdds", {}), pick.get("awayTeamOdds", {})

    def close(side, key):
        v = (side.get("close") or {}).get(key) or {}
        return v.get("american") if isinstance(v, dict) else None

    spread = pick.get("spread")  # ESPN core: spread is from home perspective with sign quirks; recompute
    hs = close(h, "pointSpread")
    spread_home = _line(hs) if hs is not None else (None if spread is None else float(spread))
    out = {
        "book": pick["provider"]["name"],
        "ml_home": _am(close(h, "moneyLine")) or _am(h.get("moneyLine")),
        "ml_away": _am(close(a, "moneyLine")) or _am(a.get("moneyLine")),
        "spread_home": spread_home,
        "spread_home_odds": _am(close(h, "spread")) or _am(h.get("spreadOdds")),
        "spread_away_odds": _am(close(a, "spread")) or _am(a.get("spreadOdds")),
        "total": pick.get("overUnder"),
        "over_odds": _am(pick.get("overOdds")) or -110.0,
        "under_odds": _am(pick.get("underOdds")) or -110.0,
        "open_spread_home": _line(((h.get("open") or {}).get("pointSpread") or {}).get("american")),
    }
    pc = pick.get("close") if isinstance(pick.get("close"), dict) else {}
    po = pick.get("open") if isinstance(pick.get("open"), dict) else {}
    if (pc.get("total") or {}).get("american"):
        out["total"] = _line(pc["total"]["american"]) or out["total"]
    out["over_odds"] = _am((pc.get("over") or {}).get("american")) or out["over_odds"]
    out["under_odds"] = _am((pc.get("under") or {}).get("american")) or out["under_odds"]
    out["open_total"] = _line((po.get("total") or {}).get("american"))
    out["open_over_odds"] = _am((po.get("over") or {}).get("american"))
    out["open_under_odds"] = _am((po.get("under") or {}).get("american"))

    def opn(side, key):
        v = (side.get("open") or {}).get(key) or {}
        return _am(v.get("american")) if isinstance(v, dict) else None

    out["open_spread_home_odds"] = opn(h, "spread")
    out["open_spread_away_odds"] = opn(a, "spread")
    out["open_ml_home"] = opn(h, "moneyLine")
    out["open_ml_away"] = opn(a, "moneyLine")
    return out


# ---------------------------------------------------------------- season history
SEASON_STARTS = {2023: date(2022, 10, 18), 2024: date(2023, 10, 24), 2025: date(2024, 10, 22),
                 2026: date(2025, 10, 21), 2027: date(2026, 10, 20)}


def season_games(season: int, through: date | None = None, with_odds: bool = True, workers: int = 8) -> pd.DataFrame:
    start = SEASON_STARTS[season]
    end = min(date(start.year + 1, 6, 25), through or date.today())
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    with ThreadPoolExecutor(workers) as ex:
        games = [g for day in ex.map(scoreboard, days) for g in day]
    df = pd.DataFrame(games)
    if df.empty:
        return df
    df = df.drop_duplicates("event_id")
    if with_odds:
        done = df[df.completed]
        with ThreadPoolExecutor(workers) as ex:
            odds = list(ex.map(closing_odds, done.event_id))
        od = pd.DataFrame([{**o, "event_id": e} for e, o in zip(done.event_id, odds) if o])
        live_cols = [c for c in od.columns if c != "event_id"]
        df = df.drop(columns=[c for c in live_cols if c in df.columns])
        df = df.merge(od, on="event_id", how="left")
    return df.sort_values("start_utc").reset_index(drop=True)


def history(seasons=(2023, 2024, 2025, 2026, 2027), refresh_current: bool = True) -> pd.DataFrame:
    frames = []
    for s in seasons:
        p = ROOT / "data" / f"games_{s}.csv"
        current = s == max(SEASON_STARTS)
        if p.exists() and not (current and refresh_current):
            frames.append(pd.read_csv(p, dtype={"event_id": str, "date": str}))
            continue
        df = season_games(s)
        df.to_csv(p, index=False)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True).sort_values("start_utc").reset_index(drop=True)
    out = out[out.home.isin(ARENAS) & out.away.isin(ARENAS)].reset_index(drop=True)
    return clean(out)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Null out feed glitches: partial-game totals, alt-line juice, etc."""
    df = df.copy()
    for col in ("total", "open_total"):
        if col in df:
            df.loc[(df[col] < 180) | (df[col] > 290), col] = None
    for col in ("spread_home_odds", "spread_away_odds", "over_odds", "under_odds", "open_spread_home_odds",
                "open_spread_away_odds", "open_over_odds", "open_under_odds"):
        if col in df:
            df.loc[(df[col] < -150) | (df[col] > 130), col] = None
    return df


RULED_OUT = r"ruled out|won't play|will not play|out for|not play|sidelined|will miss|is out\b"


WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


# a weekday that dates the report rather than a game ("the coach said Sunday that ...")
_REPORT_DAY = re.compile(r"\b(?:said|says|announced|confirmed|reported|revealed|relayed|told reporters)\s+(?:on\s+)?"
                         r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b")
# a multi-game absence, which a weekday in the note doesn't limit to one game
_LONG_ABSENCE = re.compile(r"miss at least|extended period|indefinitely|(?:for|rest of|remainder of) the season|"
                           r"season-ending|\b(?:weeks?|months?)\b")


def _stale_note(note: str, game_day: date | None) -> bool:
    """A note about a specific other day ("won't play Wednesday") says nothing about tonight. A weekday that
    dates the report ("said Sunday that he'll miss at least another week") doesn't count, and neither does
    any weekday in a note about a multi-game absence."""
    if game_day is None:
        return False
    n = _REPORT_DAY.sub("", (note or "").lower())
    if _LONG_ABSENCE.search(n):
        return False
    days = [d for d in WEEKDAYS if d in n]
    return bool(days) and WEEKDAYS[game_day.weekday()] not in days


def availability(inj: pd.DataFrame | None = None, game_day: date | None = None) -> tuple[set[str], set[str]]:
    """(out, uncertain) ESPN player ids. Out: listed Out or Doubtful, or any status whose note says he's ruled
    out. Uncertain: everyone else on the report (Questionable / Day-To-Day without a ruled-out note).
    With `game_day`, a note that names a different day is ignored ("ruled out for Wednesday's game" on a
    Thursday), and an "Out" status backed only by such a note counts as uncertain rather than out."""
    inj = injuries() if inj is None else inj
    if inj.empty:
        return set(), set()
    stale = inj.detail.fillna("").map(lambda n: _stale_note(n, game_day))
    if game_day is not None:  # "out Wednesday, but will play Thursday" -> playing tonight
        today = WEEKDAYS[game_day.weekday()]
        plays = inj.detail.fillna("").str.lower().str.contains(
            rf"(?:will|should|expected to|plans to|set to|cleared to) (?:play|suit up|return)[^.]*\b{today}\b", regex=True)
        stale = stale | plays
    note_says_out = inj.detail.fillna("").str.lower().str.contains(RULED_OUT, regex=True)
    note_out = note_says_out & ~stale
    # "Out" whose only explanation is a note about another day: uncertain, not out
    inj = inj.assign(status=inj.status.where(~(stale & note_says_out & (inj.status == "Out")), "Questionable"))
    out = inj[inj.status.isin(["Out", "Doubtful"]) | note_out]
    rest = inj[~inj.index.isin(out.index)]
    return set(out.player_id.dropna().astype(str)), set(rest.player_id.dropna().astype(str))


def injuries() -> pd.DataFrame:
    """Current injury report: one row per player listed Out / Doubtful / Questionable / Day-To-Day."""
    raw = _get(INJURIES)
    rows = []
    for team in raw.get("injuries", []):
        for inj in team.get("injuries", []):
            ath = inj.get("athlete", {})
            rows.append({
                "team": (ath.get("team") or {}).get("abbreviation") or team.get("displayName"),
                "team_name": team.get("displayName"),
                "player": ath.get("displayName"),
                "player_id": (ath.get("links") or [{}])[0].get("href", "").rstrip("/").split("/")[-2] if ath.get("links") else None,
                "status": inj.get("status"),
                "detail": (inj.get("shortComment") or "")[:140],
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = time.time()
    h = history()
    print(h.groupby("season").agg(games=("event_id", "size"), done=("completed", "sum"),
                                  with_line=("spread_home", lambda s: s.notna().sum())))
    print(h.groupby(["season", "book"]).size())
    print(f"{time.time() - t:.0f}s")
