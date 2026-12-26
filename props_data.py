"""Player prop lines and player box scores.

Prop lines: ESPN's core odds API keeps each book's player props per game. DraftKings (provider 100) is there
from Oct 2026; ESPN BET (58) covers 2023-24 through Dec 2025. Only main over/under lines are kept
(exactly two prices on the same player/market/line); alternate ladders and milestones are dropped.

Box scores: ESPN game summaries, one row per player per game.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import data

ROOT = Path(__file__).resolve().parent
PCACHE = ROOT / "data" / "cache" / "props"
BCACHE = ROOT / "data" / "cache" / "box"
PCACHE.mkdir(parents=True, exist_ok=True)
BCACHE.mkdir(parents=True, exist_ok=True)

MARKETS = {
    "Total Points": "pts", "Total Rebounds": "reb", "Total Assists": "ast", "Total 3-Point Field Goals": "fg3",
    "Total Points, Rebounds, and Assists": "pra", "Total Points and Rebounds": "pr",
    "Total Points and Assists": "pa", "Total Assists and Rebounds": "ra",
}
PROPS_URL = ("https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{e}/competitions/{e}"
             "/odds/{p}/propBets?lang=en&region=us&limit=1000&page={page}")
SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={e}"


def _am(x):
    try:
        return float(str(x).replace("+", ""))
    except (TypeError, ValueError):
        return None


def fetch_props(event_id: str, provider: int, fresh: bool = False) -> list[dict]:
    """Main O/U lines as rows: one row per player/market with both prices (a = first listed, b = second)."""
    path = PCACHE / f"{event_id}_{provider}.json"
    if path.exists() and not fresh:
        return json.loads(path.read_text())
    items, page = [], 1
    while True:
        try:
            r = data._session.get(PROPS_URL.format(e=event_id, p=provider, page=page), timeout=30)
        except Exception:
            return []
        if r.status_code != 200:
            break
        j = r.json()
        items += j.get("items", [])
        if page >= j.get("pageCount", 1):
            break
        page += 1
    groups: dict[tuple, list] = {}
    for i in items:
        m = MARKETS.get(i.get("type", {}).get("name"))
        if not m or "athlete" not in i:
            continue
        aid = i["athlete"]["$ref"].split("athletes/")[1].split("?")[0]
        o = i.get("odds", {})
        line = _am((o.get("total") or {}).get("value"))
        groups.setdefault((aid, m, line), []).append(i)
    rows = []
    for (aid, m, line), its in groups.items():
        if len(its) != 2 or line is None:
            continue
        a, b = its
        oa, ob = a["odds"], b["odds"]
        rows.append({
            "event_id": event_id, "provider": provider, "athlete_id": aid, "market": m, "line": line,
            "odds_a": _am(oa["american"].get("value")), "odds_b": _am(ob["american"].get("value")),
            "open_line": _am((oa.get("total") or {}).get("open")),
            "open_a": _am(oa["american"].get("open")), "open_b": _am(ob["american"].get("open")),
            "updated": a.get("lastUpdated"),
        })
    path.write_text(json.dumps(rows))
    return rows


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def fetch_box(event_id: str, fresh: bool = False) -> list[dict]:
    path = BCACHE / f"{event_id}.json"
    if path.exists() and not fresh:
        return json.loads(path.read_text())
    try:
        sm = data._get(SUMMARY.format(e=event_id))
    except Exception:
        return []
    rows = []
    for team in (sm.get("boxscore") or {}).get("players", []):
        abbr = team["team"]["abbreviation"]
        for st in team.get("statistics", []):
            names = st.get("names") or st.get("keys") or []
            for a in st.get("athletes", []):
                ath = a.get("athlete", {})
                r = {"event_id": event_id, "team": abbr, "athlete_id": str(ath.get("id")),
                     "name": ath.get("displayName"), "starter": bool(a.get("starter")),
                     "dnp": bool(a.get("didNotPlay")) or not a.get("stats")}
                stats = dict(zip(names, a.get("stats") or []))
                r["min"] = _num(stats.get("MIN"))
                r["pts"], r["reb"], r["ast"] = _num(stats.get("PTS")), _num(stats.get("REB")), _num(stats.get("AST"))
                fg3 = stats.get("3PT", "")
                r["fg3"] = _num(fg3.split("-")[0]) if "-" in str(fg3) else None
                r["fg3a"] = _num(fg3.split("-")[1]) if "-" in str(fg3) else None
                rows.append(r)
    # only cache finished games
    comp = (sm.get("header", {}).get("competitions") or [{}])[0]
    if comp.get("status", {}).get("type", {}).get("completed"):
        path.write_text(json.dumps(rows))
    return rows


def all_box(games: pd.DataFrame, workers: int = 10) -> pd.DataFrame:
    done = games[games.completed]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(fetch_box, done.event_id))
    df = pd.DataFrame([r for rs in res for r in rs])
    return df.merge(done[["event_id", "date", "start_utc", "season", "home", "away"]], on="event_id")


def all_props(games: pd.DataFrame, workers: int = 10) -> pd.DataFrame:
    """ESPN BET for games through 2025-12-10, DraftKings after 2026-10-01."""
    g = games[games.completed | (games.state == "pre")].copy()
    jobs = []
    for e, d in zip(g.event_id, g.date):
        if d <= "20251210":
            jobs.append((e, 58))
        elif d >= "20261001":
            jobs.append((e, 100))
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda j: fetch_props(*j), jobs))
    df = pd.DataFrame([r for rs in res for r in rs])
    return df.merge(games[["event_id", "date", "start_utc", "season", "home", "away"]], on="event_id")


if __name__ == "__main__":
    import time
    t = time.time()
    h = data.history(refresh_current=False)
    b = all_box(h)
    b.to_csv(ROOT / "data" / "box.csv", index=False)
    print("box rows", len(b), "games", b.event_id.nunique(), f"{time.time() - t:.0f}s")
    p = all_props(h)
    p.to_csv(ROOT / "data" / "props.csv", index=False)
    print("prop rows", len(p), "games", p.event_id.nunique(), f"{time.time() - t:.0f}s")
    print(p.groupby(["season", "provider"]).size())
