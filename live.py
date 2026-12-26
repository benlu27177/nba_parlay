"""Daily runner: settles finished bets, prices the day's slate and records picks in a ledger.

    python3 live.py board <file> [--replace]   # price a pasted PrizePicks board and record the entries
    python3 live.py board-preview <file>       # the same, without recording
    python3 live.py settle                     # grade finished bets
    python3 live.py status                     # ledger summary
    python3 live.py openers [YYYYMMDD]         # spread/total bets soon after DraftKings posts opening lines
    python3 live.py run                        # settle, then place today's picks at current prices
    python3 live.py picks                      # show today's picks without placing anything

Strategies ("strategy" on each bet):
  pp    - PrizePicks Flex entries from the props model (MODE = "prizepicks", the default)
  lines - spreads and totals from the team model (the one with backtest evidence, when bet early)
  props - player props and game winners as DraftKings straight bets (paper, for comparison)

Ledger: data/ledger.json. Each bet records the DraftKings price at placement and, after the game, DraftKings'
closing line, so closing-line value (CLV) shows whether picks beat the market, not just luck.
"""
from __future__ import annotations

import json
import sys
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import data
import features
import model

ROOT = Path(__file__).resolve().parent
LEDGER = ROOT / "data" / "ledger.json"
ET = ZoneInfo("America/New_York")

# One $100 bankroll. Each day: at most 8 straight bets of $5 ($40 total), at most 2 of them
# spreads/totals, the rest props and game winners, never two bets on the same game.
START_BANKROLL = 100.0
MODE = "prizepicks"   # "prizepicks": PrizePicks Flex entries (prizepicks.py, `board`); "draftkings": straight bets
STAKES = {"single": 5.00}
MAX_BETS_PER_DAY = 8   # $40/day
MAX_LINE_BETS = 2
MAX_PER_GAME = 2   # at most 2 bets on any one game (different players)
LINE_BET_CUTOFF_HOURS = 3   # no spread/total bets on games tipping within 3 hours
STRATEGIES = {  # "strategy" on each bet is now just its category
    "lines": {"name": "Spreads & totals", "min_ev": 0.03, "max_gap_points": 6.0},
    # legs pass props_live.qualifies (unders the model mildly agrees with, game winners at 0-10% model EV)
    "props": {"name": "Props & winners", "min_ev": 0.0},
}
MIN_MINUTES_BEFORE_TIP = 10
TRAIN_SEASONS = [2024, 2025, 2026]


# ---------------------------------------------------------------- ledger
def load_ledger() -> dict:
    if LEDGER.exists():
        L = json.loads(LEDGER.read_text())
        for b in L["bets"]:
            b.setdefault("strategy", "lines")
        return L
    return {"created": datetime.now(timezone.utc).isoformat(), "bets": []}


def save_ledger(L: dict):
    L["strategies"] = STRATEGIES
    L["stakes"] = STAKES
    LEDGER.write_text(json.dumps(L, indent=1, default=float))


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def today_et() -> date:
    return now_utc().astimezone(ET).date()


# ---------------------------------------------------------------- team model state
def coefficients(f: pd.DataFrame) -> model.Coefs:
    p = model.COEF_PATH
    if p.exists():
        c = model.Coefs.load(p)
        if c.trained_on == TRAIN_SEASONS:
            return c
    c = model.fit(f, TRAIN_SEASONS)
    c.save(p)
    return c


def slate(day: date | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(today's games with current DK lines and team-model probabilities, full game history)."""
    day = day or today_et()
    hist = data.history(refresh_current=True)
    today = pd.DataFrame(data.scoreboard(day, fresh=True))
    if today.empty:
        return today, hist
    hist = hist[~hist.event_id.isin(today.event_id)]
    allg = data.clean(pd.concat([hist, today], ignore_index=True))
    f = features.build(allg, half_life=35, alpha=3)
    c = coefficients(f[f.completed])
    t = f[f.event_id.isin(today.event_id)].copy()
    t = t[t.spread_home.notna() | t.total.notna() | t.ml_home.notna()]
    return (model.predict(t, c) if not t.empty else t), allg


def _upcoming(p: pd.DataFrame) -> pd.DataFrame:
    cutoff = now_utc() + timedelta(minutes=MIN_MINUTES_BEFORE_TIP)
    return p[(p.state == "pre") & (pd.to_datetime(p.start_utc, utc=True) > cutoff)]


def injured_teams(min_avg_minutes: float = 24.0) -> dict[str, list[str]]:
    """Teams with a regular (averaging 24+ minutes over his last 5 games, played in the last 10 days) listed
    Out or Doubtful on ESPN's injury report. The team model's ratings can't see absences, so spread, total and
    game-winner bets on those games are skipped."""
    import props_data
    inj = data.injuries()
    out_ids, _ = data.availability(inj)
    inj = inj[inj.player_id.astype(str).isin(out_ids)]
    if inj.empty:
        return {}
    box = props_data.all_box(data.history(refresh_current=False))
    box = box[(~box.dnp.astype(bool)) & (box["min"].fillna(0) > 0)].sort_values("start_utc")
    recent = box.groupby("athlete_id").tail(5).groupby("athlete_id").agg(
        mins=("min", "mean"), last=("start_utc", "max"), team=("team", "last"))
    cutoff = (now_utc() - timedelta(days=10)).strftime("%Y-%m-%d")
    out: dict[str, list[str]] = {}
    for r in inj.itertuples():
        pid = str(r.player_id)
        if pid in recent.index:
            x = recent.loc[pid]
            if x.mins >= min_avg_minutes and str(x["last"])[:10] >= cutoff:
                out.setdefault(x.team, []).append(r.player)
    return out


def line_legs(p: pd.DataFrame, hurt: dict | None = None) -> list[dict]:
    """Best spread or total per game (EV >= 3%). `hurt` is accepted but no longer applied: at opening lines,
    games with a regular ruled out returned +7.3% (161 bets) vs +5.7% for the rest, so skipping them only threw
    bets away. The 3-hour cutoff stays: these bets only beat DraftKings early (closing lines: -5.6%)."""
    out = []
    late = now_utc() + timedelta(hours=LINE_BET_CUTOFF_HOURS)
    for g in _upcoming(p).itertuples():
        if pd.Timestamp(g.start_utc).to_pydatetime() < late:
            continue  # spreads/totals only beat DraftKings when bet early; near tip-off they lost ~6% in backtest
        legs = [l for l in model.legs_for_game(g, include_ml=False) if l["kind"] in ("spread", "total")]
        for l in legs:
            gap = abs(g.adj_total) if l["kind"] == "total" else abs(g.adj_margin)
            l["gap_points"] = round(float(gap), 2)
            l["model_line"] = round(float(g.pred_total if l["kind"] == "total" else g.pred_margin), 1)
            l["date"] = g.date
        legs = [l for l in legs if l["gap_points"] <= STRATEGIES["lines"]["max_gap_points"]]
        if legs:
            out.append(max(legs, key=lambda l: l["ev"]))  # one leg per game
    return sorted(out, key=lambda l: -l["ev"])


def props_winner_legs(p: pd.DataFrame, hist: pd.DataFrame) -> list[dict]:
    import props_live
    up = _upcoming(p)
    if up.empty:
        return []
    hurt = injured_teams()
    ml_up = up[~(up.home.isin(hurt) | up.away.isin(hurt))]
    legs = [l for l in props_live.prop_legs(up, hist) + props_live.ml_legs(ml_up) if props_live.qualifies(l)]
    # most likely to hit first; choose() caps bets per game and never repeats a player
    return sorted(legs, key=lambda l: -l["p"])


# ---------------------------------------------------------------- placing
LEG_KEYS = ("event_id", "game", "kind", "side", "label", "line", "odds", "decimal", "p", "ev", "start_utc",
            "model_line", "gap_points", "athlete_id", "market", "player", "z")


def _bet(strategy: str, kind: str, legs: list[dict], stake: float, slate_date: str) -> dict:
    dec = float(np.prod([l["decimal"] for l in legs]))
    p = float(np.prod([l["p"] for l in legs]))
    return {
        "id": uuid.uuid4().hex[:10], "strategy": strategy, "type": kind, "slate": slate_date,
        "placed_at": now_utc().isoformat(), "stake": stake, "decimal": round(dec, 4),
        "american": model.decimal_to_american(dec), "p_model": round(p, 4), "ev": round(p * dec - 1, 4),
        "status": "open", "pnl": 0.0,
        "legs": [{k: l[k] for k in LEG_KEYS if k in l} | {"result": None} for l in legs],
    }


def choose(L: dict, cands: dict[str, list], sd: str) -> list[dict]:
    """Props & winners first (best hit chance first), then up to MAX_LINE_BETS spreads/totals (best EV first).
    At most MAX_PER_GAME bets on any game, never two on the same player or two game bets on one game,
    MAX_BETS_PER_DAY in all, counting anything already placed for this slate."""
    today = [b for b in L["bets"] if b["slate"] == sd and b["type"] == "single"]
    per_game: dict[str, int] = {}
    players, game_bets = set(), set()
    for b in today:
        for lg in b["legs"]:
            per_game[lg["event_id"]] = per_game.get(lg["event_id"], 0) + 1
            if lg.get("athlete_id"):
                players.add(lg["athlete_id"])
            else:
                game_bets.add(lg["event_id"])
    n_lines = sum(b["strategy"] == "lines" for b in today)
    room = MAX_BETS_PER_DAY - len(today)
    new = []
    lines = [l for l in cands.get("lines", []) if l["ev"] >= STRATEGIES["lines"]["min_ev"]]
    props = [l for l in cands.get("props", []) if l["ev"] >= STRATEGIES["props"]["min_ev"]]

    def ok(l):
        e = l["event_id"]
        if per_game.get(e, 0) >= MAX_PER_GAME:
            return False
        if l.get("athlete_id"):
            return l["athlete_id"] not in players
        return e not in game_bets  # one winner/spread/total per game

    def take(l, strategy):
        e = l["event_id"]
        per_game[e] = per_game.get(e, 0) + 1
        if l.get("athlete_id"):
            players.add(l["athlete_id"])
        else:
            game_bets.add(e)
        new.append(_bet(strategy, "single", [l], STAKES["single"], sd))

    reserve = max(min(MAX_LINE_BETS - n_lines, len(lines)), 0)  # slots held for spreads/totals
    for l in props:
        if len(new) >= room - reserve:
            break
        if ok(l):
            take(l, "props")
    for l in lines:
        if len(new) >= room or n_lines >= MAX_LINE_BETS:
            break
        if ok(l):
            take(l, "lines")
            n_lines += 1
    for l in props:  # top up with props if spreads couldn't fill their slots
        if len(new) >= room:
            break
        if ok(l):
            take(l, "props")
    return new


OPENER_MAX_BETS = 4   # per day, $5 each


def place_openers(day: date | None = None, dry: bool = False) -> list[dict]:
    """Spread/total bets for `day` (default: tomorrow, ET) at DraftKings' current lines. Meant to run soon after
    DraftKings posts them (the night before): the backtest's only consistent edge was opening-line totals
    (+7.9%, +2.0%, +16.1% by season, closing lines moving 0.7-2.2 points toward the pick)."""
    day = day or (today_et() + timedelta(days=1))
    sd = day.strftime("%Y%m%d")
    p, _ = slate(day)
    if p.empty:
        print(f"DraftKings hasn't posted lines for {day} yet.")
        return []
    L = load_ledger()
    taken = {lg["event_id"] for b in L["bets"] if b["slate"] == sd and not b.get("paper") for lg in b["legs"]
             if not lg.get("athlete_id")}
    n_today = sum(1 for b in L["bets"] if b["slate"] == sd and b.get("strategy") == "lines" and not b.get("paper"))
    picks = [l for l in line_legs(p) if l["ev"] >= STRATEGIES["lines"]["min_ev"] and l["event_id"] not in taken]
    new = [_bet("lines", "single", [l], STAKES["single"], sd) for l in picks[:max(OPENER_MAX_BETS - n_today, 0)]]
    if not dry:
        L["bets"].extend(new)
        save_ledger(L)
    return new


def place_prizepicks(day: date | None = None, dry: bool = False,
                     pp_lines: dict | None = None) -> tuple[list[dict], list[dict]]:
    """PrizePicks entries from the model's props, plus backup picks. Lines and prices come from DraftKings.
    With `pp_lines` (a PrizePicks board, see prizepicks.lines_from_rows) only picks PrizePicks offers at
    DraftKings' number or better are used and they're graded at PrizePicks' number; without it each pick carries
    the cutoff the PrizePicks line must meet. Also records the DraftKings straight bets the model would have made,
    as paper bets outside the bankroll, for comparison."""
    import prizepicks
    import props_live
    day = day or today_et()
    sd = day.strftime("%Y%m%d")
    p, hist = slate(day)
    up = _upcoming(p) if not p.empty else p
    if up.empty:
        print(f"No upcoming games with DraftKings lines on {day}.")
        return [], []
    L = load_ledger()
    today = [b for b in L["bets"] if b["slate"] == sd and b.get("strategy") == "pp"]
    used = {lg["athlete_id"] for b in today for lg in b["legs"] if lg.get("athlete_id")}
    legs = props_live.prop_legs(up, hist)
    entries, alts = prizepicks.build(legs, sd, used, n_entries=max(prizepicks.MAX_ENTRIES - len(today), 0),
                                     pp_lines=pp_lines)
    # DraftKings comparison (paper): what the straight-bet rules would have bet today
    hurt = injured_teams()
    ml_up = up[~(up.home.isin(hurt) | up.away.isin(hurt))]
    dk_props = sorted([l for l in legs + props_live.ml_legs(ml_up) if props_live.qualifies(l)], key=lambda l: -l["p"])
    paper_view = {"bets": [b for b in L["bets"] if b.get("paper")]}
    paper = choose(paper_view, {"lines": line_legs(up, hurt), "props": dk_props}, sd)
    for b in paper:
        b["paper"] = True
    if not dry:
        L["bets"].extend(entries + paper)
        L.setdefault("alternates", {})[sd] = [{k: a.get(k) for k in ("label", "line", "side", "market", "player",
                                                                    "game", "p", "start_utc")}
                                              | {"cutoff": prizepicks.cutoff_text(a)} for a in alts]
        save_ledger(L)
    return entries, alts


def questionable_regulars(day: date, min_avg_minutes: float = 20.0) -> dict[str, list[str]]:
    """Team -> regulars (20+ minutes a game lately) listed questionable for `day`. Their status moves the
    minutes, and so the hit chance, of every teammate's under, so picks next to them are flagged."""
    import props_data
    inj = data.injuries()
    if inj.empty:
        return {}
    _, unsure = data.availability(inj, game_day=day)
    inj = inj[inj.player_id.astype(str).isin(unsure)]
    box = props_data.all_box(data.history(refresh_current=False))
    box = box[(~box.dnp.astype(bool)) & (box["min"].fillna(0) > 0)].sort_values("start_utc")
    recent = box.groupby("athlete_id").tail(5).groupby("athlete_id").agg(
        mins=("min", "mean"), last=("start_utc", "max"), team=("team", "last"))
    cutoff = (now_utc() - timedelta(days=10)).strftime("%Y-%m-%d")
    out: dict[str, list[str]] = {}
    for r in inj.itertuples():
        pid = str(r.player_id)
        if pid in recent.index:
            x = recent.loc[pid]
            if x.mins >= min_avg_minutes and str(x["last"])[:10] >= cutoff:
                out.setdefault(x.team, []).append(r.player)
    return out


def promo_plan(L: dict, day: date) -> list[tuple[str, float, bool]]:
    """Free PrizePicks lineups to try tonight, on top of the paid entries: (key, amount, must). A lineup is only used
    if tonight's 6-pick rates FREE_MIN_EV or better, unless `must` (behind schedule: as many nights left as lineups),
    so free money goes on strong nights. At most 2 of each kind a night; bigger amounts first (best picks).
    L["promos"] = {key: {count, amount, expires (first day it can't be used)}}."""
    out = []
    for k, v in (L.get("promos") or {}).items():
        if v.get("count", 0) <= 0:
            continue
        nights = max((date.fromisoformat(v["expires"]) - day).days, 1)
        n = min(v["count"], 2, max(1, -(-v["count"] // nights)))
        out += [(k, float(v["amount"]), v["count"] >= nights)] * n
    return sorted(out, key=lambda t: -t[1])


FREE_MIN_EV = 0.20   # a free 6-pick Power at +20% means picks averaging about 56.5%


def stake_base(L: dict) -> float:
    """Money in play for sizing entries. The ledger's bankroll counts results only (withdrawals aren't
    recorded); `stake_base` in the ledger, when set, is the amount kept in play on a date, moved
    by every settled real or free entry since (DraftKings paper bets excluded)."""
    sb = L.get("stake_base")
    if not sb:
        return summary(L)["bankroll"]
    return sb["amount"] + sum(b["pnl"] for b in L["bets"] if b["slate"] >= sb["since"] and b["status"] != "open"
                              and not b.get("paper"))


def place_board(board_text: str, day: date | None = None, dry: bool = False, replace: bool = False,
                n_entries: int | None = None, stake: float | None = None, size: int | None = None,
                kind: str | None = None, budget: float | None = None, uses: int | None = None,
                skip_questionable: bool = True, free: list[float] | None = None
                ) -> tuple[list[dict], list[dict], dict]:
    """PrizePicks entries priced at the numbers on a pasted board (prizepicks.parse_board), using the
    model's hit chance at DraftKings' current line shifted to PrizePicks' line. `replace` drops today's open
    PrizePicks entries that haven't started (an earlier run that wasn't entered) before building new ones.
    Also records the DraftKings straight bets the model would have made, as paper bets, if not done yet today."""
    import prizepicks
    import props_live
    day = day or today_et()
    sd = day.strftime("%Y%m%d")
    board = prizepicks.parse_board(board_text)
    if not board:
        raise SystemExit("Couldn't read any PrizePicks lines from that text.")
    p, hist = slate(day)
    up = _upcoming(p) if not p.empty else p
    if up.empty:
        print(f"No upcoming games with DraftKings lines on {day}.")
        return [], [], {}
    L = load_ledger()
    if replace:
        drop = [b for b in L["bets"] if b["slate"] == sd and b.get("strategy") == "pp" and b["status"] == "open"
                and all(lg["result"] is None for lg in b["legs"])
                and min(lg["start_utc"] for lg in b["legs"]) > now_utc().strftime("%Y-%m-%dT%H:%MZ")]
        L["bets"] = [b for b in L["bets"] if b not in drop]
        for b in drop:
            if b.get("free") and b.get("promo") in (L.get("promos") or {}):
                L["promos"][b["promo"]]["count"] += 1
        if drop:
            print(f"Replacing {len(drop)} earlier PrizePicks entries for {sd} (${sum(b['stake'] for b in drop):.0f})")
    today = [b for b in L["bets"] if b["slate"] == sd and b.get("strategy") == "pp"]
    used = {lg["athlete_id"] for b in today for lg in b["legs"] if lg.get("athlete_id")}
    legs = props_live.prop_legs(up, hist)
    priced = [r for r in prizepicks.price_board(board, legs) if r["athlete_id"] not in used]
    flags = questionable_regulars(day)
    if skip_questionable:  # no picks on teams with a regular still questionable
        priced = [r for r in priced if r["team"] not in flags]
    n = prizepicks.MAX_ENTRIES - len(today) if n_entries is None else n_entries
    if stake is None and budget is None:
        if prizepicks.NIGHTLY_BUDGET:
            budget = prizepicks.NIGHTLY_BUDGET - sum(b["stake"] for b in today)
        else:
            # nearest 50 cents, halves rounded up ($100 bankroll -> $2.50 entries)
            stake = max(1.0, min(prizepicks.MAX_STAKE,
                                 float(np.floor(prizepicks.ENTRY_FRACTION * stake_base(L) * 2 + 0.5) / 2)))
    if stake is None and budget < 1:
        n = 0
    entries, alts = prizepicks.build_from_board(priced, sd, n_entries=max(n, 0), size=size or prizepicks.ENTRY_SIZE,
                                                kind=kind or prizepicks.ENTRY_KIND, stake=stake or 3.0,
                                                budget=None if stake else budget,
                                                max_uses=prizepicks.MAX_USES if uses is None else uses)
    # PrizePicks promo entries (free $5, $10, ...): 6-pick Power Plays, where a free stake is worth the most (5-pick
    # if a thin slate can't fill six). They may reuse players from the paid entries (a miss costs nothing extra);
    # among themselves each player is in at most 2 and two entries share at most 2 picks, so one bad game can't sink
    # them all.
    plan = promo_plan(L, day) if free is None else [("manual", float(x), True) for x in free]
    free = [t[1] for t in plan]
    if free:
        fe = prizepicks.build_from_board(priced, sd, n_entries=len(free), size=6, kind="power", stake=1.0,
                                         max_uses=2)[0]
        if len(fe) < len(free):
            fe += prizepicks.build_from_board(priced, sd, n_entries=len(free) - len(fe), size=5, kind="power",
                                              stake=1.0, max_uses=2)[0]
        for (key, amt, must), e in zip(plan, fe):
            if not must and e["ev"] < FREE_MIN_EV:
                print(f"Saving the free ${amt:g} lineup for a stronger night (tonight's 6-pick rates {e['ev']:+.0%}).")
                continue
            e.update(stake=float(amt), free=True, promo=key, note="PrizePicks promo entry")
            entries.append(e)
            if not dry and key in (L.get("promos") or {}):
                L["promos"][key]["count"] -= 1
    print(f"Read {len(board)} PrizePicks lines ({sum(r['standard'] for r in board)} standard), "
          f"matched {len(priced)} to DraftKings lines.")
    if not dry:
        L["bets"].extend(entries)
        if not any(b.get("paper") and b["slate"] == sd for b in L["bets"]):
            hurt = injured_teams()
            ml_up = up[~(up.home.isin(hurt) | up.away.isin(hurt))]
            dk = sorted([l for l in legs + props_live.ml_legs(ml_up) if props_live.qualifies(l)], key=lambda l: -l["p"])
            paper = choose({"bets": [b for b in L["bets"] if b.get("paper")]},
                           {"lines": line_legs(up, hurt), "props": dk}, sd)
            for b in paper:
                b["paper"] = True
            L["bets"].extend(paper)
        L.setdefault("alternates", {})[sd] = [{k: a.get(k) for k in ("line", "side", "market", "player", "team",
                                                                    "game", "p", "start_utc", "dk_line")}
                                              for a in alts]
        save_ledger(L)
    return entries, alts, flags


def _print_board_entries(entries, alts, flags):
    import prizepicks
    lab = prizepicks.PP_LABEL
    for i, e in enumerate(entries, 1):
        n = len(e["legs"])
        k = "power" if e["type"].startswith("pp_power") else "flex"
        pays = ({n: prizepicks.PAYOUTS["power"][n]} if k == "power" else prizepicks.PAYOUTS["flex"][n])
        pay = ", ".join(f"{h}/{n} pays ${e['stake'] * m:.0f}" for h, m in sorted(pays.items(), reverse=True))
        tag = " FREE promo entry," if e.get("free") else ""
        print(f"\n Entry {i}:{tag} {n}-pick {k.title()}, ${e['stake']:g} ({pay})")
        print(f"   model: {e['p_model']:.0%} chance to profit, average return {e['ev']:+.0%}")
        for l in e["legs"]:
            t = datetime.fromisoformat(l["start_utc"].replace("Z", "+00:00")).astimezone(ET).strftime("%-I:%M")
            q = f"  (teammate questionable: {', '.join(flags[l['team']])})" if flags.get(l["team"]) else ""
            age = ""
            if l.get("dk_updated"):  # how old ESPN's copy of the DraftKings line is
                hrs = (now_utc() - datetime.fromisoformat(l["dk_updated"].replace("Z", "+00:00"))).total_seconds() / 3600
                age = f" (updated {hrs:.0f}h ago)" if hrs >= 1 else " (updated <1h ago)"
            print(f"   {l['player']:<22} Less {l['line']:<5g} {lab.get(l['market'], l['market']):<16} "
                  f"hit {l['p']:.0%}  DraftKings {l['dk_line']:g}{age}  {l['game']} {t}{q}")
    if alts:
        print("\n Backups (swap in for a pick that's gone or moved down by the time you enter):")
        for a in alts:
            q = f"  (teammate questionable: {', '.join(flags[a['team']])})" if flags.get(a["team"]) else ""
            print(f"   {a['player']:<22} Less {a['line']:<5g} {lab.get(a['market'], a['market']):<16} "
                  f"hit {a['p']:.0%}  DraftKings {a['dk_line']:g}  {a['game']}{q}")


def place(day: date | None = None, dry: bool = False) -> list[dict]:
    if MODE == "prizepicks":
        return place_prizepicks(day, dry)[0]
    day = day or today_et()
    sd = day.strftime("%Y%m%d")
    p, hist = slate(day)
    if p.empty:
        print(f"No games with DraftKings lines on {day}.")
        return []
    hurt = injured_teams()
    if hurt:
        print("Skipping spread/total/winner bets for injuries:", {t: ", ".join(v) for t, v in hurt.items()})
    cands = {"lines": line_legs(p, hurt), "props": props_winner_legs(p, hist)}
    L = load_ledger()
    new = choose(L, cands, sd)
    if not dry:
        L["bets"].extend(new)
        save_ledger(L)
    return new


# ---------------------------------------------------------------- settling
def _leg_result(leg: dict, g: dict) -> float:
    m, pts = g["home_score"] - g["away_score"], g["home_score"] + g["away_score"]
    if leg["kind"] == "spread":
        v = (m if leg["side"] == "home" else -m) + leg["line"]
    elif leg["kind"] == "total":
        v = (pts - leg["line"]) * (1 if leg["side"] == "over" else -1)
    else:
        v = m if leg["side"] == "home" else -m
    return 1.0 if v > 0 else (0.5 if v == 0 else 0.0)


def _closing_line(leg: dict) -> float | None:
    if leg["kind"] == "prop":
        import props_live
        return props_live.prop_close(leg)
    o = data.closing_odds(leg["event_id"], fresh=True)
    if not o:
        return None
    if leg["kind"] == "spread":
        sh = o.get("spread_home")
        return None if sh is None else (sh if leg["side"] == "home" else -sh)
    if leg["kind"] == "ml":
        return o.get("ml_home") if leg["side"] == "home" else o.get("ml_away")
    return o.get("total")


def _clv(leg: dict, cl: float) -> float:
    if leg["kind"] == "spread":
        return round(leg["line"] - cl, 2)
    if leg["kind"] == "ml":  # implied-probability points gained: positive if the price shortened after we bet
        imp = lambda a: 100 / (a + 100) if a > 0 else -a / (-a + 100)
        return round((imp(cl) - imp(leg["odds"])) * 100, 2)
    return round((cl - leg["line"]) if leg["side"] == "over" else (leg["line"] - cl), 2)


def settle() -> list[dict]:
    L = load_ledger()
    open_bets = [b for b in L["bets"] if b["status"] == "open"]
    if not open_bets:
        return []
    days = {datetime.strptime(b["slate"], "%Y%m%d").date() for b in open_bets}
    games = {}
    for d in days | {d + timedelta(days=1) for d in days}:
        for g in data.scoreboard(d, fresh=True):
            games[g["event_id"]] = g
    settled, clv_cache = [], {}
    for b in open_bets:
        for leg in b["legs"]:
            if leg["result"] is not None:
                continue
            g = games.get(leg["event_id"])
            if not g:
                continue
            detail = (g.get("status_detail") or "").lower()
            if g["completed"]:
                if leg["kind"] == "prop":
                    import props_live
                    res, final = props_live.prop_result(leg)
                    if res is None:
                        continue
                    leg["result"], leg["final"] = res, final
                else:
                    leg["result"] = _leg_result(leg, g)
                    leg["final"] = f'{g["away"]} {g["away_score"]} - {g["home"]} {g["home_score"]}'
                key = (leg["event_id"], leg["kind"], leg["side"], leg.get("athlete_id"), leg.get("market"))
                if key not in clv_cache:
                    try:
                        clv_cache[key] = _closing_line(leg)
                    except Exception:
                        clv_cache[key] = None
                cl = clv_cache[key]
                if cl is not None:
                    leg["close_line"] = cl
                    leg["clv"] = _clv(leg, cl)
            elif "postponed" in detail or "canceled" in detail:
                leg["result"] = 0.5
        if b["type"].startswith("pp_"):
            import prizepicks
            if prizepicks.settle_entry(b):
                b["settled_at"] = now_utc().isoformat()
                settled.append(b)
            continue
        res = [l["result"] for l in b["legs"]]
        if any(r == 0.0 for r in res):
            b["status"], b["pnl"] = "lost", -b["stake"]
        elif all(r is not None for r in res):
            wins = [l["decimal"] for l in b["legs"] if l["result"] == 1.0]
            dec = float(np.prod(wins)) if wins else 1.0
            b["status"] = "won" if dec > 1 else "push"
            b["pnl"] = round(b["stake"] * (dec - 1), 2)
        else:
            continue
        b["settled_at"] = now_utc().isoformat()
        settled.append(b)
    save_ledger(L)
    return settled


# ---------------------------------------------------------------- reporting
def summary(L: dict | None = None) -> dict:
    L = L or load_ledger()
    bets = [b for b in L["bets"] if not b.get("paper")]  # real bets only; paper comparisons stay out
    done = [b for b in bets if b["status"] != "open"]
    pnl = sum(b["pnl"] for b in done)
    out = {"bankroll": round(START_BANKROLL + pnl, 2), "start": START_BANKROLL, "open_bets": len(bets) - len(done),
           "won": sum(b["status"] == "won" for b in done), "lost": sum(b["status"] == "lost" for b in done),
           "pnl": round(pnl, 2)}
    paper_done = [b for b in L["bets"] if b.get("paper") and b["status"] != "open"]
    out["draftkings_paper"] = {"won": sum(b["status"] == "won" for b in paper_done),
                               "lost": sum(b["status"] == "lost" for b in paper_done),
                               "pnl": round(sum(b["pnl"] for b in paper_done), 2)}
    for s in list(STRATEGIES) + ["pp"]:
        d = [b for b in done if b["strategy"] == s]
        out[s] = {"won": sum(b["status"] == "won" for b in d), "lost": sum(b["status"] == "lost" for b in d),
                  "pnl": round(sum(b["pnl"] for b in d), 2)}
    return out


def _fmt_leg(l):
    r = {None: "…", 1.0: "W", 0.0: "L", 0.5: "P"}[l.get("result")]
    return f'  [{r}] {l["label"]:<40} {l["odds"]:+d}  p={l["p"]:.3f} ev={l["ev"]:+.3f}'


def _fmt_pp(b_or_leg, tip=True):
    from zoneinfo import ZoneInfo
    l = b_or_leg
    t = datetime.fromisoformat(l["start_utc"].replace("Z", "+00:00")).astimezone(ET).strftime("%-I:%M") if tip else ""
    return f'    {l["player"]:<24} {l.get("cutoff", ""):<62} hit {l["p"]:.0%}  {l["game"]} {t}'


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd in ("run", "settle"):
        s = settle()
        print(f"Settled {len(s)} bets")
        for b in s:
            print(f' {b["strategy"]:<6} {b["type"]:<8} {b["status"]:<5} {b["pnl"]:+.2f}')
    if cmd in ("openers", "openers-preview"):
        day = datetime.strptime(sys.argv[2], "%Y%m%d").date() if len(sys.argv) > 2 else None
        new = place_openers(day, dry=(cmd == "openers-preview"))
        print(f"\n{'Would place' if cmd == 'openers-preview' else 'Placed'} {len(new)} opener bets, ${sum(b['stake'] for b in new):.2f}")
        for b in new:
            print(f' ${b["stake"]:.2f}' + _fmt_leg(b["legs"][0]))
    if cmd in ("board", "board-preview"):
        # python3 live.py board <pasted board file> [--replace] [--budget X] [--entries N] [--stake X] [--size N]
        #                       [--kind flex|power] [--uses N]
        args = sys.argv[2:]
        opt = {a.lstrip("-"): args[i + 1] for i, a in enumerate(args)
               if a.startswith("--") and a not in ("--replace", "--skip-questionable", "--allow-questionable", "--free")}
        entries, alts, flags = place_board(Path(args[0]).read_text(), dry=(cmd == "board-preview"),
                                           replace="--replace" in args,
                                           n_entries=int(opt["entries"]) if "entries" in opt else None,
                                           stake=float(opt["stake"]) if "stake" in opt else None,
                                           size=int(opt["size"]) if "size" in opt else None, kind=opt.get("kind"),
                                           budget=float(opt["budget"]) if "budget" in opt else None,
                                           uses=int(opt["uses"]) if "uses" in opt else None,
                                           skip_questionable="--allow-questionable" not in args,
                                           free=[float(args[i + 1]) for i, a in enumerate(args) if a == "--free"] or None)
        print(f"\n{'Would enter' if cmd == 'board-preview' else 'Entered'} {len(entries)} PrizePicks entries, "
              f"${sum(e['stake'] for e in entries):.2f}")
        _print_board_entries(entries, alts, flags)
    if cmd in ("run", "picks") and MODE == "prizepicks":
        import prizepicks
        entries, alts = place_prizepicks(dry=(cmd == "picks"))
        print(f"\n{'Would enter' if cmd == 'picks' else 'Entered'} {len(entries)} PrizePicks entries, ${sum(e['stake'] for e in entries):.2f}")
        for i, e in enumerate(entries, 1):
            print(f" Entry {i}: {prizepicks.TYPE_NAME[e['type']]}, ${e['stake']:.0f} to win ${e['stake'] * (e['decimal'] - 1):.0f}, model {e['p_model']:.0%} to hit")
            for l in e["legs"]:
                print(_fmt_pp(l))
        if alts:
            print(" Backups (swap one in if a pick's PrizePicks line misses its cutoff):")
            for a in alts:
                print(_fmt_pp(a | {"cutoff": prizepicks.cutoff_text(a)}))
    elif cmd in ("run", "picks"):
        new = place(dry=(cmd == "picks"))
        print(f"\n{'Would place' if cmd == 'picks' else 'Placed'} {len(new)} bets, ${sum(b['stake'] for b in new):.2f}")
        for b in new:
            print(f' {STRATEGIES[b["strategy"]]["name"]:<17} ${b["stake"]:.2f}' + _fmt_leg(b["legs"][0]))
    print("\n" + json.dumps(summary(), indent=1))
