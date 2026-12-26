"""PrizePicks mode: the model's player-prop picks packaged as PrizePicks entries.

Why it fits the model: DraftKings charges -120 to -150 on the unders the model likes, so they only break even
there. PrizePicks pays the same for More and Less, so a pick that hits 59% is worth far more.
Backtest (every DraftKings line Oct 20 - Nov 17, hit chance scored out of sample): unders the model rated 57%+
hit 59.8% (n=1,504) at DraftKings' exact line. The edge depends on PrizePicks showing the same number:
half a point worse and the same picks hit 51%, one point worse 43%. Every pick therefore carries a cutoff
("Less 18.5: take it only if PrizePicks shows 18.5 or higher").

PrizePicks' standard lines sit at the fair number (where DraftKings charges -150 on an under, PrizePicks moves the
line instead), so exact DraftKings matches are rare and the whole board is priced: parse_board() reads a pasted
board, price_board() gives each line the model's hit chance at PrizePicks' own number, and
build_from_board() makes 5-pick Flex entries (10x / 2x / 0.4x, break-even about 54.2% per pick) from unders rated
55.3%+. No player is used twice, one player per team where possible, at most 2 from one game.
`python3 live.py board <file>` runs it. PrizePicks payouts vary by state and change over time; edit PAYOUTS to
match the app.
"""
from __future__ import annotations

import re
import unicodedata
import uuid
from datetime import datetime, timezone

import numpy as np

PAYOUTS = {
    "power": {2: 3.0, 3: 6.0, 4: 10.0, 5: 20.0, 6: 37.5},
    "flex": {3: {3: 3.0, 2: 1.0}, 4: {4: 6.0, 3: 1.5}, 5: {5: 10.0, 4: 2.0, 3: 0.4}, 6: {6: 25.0, 5: 2.0, 4: 0.4}},
}
# Default entry: Flex beats Power for picks in the 55-58% range, and 5-pick Flex earns nearly as much as 6-pick
# Flex (+24% vs +34% on a typical night's picks if the model is right) with a 36% chance of losing the whole entry
# instead of 51%.
ENTRY_KIND, ENTRY_SIZE = "flex", 5
STAKE = 10.0                    # old shortlist flow only
# Sizing: the Kelly-optimal nightly spend for 4 overlapping entries is ~10% of the bankroll if the model is right
# (~5% if it's a point optimistic). In month-long simulations, four entries of ~2.7% of the bankroll a night went
# broke 5% of the time and four of ~4.5% went broke 21%, for the same expected profit. Default: each entry 2.5% of
# the money in play (4 entries ~ 10% a night), capped at MAX_STAKE; set NIGHTLY_BUDGET (or pass --budget) for a
# fixed nightly amount instead.
ENTRY_FRACTION = 0.025
MAX_STAKE = 5.0
NIGHTLY_BUDGET = None
MAX_ENTRIES = 4
MAX_USES = 1                    # a player appears in at most this many of the night's entries (one shared miss
                                # can otherwise sink several entries at once)
MAX_SHARED = 2                  # two entries share at most this many picks
MIN_ENTRY_EV = 0.05             # skip entries the model rates below +5% (thin edge, and the model may be optimistic)
MIN_HIT_CHANCE = 0.57           # per pick, model's out-of-sample-calibrated hit chance
MARKETS = ["pts", "reb", "ast", "pra"]
SIDES = ["under"]               # overs rated 57%+ hit 55.9%: about break-even on a 3-pick Power, so skipped
MAX_SAME_GAME_IN_ENTRY = 2
N_ALTERNATES = 4
TYPE_NAME = {f"pp_{k}{n}": f"{n}-pick {k.title()}" for k in ("power", "flex") for n in range(2, 7)}
PP_LABEL = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "pra": "Pts+Rebs+Asts", "ra": "Rebs+Asts",
            "pr": "Pts+Rebs", "pa": "Pts+Asts", "fg3": "3-Pointers Made"}


def multiplier(kind: str, results: list[float | None]) -> float | None:
    """Payout multiple for an entry, or None while any pick is unresolved. A push or a player who doesn't play
    (result 0.5) drops out and the entry pays as the smaller entry; fewer than 2 live picks is a refund."""
    if any(r is None for r in results):
        if any(r == 0.0 for r in results) and kind == "power":
            return 0.0  # a Power Play is lost as soon as one pick misses
        return None
    live = [r for r in results if r != 0.5]
    n, k = len(live), int(sum(live))
    if n < 2:
        return 1.0
    if kind == "power" or n == 2:
        return PAYOUTS["power"][n] if k == n else 0.0
    return PAYOUTS["flex"][n].get(k, 0.0)


STAT_KEYS = {"points": "pts", "pts": "pts", "rebounds": "reb", "rebs": "reb", "reb": "reb", "assists": "ast",
             "asts": "ast", "ast": "ast", "pts+rebs+asts": "pra", "pra": "pra", "pts + rebs + asts": "pra",
             "points + rebounds + assists": "pra", "pts+reb+ast": "pra"}


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def lines_from_rows(rows: list[tuple[str, str, float]]) -> dict:
    """[("Collin Gillespie", "Pts+Rebs+Asts", 18.5), ...] as read from a PrizePicks board."""
    out = {}
    for player, stat, line in rows:
        key = STAT_KEYS.get(stat.strip().lower())
        if key:
            out[(norm_name(player), key)] = float(line)
    return out


def match_lines(legs: list[dict], pp_lines: dict) -> list[dict]:
    """Keep picks PrizePicks offers at DraftKings' number or better for our side, graded at PrizePicks' number.
    The hit chance stays the one computed at DraftKings' line (conservative when PrizePicks' line is better)."""
    out = []
    for l in legs:
        ppl = pp_lines.get((norm_name(l.get("player", "")), l.get("market")))
        if ppl is None:
            continue
        ok = ppl >= l["line"] if l["side"] == "under" else ppl <= l["line"]
        if not ok:
            continue
        word = "Under" if l["side"] == "under" else "Over"
        out.append({**l, "dk_line": l["line"], "line": ppl, "pp_checked": True,
                    "label": f'{l["player"]} {word} {ppl:g} {PP_LABEL[l["market"]]}'})
    return out


def qualifies(l: dict) -> bool:
    return (l["kind"] == "prop" and l["market"] in MARKETS and l["side"] in SIDES
            and l["p"] >= MIN_HIT_CHANCE)


def cutoff_text(l: dict) -> str:
    """The line PrizePicks must still show for the pick to be worth taking."""
    if l.get("pp_checked"):
        word = "Less" if l["side"] == "under" else "More"
        return f'{word} {l["line"]:g} {PP_LABEL[l["market"]]} (PrizePicks line checked; DraftKings {l["dk_line"]:g})'
    if l["side"] == "under":
        return f'Less {l["line"]:g} {PP_LABEL[l["market"]]}: only if PrizePicks shows {l["line"]:g} or higher'
    return f'More {l["line"]:g} {PP_LABEL[l["market"]]}: only if PrizePicks shows {l["line"]:g} or lower'


def build(legs: list[dict], slate_date: str, used_players: set[str] | None = None,
          n_entries: int = MAX_ENTRIES, pp_lines: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Greedy, best hit chance first. Returns (entries, alternates): alternates are the next-best qualifying
    picks on unused players, to swap in when PrizePicks' line is worse than the cutoff. With `pp_lines` (a
    PrizePicks board), only picks PrizePicks offers at DraftKings' number or better are used."""
    if pp_lines:
        legs = match_lines(legs, pp_lines)
    used = set(used_players or ())
    pool, seen = [], set()
    for l in sorted([l for l in legs if qualifies(l)], key=lambda l: -l["p"]):
        if l["athlete_id"] in used or l["athlete_id"] in seen:
            continue  # one pick per player (his best stat)
        seen.add(l["athlete_id"])
        pool.append(l)
    entries, current, in_entries = [], [], set()
    for l in pool:
        if len(entries) >= n_entries:
            break
        if sum(c["event_id"] == l["event_id"] for c in current) >= MAX_SAME_GAME_IN_ENTRY:
            continue
        if len(current) == ENTRY_SIZE - 1 and all(c.get("team") == l.get("team") for c in current):
            continue  # PrizePicks needs players from at least 2 teams
        current.append(l)
        if len(current) == ENTRY_SIZE:
            entries.append(_entry(current, slate_date))
            in_entries |= {c["athlete_id"] for c in current}
            current = []
    alternates = [l for l in pool if l["athlete_id"] not in in_entries][:N_ALTERNATES]
    return entries, alternates


def _entry(picks: list[dict], slate_date: str) -> dict:
    mult = PAYOUTS["power"][len(picks)] if ENTRY_KIND == "power" else PAYOUTS["flex"][len(picks)][len(picks)]
    p_all = float(np.prod([l["p"] for l in picks]))
    keys = ("event_id", "game", "kind", "side", "label", "line", "odds", "decimal", "p", "ev", "start_utc",
            "model_line", "gap_points", "athlete_id", "market", "player", "team", "z", "dk_line", "pp_checked")
    return {
        "id": uuid.uuid4().hex[:10], "strategy": "pp", "type": f"pp_{ENTRY_KIND}{len(picks)}", "slate": slate_date,
        "placed_at": datetime.now(timezone.utc).isoformat(), "stake": STAKE, "decimal": mult,
        "american": None, "p_model": round(p_all, 4), "ev": round(p_all * mult - 1, 4) if ENTRY_KIND == "power" else None,
        "status": "open", "pnl": 0.0,
        "legs": [{k: l[k] for k in keys if k in l} | {"result": None, "cutoff": cutoff_text(l)} for l in picks],
    }


def settle_entry(b: dict) -> bool:
    """Set status/pnl from leg results. Returns True once the entry is final."""
    kind = "power" if b["type"].startswith("pp_power") else "flex"
    m = multiplier(kind, [l["result"] for l in b["legs"]])
    if m is None:
        return False
    b["payout_multiple"] = m
    b["pnl"] = round(b["stake"] * (m - 1), 2)
    if b.get("free"):  # promo entry: nothing lost on a miss; assume PrizePicks keeps the $5 on a win (conservative)
        b["pnl"] = round(b["stake"] * max(m - 1, 0), 2)
    b["status"] = "won" if m > 1 else ("push" if m == 1 else "lost")
    return True


# ---------------------------------------------------------------- pricing a pasted PrizePicks board
BOARD_STATS = {"points": "pts", "rebounds": "reb", "assists": "ast", "pra": "pra", "pts+rebs+asts": "pra",
               "pts+rebs": "pr", "pts+asts": "pa", "rebs+asts": "ra", "3ptm": "fg3", "3-pt made": "fg3"}
# variance/mean of actual results around the projection, by stat (this season's DraftKings lines)
DISPERSION = {"ast": 1.25, "fg3": 1.17, "pa": 2.88, "pr": 3.02, "pra": 2.95, "pts": 3.09, "ra": 1.47, "reb": 1.35}
# Cross-fit test on every DraftKings line Oct 20 - Nov 17 (model unders rated 55.3%+, at DraftKings' line):
# assists 59.8%, R+A 60.3%, 3PTM 58.6%, rebounds 58.4%, points 56.5%, PRA 54.7%. All at or above the 54.2%
# a 5- or 6-pick Flex needs, so every stat PrizePicks posts that DraftKings also prices is allowed.
BOARD_MARKETS = ["pts", "reb", "ast", "pra", "ra", "fg3", "pr", "pa"]
MAX_LINE_EDGE = 0.5             # most line difference vs DraftKings we credit in our favor (see price_board)
TEAM_POS = re.compile(r"^[A-Z]{2,4} - [A-Z]{1,2}(?:-[A-Z]{1,2})?$")


def parse_board(text: str) -> list[dict]:
    """The PrizePicks NBA board as copy-pasted from the app or site: blocks of
    team-position / player / matchup / line / stat / sides ("LessMore" = standard line, "More" = Demon/Goblin)."""
    lines = [re.sub(r"^[*\s]+", "", l).strip() for l in text.splitlines()]
    lines = [l for l in lines if l]
    out = []
    for i, l in enumerate(lines):
        if not TEAM_POS.match(l) or i + 5 >= len(lines):
            continue
        team = l.split(" - ")[0]
        player, matchup = lines[i + 1:i + 3]
        j = i + 3  # skip a countdown line ("30m 57s") shown for games starting soon
        while j < min(i + 6, len(lines)) and not re.fullmatch(r"\d+(\.\d+)?", lines[j]):
            j += 1
        if j + 2 >= len(lines):
            continue
        val, stat, sides = lines[j:j + 3]
        try:
            line = float(val)
        except ValueError:
            continue
        mk = BOARD_STATS.get(stat.strip().lower())
        if not mk or ("vs" not in matchup and "@" not in matchup):
            continue
        both = sides.startswith("LessMore") or sides.startswith("Less")
        out.append({"player": player, "team": team, "market": mk, "pp_line": line, "standard": both,
                    "matchup": matchup})
    # the same player/stat can appear twice (pasted twice): keep one
    seen, uniq = set(), []
    for r in out:
        k = (norm_name(r["player"]), r["market"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq


def _dist(mu: float, f: float):
    from scipy.stats import nbinom, poisson
    return poisson(mu) if f <= 1.0001 else nbinom(mu / (f - 1), 1 / f)


def _p_over(mu, f, L):
    d = _dist(mu, f)
    if L % 1:
        return 1 - d.cdf(np.floor(L))
    return (1 - d.cdf(L)) / (1 - d.pmf(L))


def price_board(board: list[dict], legs: list[dict]) -> list[dict]:
    """Model hit chance for More and Less at PrizePicks' number. Starts from the model's P(over) at DraftKings'
    line for the same player/stat, then shifts it to PrizePicks' line with a count distribution whose spread
    matches how scattered results have been this season. Whole-number lines can push (the pick is dropped)."""
    from scipy.optimize import brentq
    dk = {(norm_name(l["player"]), l["market"]): l for l in legs if l["side"] == "over"}
    out = []
    for r in board:
        l = dk.get((norm_name(r["player"]), r["market"]))
        if l is None:
            continue
        f, L = DISPERSION.get(r["market"], 1.5), l["line"]
        try:
            mu = brentq(lambda m: _p_over(m, f, L) - l["p"], 0.02, 4 * L + 25)
        except ValueError:
            continue
        Lp = r["pp_line"]
        d = _dist(mu, f)
        push = float(d.pmf(Lp)) if Lp % 1 == 0 else 0.0
        # Credit at most MAX_LINE_EDGE of PrizePicks' line being better than DraftKings': a bigger gap usually means
        # DraftKings' line (via ESPN) is stale. Nov 19-20: picks a full point better went 1-5, and DraftKings moved
        # to PrizePicks' number or past it before tip in 3 of the 6; picks half a point better went 4-0 with a push.
        p_less = _p_less(d, min(Lp, L + MAX_LINE_EDGE))
        p_more = _p_more(d, max(Lp, L - MAX_LINE_EDGE))
        out.append({**{k: l[k] for k in ("event_id", "game", "start_utc", "athlete_id", "team", "player", "model_line")},
                    "dk_updated": l.get("dk_updated"),
                    "market": r["market"], "line": Lp, "dk_line": L, "standard": r["standard"],
                    "p_less": p_less, "p_more": p_more, "push": push})
    return out


def _p_less(d, Lx: float) -> float:
    """P(result < Lx), a push (result == Lx on a whole-number line) dropped."""
    push = float(d.pmf(Lx)) if Lx % 1 == 0 else 0.0
    return float(d.cdf(np.ceil(Lx) - 1)) / (1 - push)


def _p_more(d, Lx: float) -> float:
    push = float(d.pmf(Lx)) if Lx % 1 == 0 else 0.0
    return float(1 - d.cdf(np.floor(Lx) if Lx % 1 else Lx)) / (1 - push)


def entry_distribution(ps: list[float]) -> np.ndarray:
    d = np.array([1.0])
    for p in ps:
        d = np.convolve(d, [1 - p, p])
    return d


def expected_return(kind: str, ps: list[float]) -> float:
    d = entry_distribution(ps)
    n = len(ps)
    if kind == "power":
        return PAYOUTS["power"][n] * d[n] - 1
    return sum(PAYOUTS["flex"][n].get(k, 0.0) * d[k] for k in range(n + 1)) - 1


# Ranking only (hit chances and EVs stay the model's): picks on a PrizePicks whole number half a point better than
# DraftKings' half-point line (Less 4 vs DraftKings 3.5) go first. Landing on the number is a push, not a loss, and
# these went 8-1 with a push over Nov 19-21 (model said 58%) against 8-7 for same-line picks (57%).
HALF_POINT_BONUS = 0.02


def _half_point(r: dict) -> bool:
    return r["line"] % 1 == 0 and abs(r["line"] - r["dk_line"] - 0.5) < 1e-9


def _rank(r: dict) -> float:
    return r["p"] + (HALF_POINT_BONUS if _half_point(r) else 0.0)


def build_from_board(priced: list[dict], slate_date: str, n_entries: int = MAX_ENTRIES, size: int = ENTRY_SIZE,
                     kind: str = ENTRY_KIND, stake: float = 3.0, budget: float | None = None,
                     min_p: float = 0.553, max_uses: int = MAX_USES, max_shared: int = MAX_SHARED
                     ) -> tuple[list[dict], list[dict]]:
    """Unders on standard lines only (overs ran hot in testing; Demons/Goblins rarely pay), best stat per player,
    best hit chance first. Each entry prefers one player per team (PrizePicks may cut payouts on same-team picks),
    then allows two; at most 2 from one game. A player can be in up to `max_uses` entries and two entries share at
    most `max_shared` picks: spreading the same money over more, overlapping entries keeps the expected profit and
    smooths the results (different players' unders are uncorrelated, about -0.01, even on the same team; one
    player's two stats correlate +0.40, so a player never appears twice in one entry).
    Stakes: `budget` split evenly in whole dollars over the entries built if given, else `stake` per entry."""
    cand = [dict(r, side="under", p=r["p_less"]) for r in priced
            if r["standard"] and r["market"] in BOARD_MARKETS and r["p_less"] >= min_p]
    cand.sort(key=lambda r: -_rank(r))
    pool, seen = [], set()
    for r in cand:
        if r["athlete_id"] not in seen:
            seen.add(r["athlete_id"])
            pool.append(r)
    picks_list, sets, uses = [], [], {}
    for _ in range(n_entries):
        picked = None
        # one per team first; on thin slates allow 2 per team, then 3 per game (results of different players
        # in the same game are uncorrelated, so this mostly risks PrizePicks trimming the payout: check it)
        for max_team, max_game in ((1, MAX_SAME_GAME_IN_ENTRY), (2, MAX_SAME_GAME_IN_ENTRY), (2, 3)):
            cur = []
            for r in pool:
                a = r["athlete_id"]
                if uses.get(a, 0) >= max_uses:
                    continue
                if sum(c["team"] == r["team"] for c in cur) >= max_team:
                    continue
                if sum(c["event_id"] == r["event_id"] for c in cur) >= max_game:
                    continue
                ids = {c["athlete_id"] for c in cur} | {a}
                if any(len(ids & s_) > max_shared for s_ in sets):
                    continue
                cur.append(r)
                if len(cur) == size:
                    break
            if len(cur) == size and len({c["team"] for c in cur}) >= 2:
                picked = cur
                break
        if not picked or expected_return(kind, [c["p"] for c in picked]) < MIN_ENTRY_EV:
            break
        for c in picked:
            uses[c["athlete_id"]] = uses.get(c["athlete_id"], 0) + 1
        sets.append({c["athlete_id"] for c in picked})
        picks_list.append(picked)
    n = len(picks_list)
    if budget is None or not n:
        stakes = [float(stake)] * n
    else:
        base = int(budget // n)
        stakes = [float(base + (1 if i < int(budget - base * n) else 0)) for i in range(n)]
    entries = [_board_entry(pk, slate_date, kind, st) for pk, st in zip(picks_list, stakes)]
    alternates = [r for r in pool if r["athlete_id"] not in uses][:N_ALTERNATES]
    return entries, alternates


def _board_entry(picks: list[dict], slate_date: str, kind: str, stake: float) -> dict:
    n = len(picks)
    top = PAYOUTS["power"][n] if kind == "power" else PAYOUTS["flex"][n][n]
    ps = [r["p"] for r in picks]
    d = entry_distribution(ps)
    profit = d[n] if kind == "power" else sum(d[k] for k in range(n + 1) if PAYOUTS["flex"][n].get(k, 0) > 1)
    legs = [{"event_id": r["event_id"], "game": r["game"], "kind": "prop", "side": "under",
             "label": f'{r["player"]} Under {r["line"]:g} {PP_LABEL.get(r["market"], r["market"])}', "line": r["line"],
             "odds": -110, "decimal": None, "p": round(r["p"], 4), "ev": 0.0, "start_utc": r["start_utc"],
             "model_line": r["model_line"], "athlete_id": r["athlete_id"], "market": r["market"],
             "player": r["player"], "team": r["team"], "dk_line": r["dk_line"], "pp_checked": True, "result": None,
             "dk_updated": r.get("dk_updated"),
             "cutoff": f'Less {r["line"]:g} {PP_LABEL.get(r["market"], r["market"])} (PrizePicks; DraftKings {r["dk_line"]:g})'}
            for r in picks]
    return {"id": uuid.uuid4().hex[:10], "strategy": "pp", "type": f"pp_{kind}{n}", "slate": slate_date,
            "placed_at": datetime.now(timezone.utc).isoformat(), "stake": stake, "decimal": top, "american": None,
            "p_model": round(float(profit), 4), "ev": round(float(expected_return(kind, ps)), 4), "status": "open",
            "pnl": 0.0, "legs": legs}
