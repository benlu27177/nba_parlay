"""Player projection v2: gradient-boosted model over minutes, role, game environment and opponent.

Every feature for a game uses only games before it. Inputs (per player-game):
  form      exponentially weighted per-game stats and per-minute rates (half-lives 5 and 15 games)
  minutes   weighted minutes (3 and 10 games), last game's minutes, share of recent starts, days off,
            games played this season, back-to-back
  role      for the player's team: rotation teammates out tonight, their share of team minutes and of each
            stat (usage that has to go somewhere), and the player's own share of team production
  game      DraftKings total and spread (pace and blowout risk), team implied points, home/away
  opponent  how much of each stat the opponent has allowed recently, relative to league average
Model: one HistGradientBoostingRegressor per stat with Poisson loss (counts), trained on earlier seasons.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

STATS = ["pts", "reb", "ast", "fg3"]
COMBOS = {"pra": ["pts", "reb", "ast"], "pr": ["pts", "reb"], "pa": ["pts", "ast"], "ra": ["reb", "ast"]}


def _ew(s: pd.Series, by: pd.Series, hl: float) -> pd.Series:
    """Exponentially weighted mean of earlier values within each group (current row excluded)."""
    return s.groupby(by).transform(lambda x: x.shift().ewm(halflife=hl, ignore_na=True).mean())


def build_features(box: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """box: one row per player-game (upcoming games may have NaN stats with dnp flag from injury report).
    games: schedule with closing/current DK spread_home and total."""
    b = box.copy()
    if "upcoming" not in b:
        b["upcoming"] = False
    b["upcoming"] = b.upcoming.fillna(False).astype(bool)
    b["played"] = (~b.dnp.astype(bool)) & (b["min"].fillna(0) > 0) & ~b.upcoming
    # available = played (past games) or not ruled out (tonight, from the injury report)
    b["avail"] = b.played | (b.upcoming & ~b.dnp.astype(bool))
    b = b.sort_values(["athlete_id", "start_utc"]).reset_index(drop=True)
    pl = b.where(b.played)
    a = b.athlete_id
    f = b[["event_id", "athlete_id", "team", "name", "date", "start_utc", "season", "played", "avail", "upcoming",
           "starter", "min"] + STATS].copy()

    # --- form and minutes
    for hl in (5, 15):
        for s in STATS:
            f[f"g{hl}_{s}"] = _ew(pl[s], a, hl)
        f[f"m{hl}"] = _ew(pl["min"], a, hl)
        for s in STATS:
            f[f"r{hl}_{s}"] = f[f"g{hl}_{s}"] / f[f"m{hl}"].replace(0, np.nan)
    f["m3"] = _ew(pl["min"], a, 3)
    f["last_min"] = pl["min"].groupby(a).transform(lambda x: x.shift().ffill())
    f["start_rate"] = _ew(pl["starter"].astype(float), a, 5)
    f["games_before"] = b.played.groupby(a).transform(lambda x: x.shift().fillna(False).astype(int).cumsum())
    f["season_games"] = b.groupby([a, b.season]).played.transform(lambda x: x.shift().fillna(False).astype(int).cumsum())
    last = b.start_utc.where(b.played)
    f["days_off"] = (pd.to_datetime(b.start_utc) - pd.to_datetime(last.groupby(a).transform(lambda x: x.shift().ffill()))).dt.days
    f["b2b"] = (f.days_off == 1).astype(float)
    f["fg3a_rate"] = _ew(pl["fg3a"], a, 10) / f["m15"].replace(0, np.nan)
    # projected per-game production from simple form (used for team shares and teammates out)
    f["base_min"] = f.m3 * 0.5 + f.m15 * 0.5
    for s in STATS:
        f[f"base_{s}"] = f[f"r15_{s}"] * f.base_min

    # --- role: who is out tonight on each team (rotation players, recently active)
    rot = (f.base_min >= 12) & (f.games_before >= 3) & (f.days_off.fillna(99) <= 10)
    out_mask = rot & ~f.avail
    grp = [f.event_id, f.team]
    team_tot = f[rot].groupby(["event_id", "team"])[["base_min"] + [f"base_{s}" for s in STATS]].sum()
    team_out = f[out_mask].groupby(["event_id", "team"])[["base_min"] + [f"base_{s}" for s in STATS]].sum()
    team_out = team_out.reindex(team_tot.index).fillna(0)
    share = (team_out / team_tot.replace(0, np.nan)).add_prefix("out_share_")
    share["out_min"] = team_out["base_min"]
    f = f.merge(share.reset_index(), on=["event_id", "team"], how="left")
    avail = (team_tot - team_out).add_prefix("avail_")
    f = f.merge(avail.reset_index(), on=["event_id", "team"], how="left")
    for s in STATS:  # the player's share of what the available rotation is expected to produce
        f[f"own_share_{s}"] = f[f"base_{s}"] / f[f"avail_base_{s}"].replace(0, np.nan)
    f["own_share_min"] = f.base_min / f.avail_base_min.replace(0, np.nan)

    # --- game environment from DraftKings lines
    g = games[["event_id", "home", "away", "spread_home", "total"]].copy()
    f = f.merge(g, on="event_id", how="left")
    f["home_flag"] = (f.team == f.home).astype(float)
    f["team_spread"] = np.where(f.home_flag == 1, f.spread_home, -f.spread_home)  # negative = favored
    f["abs_spread"] = f.team_spread.abs()
    f["team_implied"] = f.total / 2 - f.team_spread / 2
    f["opp"] = np.where(f.home_flag == 1, f.away, f.home)

    # --- opponent allowed: each defense's recent allowed totals vs league average, as of before this game
    tg = f[f.played].groupby(["event_id", "team"])[STATS].sum().reset_index()
    tg = tg.merge(g[["event_id", "home", "away"]], on="event_id")
    tg["def_team"] = np.where(tg.team == tg.home, tg.away, tg.home)
    tg = tg.merge(f[["event_id", "start_utc"]].drop_duplicates("event_id"), on="event_id")
    tg["ts"] = pd.to_datetime(tg.start_utc)
    tg = tg.sort_values("ts").reset_index(drop=True)
    allowed = tg[["def_team", "ts"]].copy()
    for s in STATS:  # state after each game (includes it); looked up strictly before the target game below
        team_ew = tg.groupby("def_team")[s].transform(lambda x: x.ewm(halflife=10).mean())
        league = tg[s].ewm(halflife=400).mean()
        allowed[f"allow_{s}"] = team_ew / league
    f["ts"] = pd.to_datetime(f.start_utc)
    f = f.sort_values("ts")
    f = pd.merge_asof(f, allowed.rename(columns={"def_team": "opp"}).sort_values("ts"), on="ts", by="opp",
                      allow_exact_matches=False, direction="backward")
    f = f.sort_values(["athlete_id", "ts"]).reset_index(drop=True)
    return f


def feature_cols(stat: str) -> list[str]:
    cols = [f"g5_{stat}", f"g15_{stat}", f"r5_{stat}", f"r15_{stat}", "m3", "m5", "m15", "last_min", "start_rate",
            "games_before", "season_games", "days_off", "b2b", "out_min", "out_share_base_min",
            f"out_share_base_{stat}", f"own_share_{stat}", "own_share_min", "home_flag", "team_spread",
            "abs_spread", "total", "team_implied", f"allow_{stat}"]
    if stat == "fg3":
        cols.append("fg3a_rate")
    return cols


def fit(f: pd.DataFrame, seasons: list[int], seed: int = 0) -> dict:
    models = {}
    tr = f[f.season.isin(seasons) & f.played & (f.games_before >= 3)]
    for s in STATS:
        X, y = tr[feature_cols(s)], tr[s]
        m = HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=200, l2_regularization=1.0, random_state=seed)
        models[s] = m.fit(X, y)
    return models


def predict(f: pd.DataFrame, models: dict) -> pd.DataFrame:
    out = f[["event_id", "athlete_id"]].copy()
    for s in STATS:
        out[f"v2_{s}"] = models[s].predict(f[feature_cols(s)])
    for c, parts in COMBOS.items():
        out[f"v2_{c}"] = sum(out[f"v2_{p}"] for p in parts)
    return out
