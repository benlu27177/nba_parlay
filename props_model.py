"""Player prop model.

Projection (from games before this one only):
    minutes  = exponentially weighted minutes over recent games played
    rate     = exponentially weighted stat / exponentially weighted minutes
    proj     = rate x minutes            (combos: sum of parts)
    + teammate absences: minutes normally played by teammates who sat this game, which
      pushes a player's minutes and usage up (live: from ESPN's injury report)

Probability: logistic regression per market, fit on earlier seasons:
    logit P(over) = b0 + b1 * logit(no-vig P(over) at the book) + b2 * z + b3 * z * open_flag ...
    where z = (proj - line) / sqrt(line)
It starts at the book's price and only moves as far as past seasons say the projection deserves.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
STATS = ["pts", "reb", "ast", "fg3"]
COMBOS = {"pra": ["pts", "reb", "ast"], "pr": ["pts", "reb"], "pa": ["pts", "ast"], "ra": ["reb", "ast"]}
MARKETS = STATS + list(COMBOS)
COEF_PATH = ROOT / "data" / "props_coefficients.json"


def load():
    p = pd.read_csv(ROOT / "data" / "props.csv", dtype={"event_id": str, "athlete_id": str, "date": str})
    b = pd.read_csv(ROOT / "data" / "box.csv", dtype={"event_id": str, "athlete_id": str, "date": str})
    return p, b


def player_features(box: pd.DataFrame, hl_rate: float = 12.0, hl_min: float = 6.0) -> pd.DataFrame:
    """Pre-game projections for every player-game in `box` (rows for upcoming games may have NaN stats)."""
    b = box.copy()
    b["played"] = (~b.dnp.astype(bool)) & (b["min"].fillna(0) > 0)
    b = b.sort_values(["athlete_id", "start_utc"])
    g = b.groupby("athlete_id", group_keys=False)
    pl = b.where(b.played)  # stats only from games actually played
    out = b[["event_id", "athlete_id", "team", "name", "date", "start_utc", "season", "played", "min"] + STATS].copy()
    ew = lambda s, hl: s.groupby(b.athlete_id).transform(lambda x: x.shift().ewm(halflife=hl, ignore_na=True).mean())
    out["games_before"] = g.played.transform(lambda x: x.shift().fillna(False).astype(int).cumsum())
    out["proj_min"] = ew(pl["min"], hl_min)
    m_long = ew(pl["min"], hl_rate)
    for s in STATS:
        out[f"rate_{s}"] = ew(pl[s], hl_rate) / m_long
        out[f"proj_{s}"] = out[f"rate_{s}"] * out.proj_min
    out["proj_fg3a"] = ew(pl["fg3a"], hl_rate) / m_long * out.proj_min
    for c, parts in COMBOS.items():
        out[f"proj_{c}"] = sum(out[f"proj_{p}"] for p in parts)
    # days since last game played (returning from absence -> minutes uncertain)
    last = b.start_utc.where(b.played)
    out["prev_played"] = last.groupby(b.athlete_id).transform(lambda x: x.shift().ffill())
    out["days_off"] = (pd.to_datetime(out.start_utc) - pd.to_datetime(out.prev_played)).dt.days
    return out


def absences(feat: pd.DataFrame) -> pd.DataFrame:
    """Per team-game: projected minutes of rotation players who didn't play (approximation of the injury report)."""
    f = feat.copy()
    # Every rotation player of a team should appear in its box (ESPN lists DNPs); missing minutes = proj_min of non-players
    # only players who were in the rotation recently: a long-term absence is already in teammates' recent minutes
    rot = f[(f.proj_min >= 12) & (f.games_before >= 3) & (f.days_off.fillna(99) <= 10)]
    miss = rot[~rot.played].groupby(["event_id", "team"]).proj_min.sum().rename("team_missing_min")
    return miss.reset_index()


def build_frame(props: pd.DataFrame, box: pd.DataFrame, feat: pd.DataFrame | None = None) -> pd.DataFrame:
    feat = player_features(box) if feat is None else feat
    miss = absences(feat)
    f = feat.merge(miss, on=["event_id", "team"], how="left").fillna({"team_missing_min": 0.0})
    long = f.melt(id_vars=["event_id", "athlete_id", "team", "name", "played", "min", "proj_min", "games_before",
                           "team_missing_min", "days_off"],
                  value_vars=[f"proj_{m}" for m in MARKETS], var_name="market", value_name="proj")
    long["market"] = long.market.str[5:]
    act = box.copy()
    for c, parts in COMBOS.items():
        act[c] = sum(act[p] for p in parts)
    act = act.melt(id_vars=["event_id", "athlete_id"], value_vars=MARKETS, var_name="market", value_name="actual")
    d = props.merge(long, on=["event_id", "athlete_id", "market"], how="left").merge(
        act, on=["event_id", "athlete_id", "market"], how="left")
    return d


def _implied(a):
    a = np.asarray(a, float)
    return np.where(a > 0, 100 / (a + 100), -a / (-a + 100))


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def design(d: pd.DataFrame, line_col="line", over_col="odds_a", under_col="odds_b") -> pd.DataFrame:
    io, iu = _implied(d[over_col]), _implied(d[under_col])
    x = pd.DataFrame(index=d.index)
    x["mkt"] = _logit(io / (io + iu))
    line = d[line_col].clip(lower=0.5)
    x["z"] = (d.proj - line) / np.sqrt(line)
    x["z_miss"] = x.z * (d.team_missing_min / 48.0)  # gap matters differently when teammates are out
    x["miss"] = d.team_missing_min / 48.0
    x["thin"] = (d.games_before < 10).astype(float) * x.z  # little history -> trust projection less
    return x.fillna(0.0)


FEATS = ["mkt", "z", "z_miss", "miss", "thin"]


def fit(d: pd.DataFrame, C: float = 1.0) -> dict:
    """One logistic model per market. Rows need a decided result (no push) and a projection."""
    out = {}
    for m in MARKETS:
        x = d[(d.market == m) & d.actual.notna() & d.proj.notna() & (d["min"] > 0) & (d.actual != d.line)]
        if len(x) < 300:
            continue
        X = design(x)[FEATS]
        y = (x.actual > x.line).astype(int)
        lr = LogisticRegression(C=C, max_iter=1000).fit(X, y)
        out[m] = {"intercept": float(lr.intercept_[0]), **{k: float(v) for k, v in zip(FEATS, lr.coef_[0])}, "n": int(len(x))}
    return out


def predict(d: pd.DataFrame, coefs: dict, **kw) -> np.ndarray:
    X = design(d, **kw)
    p = np.full(len(d), np.nan)
    for m, c in coefs.items():
        mask = (d.market == m).to_numpy() & d.proj.notna().to_numpy()
        z = c["intercept"] + sum(c[k] * X.loc[mask, k].to_numpy() for k in FEATS)
        p[mask] = 1 / (1 + np.exp(-z))
    return p


def american_to_decimal(a):
    a = np.asarray(a, float)
    return np.where(a > 0, 1 + a / 100, 1 + 100 / np.abs(a))
