"""Pre-game features computed strictly from games played before each game's date (no leakage).

- 538-style Elo with margin-of-victory multiplier and season-to-season reversion
- Recency-weighted ridge ratings: net margin rating, plus offense/defense points ratings for totals
- Schedule: rest days, back-to-backs, 3-in-4, travel miles since last game, altitude
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from data import ARENAS

# ---------------------------------------------------------------- Elo (FiveThirtyEight NBA spec)
ELO_K, ELO_HOME, ELO_MEAN, ELO_REVERT = 20.0, 100.0, 1505.0, 0.25


def elo_ratings(games: pd.DataFrame) -> pd.DataFrame:
    """Returns pre-game Elo for home/away for every row (completed or not)."""
    elo: dict[str, float] = {}
    season_of: dict[str, int] = {}
    pre_h, pre_a = [], []
    for g in games.itertuples():
        for t in (g.home, g.away):
            if t not in elo:
                elo[t] = ELO_MEAN
            elif season_of.get(t) != g.season:
                elo[t] = ELO_REVERT * ELO_MEAN + (1 - ELO_REVERT) * elo[t]
            season_of[t] = g.season
        rh, ra = elo[g.home], elo[g.away]
        pre_h.append(rh)
        pre_a.append(ra)
        if not g.completed:
            continue
        hadv = 0.0 if g.neutral else ELO_HOME
        diff = rh + hadv - ra
        exp_h = 1 / (1 + 10 ** (-diff / 400))
        mov = g.home_score - g.away_score
        win_h = 1.0 if mov > 0 else 0.0
        winner_diff = diff if mov > 0 else -diff
        mult = (abs(mov) + 3) ** 0.8 / (7.5 + 0.006 * winner_diff)
        delta = ELO_K * mult * (win_h - exp_h)
        elo[g.home] = rh + delta
        elo[g.away] = ra - delta
    out = games[["event_id"]].copy()
    out["elo_home"], out["elo_away"] = pre_h, pre_a
    # 538: Elo points / 28 ≈ NBA points. Home court added separately in the model.
    out["elo_spread"] = (out.elo_home - out.elo_away) / 28.0
    return out


# ---------------------------------------------------------------- ridge ratings
def _hav_miles(a: str, b: str) -> float:
    if a not in ARENAS or b not in ARENAS:
        return 0.0
    (la1, lo1, _), (la2, lo2, _) = ARENAS[a], ARENAS[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 3958.8 * 2 * math.asin(math.sqrt(h))


def ridge_ratings(games: pd.DataFrame, half_life: float = 45.0, alpha: float = 8.0,
                  window_days: int = 400) -> pd.DataFrame:
    """For each game date, fit weighted ridge on prior games:
        margin_home = hca + r_home - r_away
        points_T    = mu + home*h + off_T - def_O        (two rows per game)
    Weights decay exponentially with game age (half_life days)."""
    teams = sorted(set(games.home) | set(games.away))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    g = games.copy()
    g["day"] = pd.to_datetime(g.date, format="%Y%m%d")
    done = g[g.completed].reset_index(drop=True)
    rows = []
    for day, todays in g.groupby("day", sort=True):
        prior = done[(done.day < day) & (done.day >= day - pd.Timedelta(days=window_days))]
        if len(prior) < 150:
            for e in todays.event_id:
                rows.append({"event_id": e})
            continue
        age = (day - prior.day).dt.days.to_numpy()
        w = 0.5 ** (age / half_life)
        hi = prior.home.map(idx).to_numpy()
        ai = prior.away.map(idx).to_numpy()
        neutral = prior.neutral.to_numpy().astype(float)
        m = len(prior)
        # margin model
        X = np.zeros((m, n + 1))
        X[np.arange(m), hi] = 1
        X[np.arange(m), ai] = -1
        X[:, n] = 1 - neutral
        y = (prior.home_score - prior.away_score).to_numpy(float)
        rm = Ridge(alpha=alpha, fit_intercept=False).fit(X, y, sample_weight=w)
        r, hca = rm.coef_[:n], rm.coef_[n]
        # points model
        Xp = np.zeros((2 * m, 2 * n + 1))
        Xp[np.arange(m), hi] = 1
        Xp[np.arange(m), n + ai] = 1
        Xp[np.arange(m), 2 * n] = 1 - neutral
        Xp[m + np.arange(m), ai] = 1
        Xp[m + np.arange(m), n + hi] = 1
        yp = np.concatenate([prior.home_score.to_numpy(float), prior.away_score.to_numpy(float)])
        wp = np.concatenate([w, w])
        rp = Ridge(alpha=alpha, fit_intercept=True).fit(Xp, yp, sample_weight=wp)
        off, de, ph = rp.coef_[:n], rp.coef_[n:2 * n], rp.coef_[2 * n]
        for t in todays.itertuples():
            h, a = idx[t.home], idx[t.away]
            hadv = 0.0 if t.neutral else 1.0
            rows.append({
                "event_id": t.event_id,
                "rr_home": r[h], "rr_away": r[a], "rr_hca": hca,
                "rr_spread": r[h] - r[a] + hca * hadv,  # predicted home margin
                "rr_total": 2 * rp.intercept_ + off[h] + de[a] + off[a] + de[h] + ph * hadv,
                "rr_n": m,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- schedule
def schedule_features(games: pd.DataFrame) -> pd.DataFrame:
    g = games.copy()
    g["day"] = pd.to_datetime(g.date, format="%Y%m%d")
    long = pd.concat([
        pd.DataFrame({"event_id": g.event_id, "team": g.home, "site": g.home, "day": g.day, "side": "home"}),
        pd.DataFrame({"event_id": g.event_id, "team": g.away, "site": g.home, "day": g.day, "side": "away"}),
    ]).sort_values(["team", "day"])
    long["prev_day"] = long.groupby("team").day.shift()
    long["prev_site"] = long.groupby("team").site.shift()
    long["rest"] = (long.day - long.prev_day).dt.days.clip(upper=5).fillna(5)
    long["b2b"] = (long.rest == 1).astype(int)
    d3 = long.groupby("team").day.shift(2)
    long["three_in_four"] = ((long.day - d3).dt.days <= 3).astype(int)
    long["travel"] = [(_hav_miles(p, s) if isinstance(p, str) else 0.0) for p, s in zip(long.prev_site, long.site)]
    wide = long.pivot_table(index="event_id", columns="side",
                            values=["rest", "b2b", "three_in_four", "travel"], aggfunc="first")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    alt = g.set_index("event_id").home.map(lambda t: ARENAS.get(t, (0, 0, 0))[2])
    wide["altitude_home"] = wide.event_id.map(alt).fillna(0) / 1000.0
    return wide


def build(games: pd.DataFrame, **ridge_kw) -> pd.DataFrame:
    games = games.sort_values("start_utc").reset_index(drop=True)
    f = games.merge(elo_ratings(games), on="event_id")
    f = f.merge(ridge_ratings(games, **ridge_kw), on="event_id", how="left")
    f = f.merge(schedule_features(games), on="event_id", how="left")
    f["margin"] = f.home_score - f.away_score
    f["points"] = f.home_score + f.away_score
    f["rest_diff"] = f.rest_home.clip(upper=3) - f.rest_away.clip(upper=3)
    f["b2b_diff"] = f.b2b_home - f.b2b_away
    f["travel_diff"] = (f.travel_home - f.travel_away) / 1000.0
    # day of season (for early-season totals effect)
    f["day"] = pd.to_datetime(f.date, format="%Y%m%d")
    f["season_day"] = (f.day - f.groupby("season").day.transform("min")).dt.days
    return f
