"""Turns features + a sportsbook line into leg probabilities.

The model never predicts a game from scratch. It starts at the market line and moves it part of the
way toward what the ratings and schedule say, by amounts fit on past seasons. Backtests showed that
pure-ratings predictions are worse than the line, but the *gap* between ratings and an early line
predicts both line movement and results.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent
COEF_PATH = ROOT / "data" / "coefficients.json"

SPREAD_X = ["rr_gap", "elo_gap", "b2b_diff", "travel_diff"]
TOTAL_X = ["tot_gap", "b2b_sum"]


@dataclass
class Coefs:
    spread: dict = field(default_factory=dict)
    total: dict = field(default_factory=dict)
    sigma_margin: float = 13.4
    sigma_total: float = 18.0
    shrink: dict = field(default_factory=lambda: {"spread": 0.75, "total": 0.75, "ml": 0.75})
    trained_on: list = field(default_factory=list)

    def save(self, path: Path = COEF_PATH):
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path = COEF_PATH) -> "Coefs":
        return cls(**json.loads(path.read_text()))


def add_gaps(f: pd.DataFrame, spread_line: str, total_line: str) -> pd.DataFrame:
    """Gap features relative to a given line (open for training, live line for today's picks)."""
    f = f.copy()
    mkt = -f[spread_line]
    hca_elo = np.where(f.neutral, 0.0, 3.0)
    f["mkt_margin"] = mkt
    f["rr_gap"] = f.rr_spread - mkt
    f["elo_gap"] = f.elo_spread + hca_elo - mkt
    f["tot_gap"] = f.rr_total - f[total_line]
    f["b2b_sum"] = f.b2b_home + f.b2b_away
    return f


def _ols_fit(f: pd.DataFrame, seasons: list[int]) -> Coefs:
    d = f[f.season.isin(seasons) & f.completed & f.open_spread_home.notna() & f.open_total.notna()
          & f.rr_spread.notna()]
    d = add_gaps(d, "open_spread_home", "open_total")
    # Spread: residual of result vs opening line, regressed on gaps (no intercept: don't learn a home bias)
    ys = d.margin - d.mkt_margin
    ms = sm.OLS(ys, d[SPREAD_X]).fit()
    yt = d.points - d.open_total
    mt = sm.OLS(yt, d[TOTAL_X]).fit()
    return Coefs(spread=ms.params.to_dict(), total=mt.params.to_dict(),
                 sigma_margin=float(ms.resid.std()), sigma_total=float(mt.resid.std()),
                 trained_on=list(map(int, seasons)))


def _loglik(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit(f: pd.DataFrame, seasons: list[int], grid=np.arange(0.0, 1.55, 0.05)) -> Coefs:
    """OLS coefficients on all `seasons`, then a per-bet-type shrink chosen by leave-one-season-out
    log-likelihood at opening prices (so it reflects out-of-sample, not in-sample, confidence)."""
    c = _ols_fit(f, seasons)
    if len(seasons) < 2:
        return c  # keep default shrink
    pieces = {"spread": [], "total": [], "ml": []}
    for hold in seasons:
        ci = _ols_fit(f, [s for s in seasons if s != hold])
        d = f[(f.season == hold) & f.completed & f.open_spread_home.notna() & f.open_total.notna()
              & f.rr_spread.notna() & f.open_ml_home.notna()]
        for k in grid:
            ci.shrink = {"spread": k, "total": k, "ml": k}
            p = predict(d.assign(spread_home=d.open_spread_home, total=d.open_total, ml_home=d.open_ml_home,
                                 ml_away=d.open_ml_away), ci)
            m = d.margin + d.open_spread_home
            t = d.points - d.open_total
            ys, yt, ym = (m > 0).astype(float), (t > 0).astype(float), (d.margin > 0).astype(float)
            pieces["spread"].append((k, _loglik(p.p_home_cover[m != 0], ys[m != 0])))
            pieces["total"].append((k, _loglik(p.p_over[t != 0], yt[t != 0])))
            pieces["ml"].append((k, _loglik(p.p_home_win, ym)))
    for kind, vals in pieces.items():
        tot = pd.DataFrame(vals, columns=["k", "ll"]).groupby("k").ll.sum()
        c.shrink[kind] = float(round(tot.idxmax(), 2))
    return c


def _phi(x):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2)))


def _phi_inv(p):
    from scipy.stats import norm
    return norm.ppf(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6))


def predict(f: pd.DataFrame, c: Coefs, spread_line: str = "spread_home", total_line: str = "total",
            shrink: float = 1.0) -> pd.DataFrame:
    """Adds pred_margin / pred_total and probabilities for each bet type at the given lines.

    `shrink` < 1 scales edges down further (e.g. when betting close to tip-off)."""
    f = add_gaps(f, spread_line, total_line)
    adj_m = sum(c.spread[k] * f[k].fillna(0) for k in SPREAD_X) * shrink
    adj_t = sum(c.total[k] * f[k].fillna(0) for k in TOTAL_X) * shrink
    f["adj_margin"], f["adj_total"] = adj_m, adj_t
    f["pred_margin"] = f.mkt_margin + adj_m * c.shrink["spread"]
    f["pred_total"] = f[total_line] + adj_t * c.shrink["total"]
    sm_, st = c.sigma_margin, c.sigma_total
    line = f[spread_line]
    # P(home covers) with a continuity correction so whole-number lines can push
    f["p_home_cover"] = 1 - _phi((-line - f.pred_margin + 0.5 * (line % 1 == 0)) / sm_)
    f["p_away_cover"] = _phi((-line - f.pred_margin - 0.5 * (line % 1 == 0)) / sm_)
    tl = f[total_line]
    f["p_over"] = 1 - _phi((tl - f.pred_total + 0.5 * (tl % 1 == 0)) / st)
    f["p_under"] = _phi((tl - f.pred_total - 0.5 * (tl % 1 == 0)) / st)
    # Moneyline: start from DraftKings' no-vig probability, shift it by the model adjustment (probit scale)
    mlh, mla = f.ml_home.astype(float), f.ml_away.astype(float)
    ih = np.where(mlh > 0, 100 / (mlh + 100), -mlh / (-mlh + 100))
    ia = np.where(mla > 0, 100 / (mla + 100), -mla / (-mla + 100))
    p_mkt = ih / (ih + ia)
    f["p_home_win_mkt"] = p_mkt
    f["p_home_win"] = _phi(_phi_inv(p_mkt) + adj_m * c.shrink["ml"] / sm_)
    f.loc[np.isnan(p_mkt), "p_home_win"] = np.nan
    f["p_away_win"] = 1 - f.p_home_win
    return f


# ---------------------------------------------------------------- odds helpers
def american_to_decimal(a: float) -> float:
    return 1 + a / 100 if a > 0 else 1 + 100 / abs(a)


def decimal_to_american(d: float) -> int:
    return int(round((d - 1) * 100)) if d >= 2 else int(round(-100 / (d - 1)))


def no_vig(a1: float, a2: float) -> tuple[float, float]:
    i1, i2 = 1 / american_to_decimal(a1), 1 / american_to_decimal(a2)
    return i1 / (i1 + i2), i2 / (i1 + i2)


def legs_for_game(row, include_ml: bool = True, max_dog: float = 250) -> list[dict]:
    """Candidate legs with model probability, DK price, and expected value per $1."""
    legs = []

    def add(kind, side, label, p, odds, line=None):
        if odds is None or (isinstance(odds, float) and math.isnan(odds)) or p is None or np.isnan(p):
            return
        dec = american_to_decimal(odds)
        legs.append({"event_id": row.event_id, "game": f"{row.away} @ {row.home}", "kind": kind, "side": side,
                     "label": label, "line": line, "odds": int(odds), "decimal": round(dec, 4),
                     "p": float(p), "ev": float(p * dec - 1), "start_utc": row.start_utc})

    sh = row.spread_home
    if sh is not None and not np.isnan(sh):
        add("spread", "home", f"{row.home} {sh:+g}", row.p_home_cover, row.spread_home_odds, sh)
        add("spread", "away", f"{row.away} {-sh:+g}", row.p_away_cover, row.spread_away_odds, -sh)
    if row.total is not None and not np.isnan(row.total):
        add("total", "over", f"Over {row.total:g} ({row.away}/{row.home})", row.p_over, row.over_odds, row.total)
        add("total", "under", f"Under {row.total:g} ({row.away}/{row.home})", row.p_under, row.under_odds, row.total)
    if include_ml:
        for side, team, p, o in (("home", row.home, row.p_home_win, row.ml_home),
                                 ("away", row.away, row.p_away_win, row.ml_away)):
            if o is not None and not np.isnan(o) and o <= max_dog:  # longshot ML lose ~17%/bet historically
                add("ml", side, f"{team} ML", p, o)
    return legs
