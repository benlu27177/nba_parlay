"""Walk-forward backtest at DraftKings opening prices.

Each test season's coefficients are fit only on earlier seasons. Legs are priced at the opening odds
(the live runner bets early in the day, so opening is the closer analogue), and we also report
closing-line value: how often the line moved toward our side by tip-off.
"""
from __future__ import annotations

import itertools
import json
import sys

import numpy as np
import pandas as pd

import data
import features
import model

TEST_SEASONS = [2025, 2026, 2027]


def settle_leg(leg: dict, g) -> float:
    """Returns 1 win, 0 loss, 0.5 push (push = leg removed from parlay)."""
    m, pts = g.home_score - g.away_score, g.home_score + g.away_score
    if leg["kind"] == "spread":
        v = (m if leg["side"] == "home" else -m) + leg["line"]
    elif leg["kind"] == "total":
        v = (pts - leg["line"]) * (1 if leg["side"] == "over" else -1)
    else:
        v = m if leg["side"] == "home" else -m
    return 1.0 if v > 0 else (0.5 if v == 0 else 0.0)


def open_frame(f: pd.DataFrame) -> pd.DataFrame:
    """Swap opening prices into the line columns used by model.predict / legs_for_game."""
    o = f.copy()
    o["close_spread_home"], o["close_total"] = f.spread_home, f.total
    for c in ("spread_home", "spread_home_odds", "spread_away_odds", "total", "over_odds", "under_odds",
              "ml_home", "ml_away"):
        o[c] = f[f"open_{c}"]
    return o


def daily_legs(f: pd.DataFrame, coefs: model.Coefs, min_ev: float, kinds=("spread", "total", "ml")) -> pd.DataFrame:
    p = model.predict(f, coefs)
    rows = []
    for g in p.itertuples():
        legs = [l for l in model.legs_for_game(g) if l["kind"] in kinds]
        if not legs:
            continue
        best = max(legs, key=lambda l: l["ev"])  # one leg per game: no same-game correlation
        if best["ev"] >= min_ev:
            best["result"] = settle_leg(best, g)
            best["date"] = g.date
            best["season"] = g.season
            # closing line value (points) for spread/total legs
            if best["kind"] == "spread":
                close = g.close_spread_home if best["side"] == "home" else -g.close_spread_home
                best["clv"] = best["line"] - close
            elif best["kind"] == "total":
                # over bettors gain when the total rises after they bet; under bettors when it falls
                best["clv"] = (g.close_total - best["line"]) if best["side"] == "over" else (best["line"] - g.close_total)
            else:
                best["clv"] = np.nan
            rows.append(best)
    return pd.DataFrame(rows)


def parlay_results(legs: pd.DataFrame, size: int, per_day: int = 1, stake: float = 10.0) -> pd.DataFrame:
    """Each day: take the top-EV legs and build `per_day` parlays of `size` legs (disjoint legs)."""
    out = []
    for day, d in legs.sort_values("ev", ascending=False).groupby("date"):
        top = d.head(size * per_day).to_dict("records")
        for i in range(per_day):
            group = top[i * size:(i + 1) * size]
            if len(group) < size:
                break
            dec, p_model, lost = 1.0, 1.0, False
            for l in group:
                if l["result"] == 0:
                    lost = True
                elif l["result"] == 1:
                    dec *= l["decimal"]
                p_model *= l["p"]
            pnl = -stake if lost else stake * (dec - 1)
            out.append({"date": day, "season": group[0]["season"], "size": size, "stake": stake,
                        "pnl": pnl, "won": not lost, "p_model": p_model,
                        "price": float(np.prod([l["decimal"] for l in group]))})
    return pd.DataFrame(out)


def summarize_singles(l: pd.DataFrame) -> pd.DataFrame:
    l = l.copy()
    l["pnl"] = np.where(l.result == 1, l.decimal - 1, np.where(l.result == 0, -1, 0))
    g = l.groupby(["season", "kind"]).agg(bets=("pnl", "size"), win_rate=("result", lambda r: (r[r != .5] == 1).mean()),
                                          roi=("pnl", "mean"), avg_ev=("ev", "mean"), clv=("clv", "mean"))
    return g.round(3)


def run(min_ev_grid=(0.0, 0.02, 0.04, 0.06), kinds=("spread", "total", "ml"), verbose=True):
    h = data.history(refresh_current=False)
    f = features.build(h, half_life=35, alpha=3)
    f = f[f.completed & f.rr_spread.notna()]
    res = {}
    for min_ev in min_ev_grid:
        all_legs = []
        for s in TEST_SEASONS:
            coefs = model.fit(f, [x for x in range(2024, s)])
            test = open_frame(f[(f.season == s) & f.open_spread_home.notna()])
            all_legs.append(daily_legs(test, coefs, min_ev, kinds))
        legs = pd.concat(all_legs, ignore_index=True)
        legs["pnl"] = np.where(legs.result == 1, legs.decimal - 1, np.where(legs.result == 0, -1, 0))
        singles = {"bets": len(legs), "roi": legs.pnl.mean(), "win": (legs.result[legs.result != .5] == 1).mean(),
                   "clv": legs.clv.mean()}
        par = {k: parlay_results(legs, k) for k in (2, 3, 4)}
        res[min_ev] = (legs, par)
        if verbose:
            print(f"\n=== min EV {min_ev:.0%} | singles: {singles['bets']} bets, win {singles['win']:.3f}, "
                  f"ROI {singles['roi']:+.3f}, avg CLV {singles['clv']:+.2f} pts")
            print(summarize_singles(legs).to_string())
            for k, p in par.items():
                if len(p):
                    print(f"  {k}-leg parlays: {len(p)}, hit {p.won.mean():.3f} (model said {p.p_model.mean():.3f}), "
                          f"ROI {p.pnl.sum() / p.stake.sum():+.3f}, $10/day P&L ${p.pnl.sum():+.0f}")
    return res


if __name__ == "__main__":
    kinds = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("spread", "total", "ml")
    run(kinds=kinds)
