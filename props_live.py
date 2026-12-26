"""Today's player-prop and game-winner legs.

Props: projection v2 (props_v2.py, gradient-boosted over minutes, role, game environment and
opponent) compared with DraftKings' main over/under line, then a logistic model that starts at DraftKings'
no-vig price and adds the projection gap and teammates out. Out of sample (Nov 5-17 DraftKings lines) every
under it rated 0-6% EV returned +3.0% on points/rebounds/assists/PRA, against +1.1% for the old rule; its
claimed edges above 6% lost, so they're skipped. Game winners: market-anchored moneyline model from model.py.
"""
from __future__ import annotations

import json
import pickle
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import data
import model
import props_data
import props_model as pm
import props_v2 as v2

ROOT = Path(__file__).resolve().parent
CACHE_PATH = ROOT / "data" / "props_v2_cache.pkl"
LABEL = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "fg3": "3-Pointers", "pra": "Pts+Reb+Ast",
         "pr": "Pts+Reb", "pa": "Pts+Ast", "ra": "Reb+Ast"}
APP_MARKETS = ["pts", "reb", "ast", "pra"]   # the four stats DraftKings' app lists
LOGIT_FEATS = ["mkt", "z2", "miss"]
MAX_UNDER_EV = 0.06


def _design(d: pd.DataFrame) -> pd.DataFrame:
    io, iu = pm._implied(d.odds_a), pm._implied(d.odds_b)
    x = pd.DataFrame(index=d.index)
    x["mkt"] = pm._logit(io / (io + iu))
    x["z2"] = (d.v2 - d.line) / np.sqrt(d.line.clip(lower=0.5))
    x["miss"] = d.out_min.fillna(0) / 48.0
    return x


def _long(feat: pd.DataFrame, proj: pd.DataFrame) -> pd.DataFrame:
    l = proj.melt(id_vars=["event_id", "athlete_id"], var_name="market", value_name="v2")
    l["market"] = l.market.str[3:]
    keep = feat[["event_id", "athlete_id", "team", "name", "games_before", "out_min", "played", "min"]]
    return l.merge(keep, on=["event_id", "athlete_id"], how="left")


def models(hist: pd.DataFrame, box: pd.DataFrame, refresh: bool = False) -> dict:
    """Once a day: (1) projection models trained on every completed game, (2) projection models trained on
    seasons before this one, used to give this season's DraftKings lines honest out-of-sample projections,
    (3) the logistic layer fit on those DraftKings lines."""
    # retrain whenever a new game has finished (keyed on the latest completed game, not the calendar date)
    done_games = hist[hist.completed]
    key = f"{done_games.start_utc.max()}|{len(done_games)}"
    if CACHE_PATH.exists() and not refresh:
        c = pickle.loads(CACHE_PATH.read_bytes())
        if c.get("key") == key:
            return c
    games = hist.copy()
    feat = v2.build_features(box, games)
    cur = int(games.season.max())
    gbm_all = v2.fit(feat, sorted(feat.season.dropna().unique().astype(int).tolist()))
    gbm_oos = v2.fit(feat, [s for s in sorted(feat.season.dropna().unique().astype(int)) if s < cur])
    # this season's completed DraftKings main lines
    done = hist[hist.completed & (hist.date >= "20261001")]
    p = props_data.all_props(done)
    p = p[(p.provider == 100) & p.odds_a.notna() & p.odds_b.notna()]
    cf = feat[feat.season == cur]
    d = p.merge(_long(cf, v2.predict(cf, gbm_oos)), on=["event_id", "athlete_id", "market"], how="inner")
    act = box.copy()
    for c_, parts in pm.COMBOS.items():
        act[c_] = sum(act[x] for x in parts)
    act = act.melt(id_vars=["event_id", "athlete_id"], value_vars=pm.MARKETS, var_name="market", value_name="actual")
    d = d.merge(act, on=["event_id", "athlete_id", "market"], how="left")
    d = d[d.played & (d.games_before >= 3) & d.actual.notna() & (d.actual != d.line) & d.v2.notna()]
    lr = LogisticRegression(C=0.3, max_iter=1000).fit(_design(d)[LOGIT_FEATS], (d.actual > d.line).astype(int))
    out = {"key": key, "fit_at": datetime.now(timezone.utc).isoformat(), "gbm_all": gbm_all, "logit": lr,
           "n_logit": int(len(d))}
    CACHE_PATH.write_bytes(pickle.dumps(out))
    return out


def prop_legs(games: pd.DataFrame, hist: pd.DataFrame) -> list[dict]:
    """Both sides of every DraftKings main line in `games` (upcoming only) with model hit chance and EV."""
    box = props_data.all_box(hist)
    m = models(hist, box)
    game_day = datetime.fromisoformat(games.start_utc.iloc[0].replace("Z", "+00:00")).astimezone(
        ZoneInfo("America/New_York")).date()
    out_ids, unsure_ids = data.availability(game_day=game_day)
    rows = []
    for g in games.itertuples():
        for r in props_data.fetch_props(g.event_id, 100, fresh=True):
            rows.append({**r, "date": g.date, "start_utc": g.start_utc})
    if not rows:
        return []
    props = pd.DataFrame(rows)
    # DraftKings only posts props for players it expects to play: they count as available for their teammates'
    # projections even if the injury report still lists them (ESPN's report often lags by a day)
    listed = set(props.athlete_id.astype(str))
    out_ids = out_ids - listed
    # no props on players ruled out, or questionable (their minutes are a guess; DraftKings voids if they sit)
    props = props[props.odds_a.notna() & props.odds_b.notna() & ~props.athlete_id.isin(out_ids | unsure_ids)]
    # tonight's rosters: everyone who played for a team playing tonight in the last 21 days
    recent = box[pd.to_datetime(box.start_utc) >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=21)]
    last = recent.sort_values("start_utc").groupby("athlete_id").tail(1)
    by_team = {}
    for g in games.itertuples():
        by_team[g.home] = g
        by_team[g.away] = g
    synth = []
    for r in last.itertuples():
        g = by_team.get(r.team)
        if g is None:
            continue
        synth.append({"event_id": g.event_id, "team": r.team, "athlete_id": r.athlete_id, "name": r.name,
                      "starter": False, "dnp": r.athlete_id in out_ids, "upcoming": True, "min": np.nan,
                      "pts": np.nan, "reb": np.nan, "ast": np.nan, "fg3": np.nan, "fg3a": np.nan,
                      "date": g.date, "start_utc": g.start_utc, "season": g.season, "home": g.home, "away": g.away})
    if not synth:
        return []
    allbox = pd.concat([box.assign(upcoming=False), pd.DataFrame(synth)], ignore_index=True)
    sched = pd.concat([hist[~hist.event_id.isin(games.event_id)],
                       games[["event_id", "home", "away", "spread_home", "total", "date", "start_utc", "season"]]],
                      ignore_index=True)
    feat = v2.build_features(allbox, sched)
    tf = feat[feat.event_id.isin(games.event_id) & feat.upcoming & feat.avail]
    d = props.merge(_long(tf, v2.predict(tf, m["gbm_all"])), on=["event_id", "athlete_id", "market"], how="inner")
    d = d[(d.games_before >= 3) & d.v2.notna()].reset_index(drop=True)
    if d.empty:
        return []
    d["p_over"] = m["logit"].predict_proba(_design(d)[LOGIT_FEATS])[:, 1]
    gname = {g.event_id: f"{g.away} @ {g.home}" for g in games.itertuples()}
    legs = []
    for r in d.itertuples():
        for side, p, odds in (("over", r.p_over, r.odds_a), ("under", 1 - r.p_over, r.odds_b)):
            dec = float(pm.american_to_decimal(odds))
            legs.append({
                "event_id": r.event_id, "game": gname.get(r.event_id, ""), "kind": "prop", "side": side,
                "label": f"{r.name} {side.title()} {r.line:g} {LABEL[r.market]}", "line": float(r.line),
                "odds": int(odds), "decimal": round(dec, 4), "p": float(p), "ev": float(p * dec - 1),
                "start_utc": r.start_utc, "model_line": round(float(r.v2), 1),
                "gap_points": round(float(abs(r.v2 - r.line)), 1), "athlete_id": r.athlete_id, "market": r.market,
                "player": r.name, "team": r.team, "date": r.date,
                "z": float((r.v2 - r.line) / np.sqrt(max(r.line, 0.5))),
                "open_line": r.open_line, "dk_updated": getattr(r, "updated", None),
            })
    return legs


def qualifies(l: dict) -> bool:
    """Props: unders only, on the four stats DraftKings' app lists, model EV 0-6% (its bigger claimed edges
    were mostly projection mistakes and lost). Game winners: model EV 0-10%, +250 or shorter (in model.py)."""
    if l["kind"] == "prop":
        return l["side"] == "under" and l["market"] in APP_MARKETS and 0.0 <= l["ev"] <= MAX_UNDER_EV
    return 0.0 <= l["ev"] <= 0.10


def ml_legs(pred: pd.DataFrame) -> list[dict]:
    out = []
    for g in pred.itertuples():
        for l in model.legs_for_game(g, include_ml=True):
            if l["kind"] == "ml":
                l["model_line"] = round(float(g.p_home_win if l["side"] == "home" else g.p_away_win), 3)
                l["gap_points"] = 0.0
                l["date"] = g.date
                out.append(l)
    return out


# ---------------------------------------------------------------- settlement helpers
def prop_result(leg: dict) -> tuple[float | None, str | None]:
    """(result, final text). Player who doesn't play -> void (0.5), as DraftKings voids those props."""
    box = props_data.fetch_box(leg["event_id"], fresh=True)
    if not box:
        return None, None
    row = next((b for b in box if b["athlete_id"] == leg["athlete_id"]), None)
    if row is None or row["dnp"] or not row.get("min"):
        return 0.5, "did not play (void)"
    parts = pm.COMBOS.get(leg["market"], [leg["market"]])
    actual = sum(row[p] or 0 for p in parts)
    v = (actual - leg["line"]) * (1 if leg["side"] == "over" else -1)
    return (1.0 if v > 0 else 0.5 if v == 0 else 0.0), f'{leg["player"]}: {actual:g} {LABEL[leg["market"]].lower()}'


def prop_close(leg: dict) -> float | None:
    rows = props_data.fetch_props(leg["event_id"], 100, fresh=True)
    r = next((r for r in rows if r["athlete_id"] == leg["athlete_id"] and r["market"] == leg["market"]), None)
    return None if r is None else r["line"]
