"""Props backtest on this season's DraftKings main lines: old rule vs new (projection v2) rule.

Walk-forward: projection models are trained on seasons before this one only; the logistic layer that turns a
projection gap into a hit chance is fit on Oct 20 - Nov 4 DraftKings lines and tested on Nov 5 onward.

    python3 props_backtest.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import data
import props_model as pm
import props_v2 as v2

APP_MARKETS = ["pts", "reb", "ast", "pra"]
SPLIT = "20261104"


def frame() -> pd.DataFrame:
    p, b = pm.load()
    h = data.history(refresh_current=False)
    d = pm.build_frame(p, b)
    d = d[d.proj.notna() & d.actual.notna() & (d["min"] > 0) & (d.games_before >= 3) & (d.provider == 100)
          & d.odds_a.notna() & d.odds_b.notna()].copy()
    f = v2.build_features(b, h)
    cur = int(d.season.max())
    models = v2.fit(f, [s for s in sorted(f.season.dropna().unique().astype(int)) if s < cur])
    pr = v2.predict(f[f.season == cur], models)
    l = pr.melt(id_vars=["event_id", "athlete_id"], var_name="market", value_name="v2")
    l["market"] = l.market.str[3:]
    d = d.merge(l, on=["event_id", "athlete_id", "market"], how="left")
    d = d[d.v2.notna()].copy()
    io, iu = pm._implied(d.odds_a), pm._implied(d.odds_b)
    d["mkt"] = pm._logit(io / (io + iu))
    d["z2"] = (d.v2 - d.line) / np.sqrt(d.line.clip(lower=0.5))
    d["miss"] = d.team_missing_min / 48
    d["dec_u"] = pm.american_to_decimal(d.odds_b)
    d["res"] = np.sign(d.actual - d.line)
    d["pnl_u"] = np.where(d.res == 0, 0, np.where(d.res < 0, d.dec_u - 1, -1))
    return d


def rules(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tr, te = d[d.date <= SPLIT], d[d.date > SPLIT].copy()
    c1 = pm.fit(tr, C=0.1)
    te["p1"] = pm.predict(te, c1)
    te["ev1"] = (1 - te.p1) * te.dec_u - 1
    te["zv1"] = (te.proj - te.line) / np.sqrt(te.line.clip(lower=0.5))
    trr = tr[tr.res != 0]
    lr = LogisticRegression(C=0.3, max_iter=1000).fit(trr[["mkt", "z2", "miss"]], (trr.res > 0).astype(int))
    te["p2"] = lr.predict_proba(te[["mkt", "z2", "miss"]])[:, 1]
    te["ev2"] = (1 - te.p2) * te.dec_u - 1
    u = te[te.market.isin(APP_MARKETS)]
    return {
        "old": u[(u.ev1 >= 0) & (u.ev1 <= 0.10) & (u.zv1.abs() <= 1)].assign(p_model=lambda x: 1 - x.p1),
        "new": u[(u.ev2 >= 0) & (u.ev2 <= 0.06)].assign(p_model=lambda x: 1 - x.p2),
    }


def summary_rows() -> list[dict]:
    d = frame()
    r = rules(d)
    out = []
    for key, name in (("old", "Prop unders, old model"), ("new", "Prop unders, new model (in use)")):
        q = r[key]
        pnl = q.pnl_u.to_numpy()
        se = pnl.std() / np.sqrt(len(pnl))
        out.append({"family": "Props & winners", "strategy": name, "priced_at": "DraftKings closing, Nov 5-17 test",
                    "bets": int(len(q)), "hit_rate": round(float((q.res < 0).sum() / max((q.res != 0).sum(), 1)), 3),
                    "model_hit_rate": round(float(q.p_model.mean()), 3), "roi": round(float(pnl.mean()), 3),
                    "roi_low": round(float(pnl.mean() - 1.96 * se), 3),
                    "roi_high": round(float(pnl.mean() + 1.96 * se), 3)})
    return out


if __name__ == "__main__":
    for r in summary_rows():
        print(r)
