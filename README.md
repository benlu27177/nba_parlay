# nba_parlay

An NBA player-prop model that prices PrizePicks lines and builds Flex entries. It projects each player's stats
with gradient-boosted models, turns the projection into a hit chance anchored to DraftKings' price, re-prices
that chance at PrizePicks' number, and packs the strongest unders into 5-pick Flex entries. A separate team model
prices spreads, totals and game winners.

## How it works

1. `data.py` and `props_data.py` pull ESPN schedules, scores, box scores and injury notes, plus DraftKings lines
   from ESPN's odds feeds.
2. `props_v2.py` projects every player's points, rebounds, assists and combos with one gradient-boosted model per
   stat (Poisson loss), trained on every player-game since 2022-23 using only what was known before each game
   (inputs below).
3. `props_live.py` turns the projection into a hit chance with a logistic model that starts at DraftKings' no-vig
   price and adds the projection gap (projection minus line, scaled by √line) and the minutes of teammates who
   are out.
4. `prizepicks.price_board()` reads a pasted PrizePicks board. For each line it finds the negative binomial mean
   that matches the model's P(over) at DraftKings' line, using one variance/mean ratio per stat (points 3.1, PRA
   3.0, rebounds 1.35, assists 1.25, R+A 1.5, threes 1.2), and reads off P(under) at PrizePicks' line.
   Whole-number lines can push. At most half a point of line difference is credited in the pick's favor
   (`MAX_LINE_EDGE`), because a bigger gap usually means the DraftKings line is stale.
5. `prizepicks.build_from_board()` keeps unders on standard lines rated 55.3% or better (5-pick Flex breaks even
   at about 54.2% per pick), best first, with one player per team where possible, at most two per game and no
   player in more than one entry. Entries rated below +5% aren't made. Each pick carries a cutoff ("Less 18.5:
   only if PrizePicks shows 18.5 or higher"), and backups are listed for picks that move before entry.
6. Each entry is 2.5% of the money in play, capped at $5 (`ENTRY_FRACTION`, `MAX_STAKE`). Four overlapping
   entries come to about 10% a night, the Kelly-optimal spend if the model is right.

Projection inputs:

| Group | Inputs |
|---|---|
| Form | Weighted per-game stats and per-minute rates (5- and 15-game half-lives) |
| Minutes | 3/5/15-game weighted minutes, last game, share of recent starts, days off, back-to-backs |
| Role | Rotation teammates out tonight, their share of team minutes and of each stat, the player's own share |
| Game | DraftKings total and spread (pace, blowout risk), team implied points, home/away |
| Opponent | Stat allowed recently relative to league average |

The team model (`features.py`, `model.py`) combines Elo (K=20, margin-of-victory multiplier, 25% reversion between
seasons) with recency-weighted ridge ratings of margin and points (35-day half-life), plus rest, back-to-backs and
travel. Its prediction is the DraftKings line plus a fitted coefficient times (ratings − line) plus schedule
terms, shrunk by a factor chosen leave-one-season-out, with a normal distribution around it (SD about 14.1 for
the margin, 18.3 for the total). Game winners start from DraftKings' no-vig moneyline.

## Results

All numbers are out of sample: walk-forward, or on data the model never trained on.

Projection error against actual box scores:

| | 2025-26, old → new model | 2026-27, old → new model |
|---|---|---|
| Points | 4.61 → 4.42 (−4.1%) | 4.77 → 4.43 (−7.2%) |
| Rebounds | 1.89 → 1.84 (−2.9%) | 1.93 → 1.82 (−5.4%) |
| Assists | 1.34 → 1.31 (−2.3%) | 1.37 → 1.30 (−4.7%) |
| PRA | 6.11 → 5.75 (−5.8%) | 6.34 → 5.77 (−8.9%) |

Hit-chance accuracy on a held-out stretch of DraftKings lines:

| | Log loss (lower is better) |
|---|---|
| DraftKings' own price | 0.68931 |
| Old model | 0.69182 |
| Current model | 0.68837 (beats DraftKings' price in 76% of bootstrap resamples) |

Hit rate by the model's rating, every DraftKings line over four weeks (cross-fit), at DraftKings' exact number:

| Model hit chance | Picks | Hit |
|---|---|---|
| 55%+ | 3,576 | 57.7% |
| 57%+ | 1,849 | 59.1% (95%: 56.9-61.4%) |
| 60%+ | 535 | 63.9% |

Unders rated 57%+ hit 59.8% and overs 55.9%, so only unders are used. The edge depends on getting DraftKings'
number: the same picks hit 51% half a point worse and 43% a full point worse, which is why every pick has a
cutoff.

Richer models didn't beat the live hit-chance layer. Walk-forward over 18,042 props (train on earlier weeks,
predict the next):

| Version | Log loss | Unders rated 55.3%+: hit rate |
|---|---|---|
| Live logistic (3 inputs) | 0.6871 | 57.9% (4,639) |
| DraftKings price only | 0.6890 | 57.5% (3,008) |
| Logistic, 23 inputs | 0.6902 | 55.9% (6,998) |
| Boosted trees, 23 inputs | 0.6935 | 55.9% (5,421) |
| Boosted trees + 3 past seasons of lines | 0.6883 | 57.3% (5,148) |

The bigger models overfit (their surest picks said 64% and hit 56%), while the live layer is well calibrated
(said 58.3%, hit 57.9%).

Team model, walk-forward from 2024-25:

| | Opening lines | Closing lines |
|---|---|---|
| Spreads/totals (+3% EV) | 54.5% win, +6.1% (95%: −1.1% to +13.3%) | 48.9%, −5.6% |
| Game winners (EV 0-10%) | +7.2% (−3.0% to +17.5%) | +6.2% (−4.9% to +17.4%) |

The spread/total edge only exists against early lines: the model predicts where lines move, not closing-line
results.

Tested and dropped:

| Idea | Result |
|---|---|
| Betting against a second market's price (Kalshi) | Kalshi predicted props worse than DraftKings (log loss 0.6947 vs 0.6912) and added nothing beside it |
| Lineup-aware player ratings (game-level RAPM) | Predicts DraftKings line moves (t=10.5) but adds nothing at closing lines |
| Following prop line movement | Significant in sample, slightly worse forward predictions |
| Overs | Lost at every EV level |
| Kelly sizing on each pick's edge | Edges too uncertain to size by; flat fractions instead |

## Usage

```bash
pip install pandas numpy requests scipy scikit-learn statsmodels
python3 live.py board-preview board.txt    # price a pasted PrizePicks board: entries plus backups
python3 live.py board board.txt --replace  # record the entries in data/ledger.json
python3 live.py settle                     # grade finished entries
python3 live.py status                     # ledger summary
```

`board.txt` is the PrizePicks NBA page copied whole from the site; the parser skips everything but the lines,
and Demons and Goblins (no Less option) are left out. The first run downloads several seasons of ESPN data into
`data/`, which takes a few minutes. Board options: `--budget X`, `--entries N`, `--stake X`, `--size N`,
`--kind flex|power`, `--uses N`, `--allow-questionable` (by default, teams with a regular listed questionable are
skipped). PrizePicks payouts vary by state, so check `PAYOUTS` in `prizepicks.py` against the app.

## Files

| File | What it does |
|---|---|
| `data.py` | ESPN schedules, scores and injury notes, DraftKings lines from ESPN's feeds |
| `features.py`, `model.py` | Team model |
| `props_data.py` | DraftKings player-prop lines and ESPN box scores |
| `props_v2.py` | Player projections (gradient boosting) |
| `props_model.py` | Earlier projection model and shared pricing helpers |
| `props_live.py` | Today's prop candidates and hit chances |
| `prizepicks.py` | Board parser, PrizePicks pricing, entry builder, payouts, settlement |
| `live.py` | Daily runner and ledger |
| `backtest.py`, `props_backtest.py` | Walk-forward backtests |

## Data notes

- DraftKings lines come from ESPN's odds feeds, since DraftKings' own API refuses datacenter traffic. Most of
  2024-25 only has ESPN BET lines, and ESPN BET prop prices before this season carry no information, so prop
  modeling uses DraftKings lines from October 2026 on.
- In the feed, the first price of each prop pair is the over.
- PrizePicks-line pricing was never backtested on real PrizePicks lines (only DraftKings'), so it's the
  least-tested part of the system.
