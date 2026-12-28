# Player points model

Predicts the FPL points of every player for the next one to six gameweeks, from [data/player_history](../../data/player_history/README.md).

```bash
python modeling/players/predict.py        # next six gameweeks, needs the FPL site
python modeling/players/optimizer_export.py  # the same, for the FPL-Optimization app
python modeling/players/backtest.py       # test on past seasons, about 10 minutes
python modeling/players/test_features.py  # check that nothing leaks from the future
python modeling/players/test_points_model.py  # check that ruled-out players get next to nothing
python modeling/players/test_optimizer_export.py
```

Update the history first with `python processing/player_history.py --live`. `predict.py` warns when finished gameweeks are missing.

Expected goals and assists come from FotMob for every match since 2020-21, read from `data/fotmob/<year>.csv.gz`. Git ignores those files, so collect them with `scraping/fotmob.py` (see the main README): all seasons from 2020 once, then the current one after each gameweek. Where a match is missing the model uses FPL's own numbers, which are nearly the same, then Understat, FBref, and FPL's threat and creativity.

## Feeding the team optimizer

Before each deadline, once the last gameweek is finished:

```bash
python processing/player_history.py --live
python scraping/fotmob.py
python modeling/players/optimizer_export.py --team-id 123456 --optimizer ../FPL-Optimization
```

This writes `data/projections/enriched_expected_points_GW<next>.csv` in the app's folder, replacing any file already there for that gameweek. Without `--optimizer` it goes to `data/predictions/optimizer/`. Without `--team-id` it uses `team-id` in `info.json`.

- The FPL team id changes every season. Use the same one in the app's sidebar. The script prints the team's name and squad to check.
- `purchase_price` is today's price for everyone, because that is what the app pays when it buys.
- `selling_price` is today's price, except for your squad: what you paid plus half of the profit, rounded down. What you paid comes from your transfers on the FPL site, leaving out free hits, or the price at the start of the season for players you never transferred in. This assumes the team was entered before GW1.
- `xMins` is the expected minutes per match: the chances of a short and of a long appearance, times the usual minutes in each case.
- Players who share a name get their club added, such as `Palmer (CHE)`.
- `<gw>_Pts` and `<gw>_xMins` repeat the values by gameweek, which the app's free hit plans read.

## How it works

1. **Minutes.** The chance that a player gets no minutes, 1 to 59, or 60 or more. The next gameweek has its own model, since injury news says much more about it than about later ones. Players FPL lists at 0% get at most a 4% chance of playing it, which is how often such regular starters did play when the news was under two days old.
2. **Points given the minutes**, under the rules every season shares.
3. **Defensive contribution points**, predicted apart and added from 2025-26 on, when they began. Older seasons therefore stay usable for steps 1 and 2.

Expected points are the sum over the three cases of step 1. All parts are gradient boosted trees from scikit-learn. A double gameweek is the sum of its two matches.

The features are recent minutes, rates per 90 (points, expected goals and assists, bonus, defensive actions...) over three time spans, price, ownership, injury status, and expected goals for both teams. Those come from attack and defence ratings refitted on past scores before each gameweek (`features.team_ratings`). They are Poisson ratings like the ones in `modeling/fixtures/dixon_coles.py`, which itself reads FiveThirtyEight files.

FPL's own forecast is not used, neither as a feature nor as a baseline.

## Results

Settings were chosen on 2022-23 and 2023-24. The model was then tested on the three later seasons, refitted every six gameweeks on earlier matches only.

Typical error in points per player and gameweek (RMSE, lower is better), next gameweek. *Regulars* averaged 60 minutes or more over their club's last five matches, which is known at the deadline.

| | 2024-25 all | regulars | 2025-26 all | regulars | 2026-27 to GW16 all | regulars |
| --- | --- | --- | --- | --- | --- | --- |
| **Model** | 1.88 | 3.01 | 1.90 | 3.06 | 2.06 | 3.11 |
| Average, last 38 matches | 2.06 | 3.16 | 2.10 | 3.28 | 2.30 | 3.35 |
| Average, last 20 | 2.05 | 3.18 | 2.08 | 3.25 | 2.27 | 3.31 |
| Average, last 10 | 2.05 | 3.24 | 2.09 | 3.30 | 2.25 | 3.34 |
| Average, last 5 | 2.09 | 3.36 | 2.13 | 3.43 | 2.28 | 3.43 |
| Average, last 3 | 2.17 | 3.52 | 2.19 | 3.59 | 2.36 | 3.59 |
| Last match | 2.59 | 4.26 | 2.61 | 4.38 | 2.78 | 4.34 |
| Average, last 10 played | 2.43 | 3.25 | 2.47 | 3.31 | 2.59 | 3.35 |
| Position average | 2.34 | 3.64 | 2.38 | 3.74 | 2.52 | 3.82 |
| Random past result | 3.38 | 4.40 | 3.43 | 4.44 | 3.51 | 4.50 |
| Random, same position | 3.43 | 4.42 | 3.39 | 4.45 | 3.56 | 4.63 |

The model's error is lower than every baseline's in each season, for all players and for regulars, and the 95% intervals over gameweeks exclude zero (`improvement.csv`).

Average points per gameweek of the 4-4-2 each method would pick, with no budget and no captain:

| | 2024-25 | 2025-26 | 2026-27 to GW16 |
| --- | --- | --- | --- |
| **Model** | 59.6 | 56.6 | 53.8 |
| Average, last 38 matches | 51.1 | 43.6 | 46.9 |
| Average, last 20 | 49.7 | 47.1 | 48.8 |
| Average, last 10 | 49.3 | 42.2 | 48.6 |
| Average, last 5 | 50.0 | 43.0 | 44.9 |
| Random past result | 14.4 | 14.9 | 15.6 |

Six gameweeks ahead:

| | 2024-25 | 2025-26 | 2026-27 to GW16 |
| --- | --- | --- | --- |
| **Model** | 50.9 | 48.0 | 41.8 |
| Average, last 38 matches | 48.6 | 40.3 | 41.4 |
| Average, last 20 | 45.5 | 42.4 | 40.3 |
| Average, last 10 | 45.4 | 41.6 | 35.7 |
| Average, last 5 | 43.9 | 39.6 | 34.4 |
| Random past result | 14.1 | 14.4 | 16.2 |

Taking expected goals from FotMob instead of FPL left the error in these three seasons unchanged (0.01%). In 2022-23, where FPL has none before gameweek 16, the error on regulars fell by 0.13% (95% interval 0.04% to 0.22%).

The full tables are in `data/predictions/players/backtest/`: `metrics.csv` (by season, horizon, position and method), `improvement.csv` and `best_eleven.csv`.

## Against FPL Review

`fpl_review.py` scores the model against FPL Review's past Massive Data predictions, the `fplreview_mp.csv` files in the FPL-Scraper-secret repository, from 2021-22 GW24 to 2022-23 GW38. Those are earlier seasons than the test above, so the model is refitted on the matches before them.

```bash
python modeling/players/fpl_review.py ../FPL-Scraper-secret
```

FPL Review is slightly ahead for the next gameweek, and the gap shrinks further ahead. Regular starters, RMSE:

| Gameweeks ahead | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| Model | 3.12 | 3.04 | 3.01 | 3.01 | 3.02 | 3.02 |
| FPL Review | 3.08 | 3.01 | 2.99 | 3.00 | 3.01 | 3.01 |

- For the next gameweek the model's RMSE is 1.3% higher (95% interval 0.7% to 1.8%). Five and six gameweeks ahead the two cannot be told apart.
- Before the switch to FotMob, players who did not play were 10% of these predictions and 40% of the gap in squared error. Among those who played 60 minutes or more the model was still 1.1% behind.
- File dates prove that only 7 of the 52 gameweeks were saved before the deadline. Before the switch to FotMob there was no gap on those, and 1.6% on the others.
- Further ahead, only matches already scheduled at the time count. The backtest knows the final fixture list and FPL Review did not, which would otherwise flatter the model.
- Model settings were chosen on 2022-23 and 2023-24, so 2022-23 is not fully unseen.
- The predictions themselves are not committed. The scores are in `data/predictions/players/fpl_review/`.

## Limits

- Single matches are mostly luck. Among regulars the model's rank correlation with actual points is only 0.31 to 0.40, against 0.16 to 0.28 for the averages over 10 to 38 matches.
- Six gameweeks ahead, the model's eleven does about as well as the last 38 matches average in 2026-27. That is only 11 gameweeks.
- Injury status is missing for most of 2025-26 and 2026-27 in the history, so the test there ran largely without it. `predict.py` does have it.
- Fixtures several gameweeks ahead use the final schedule. Postponements and double gameweeks were not all known at the time. This holds for the baselines too.
- Defensive contribution counts from 2016-17 to 2018-19 come from another provider. They carry the model only in the first gameweeks of 2025-26.
