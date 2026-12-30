# Player points model

Predicts the FPL points of every player for the next one to eight gameweeks, from [data/player_history](../../data/player_history/README.md).

Run the commands below from the root of the repository, with `uv run --locked` in front of `python`.

```bash
python modeling/players/predict.py        # next eight gameweeks, needs the FPL site
python modeling/players/optimizer_export.py  # the same, for the FPL-Optimization app
python modeling/players/backtest.py       # test on past seasons, about 10 minutes
python modeling/players/test_features.py  # check that nothing leaks from the future, and the injury news and bans
python modeling/players/test_points_model.py  # check the scoring rules and the chances
python modeling/players/test_optimizer_export.py  # check the prices, names and columns the app reads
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
- `xMins` is the expected minutes per match, as the minutes model predicts them.
- Players who share a name get their club added, such as `Palmer (CHE)`.
- The file covers eight gameweeks, or fewer near the end of the season, so the app's Horizon slider goes up to 8. It starts at 5.
- `<gw>_Pts` and `<gw>_xMins` repeat the values by gameweek, which the app's free hit plans read.

## How it works

1. **Minutes.** The exact minutes expected, and the chances of no minutes, 1 to 59, or 60 or more, which FPL's rules depend on. The next gameweek has its own models, since injury news says much more about it than about later ones. Players FPL lists at 0% get at most a 4% chance of playing it, which is how often such regular starters did play when the news was under two days old. Later gameweeks count from the return date FPL expects.
2. **Events per 90 minutes.** Goals, assists, saves, bonus and cards each have their own Poisson model. Goals and assists scale with the goals expected of the team, and learn from a mix of 40% actual and 60% expected goals or assists.
3. **Clean sheets are predicted for the club.** Its chance is that of no goal when the team ratings expect `opponent_xg` goals (`p_team_clean_sheet`), the same for all team mates. A player's own chance (`p_clean_sheet`) also needs 60 minutes, and only counts the minutes they are on. Goals conceded work the same way.
4. **Chances.** Rates times minutes give the chance of a goal, an assist and three saves or more. The chance of the defensive contribution points has its own model, since those began in 2025-26.
5. **Points.** FPL's rules applied to all of these. No model predicts points directly.

The minutes and event models are gradient boosted trees from scikit-learn. A double gameweek adds up its two matches.

The features are recent minutes, the recent minutes of rivals for the same position, rates per 90 over two or three time spans, injuries and bans, penalty order, and expected goals for both teams. Those come from attack and defence ratings refitted before each gameweek on past goals (30%) and expected goals (70%) (`features.team_ratings`).

**Injuries and bans** (`features.ABSENCE_FEATURES`) come from what FPL shows about each player, which `predict.py` reads live:

- the chance of playing, what the news is about, and how many days ago it was added
- the days between the expected return, such as "Expected back 18 Jan" or "Suspended until 3 Dec", and the match
- bans worked out from cards: 5 yellows by the club's 19th match, 10 by the 32nd, or a red card. The length of a red card ban is a guess of two matches, since the data does not say.
- the share of minutes played when fit, so that a long injury does not look like a lost place

**Price, ownership and transfers are not used.** FPL's transfer counts run up to the deadline itself, so they hold news of the last hours. That made the backtest look better than predictions made earlier could be: with the counts of the previous deadline instead, most of the gain was gone. Price added nothing measurable.

`predict.py` saves the points in `GW<next>.csv` and the expected minutes, events and chances in `GW<next>_events.csv`, and each club's clean sheet chances in `GW<next>_clean_sheets.csv`.

FPL's own forecast is not used, neither as a feature nor as a baseline.

[docs/points-model](../../docs/points-model/README.md) explains the model, its features and its training matches. Open its `index.html` in a browser for an example to play with.

[docs/fpl-review](../../docs/fpl-review/README.md) compares the model with FPL Review's past predictions, in scores only. To compute them again, with a copy of the FPL-Scraper-secret repository, which holds those predictions:

```bash
python modeling/players/fpl_review.py ../FPL-Scraper-secret
```

The scores go to `data/predictions/players/fpl_review/`. The predictions themselves are not committed.

## Results

Settings were chosen on 2022-23 and 2023-24. The model was then tested on the three later seasons, refitted every six gameweeks on earlier matches only.

Typical error in points per player and gameweek (RMSE, lower is better), next gameweek. *Regulars* averaged 60 minutes or more over their club's last five matches, which is known at the deadline.

| | 2024-25 all | regulars | 2025-26 all | regulars | 2026-27 to GW16 all | regulars |
| --- | --- | --- | --- | --- | --- | --- |
| **Model** | 1.87 | 2.98 | 1.88 | 3.02 | 2.04 | 3.08 |
| Average, last 38 matches | 2.06 | 3.16 | 2.10 | 3.28 | 2.30 | 3.35 |
| Average, last 20 | 2.05 | 3.18 | 2.08 | 3.25 | 2.27 | 3.31 |
| Average, last 10 | 2.05 | 3.24 | 2.09 | 3.30 | 2.25 | 3.34 |
| Average, last 5 | 2.09 | 3.36 | 2.13 | 3.43 | 2.28 | 3.43 |
| Average, last 3 | 2.17 | 3.52 | 2.19 | 3.59 | 2.36 | 3.59 |
| Last match | 2.59 | 4.26 | 2.61 | 4.38 | 2.78 | 4.34 |
| Average, last 10 played | 2.43 | 3.25 | 2.47 | 3.31 | 2.59 | 3.35 |
| Position average | 2.34 | 3.64 | 2.38 | 3.74 | 2.52 | 3.82 |
| Random past result | 3.42 | 4.39 | 3.45 | 4.46 | 3.55 | 4.54 |
| Random, same position | 3.39 | 4.40 | 3.40 | 4.45 | 3.53 | 4.54 |

The model's error is lower than every baseline's in each season, for all players and for regulars, and the 95% intervals over gameweeks exclude zero (`improvement.csv`).

Typical error by gameweeks ahead, over the three seasons, against the best of the averages over 5 to 38 matches:

| Gameweeks ahead | Model, all | Best average | Model, regulars | Best average |
| --- | --- | --- | --- | --- |
| 1 | 1.90 | 2.10 | 3.02 | 3.23 |
| 2 | 1.97 | 2.11 | 3.05 | 3.21 |
| 3 | 1.99 | 2.12 | 3.04 | 3.19 |
| 4 | 2.02 | 2.13 | 3.06 | 3.20 |
| 5 | 2.04 | 2.14 | 3.06 | 3.20 |
| 6 | 2.05 | 2.15 | 3.07 | 3.20 |
| 7 | 2.06 | 2.15 | 3.07 | 3.20 |
| 8 | 2.06 | 2.16 | 3.06 | 3.19 |

The model trains on matches as seen 1, 3 and 6 gameweeks before. Adding 8, or using it instead of 6, changed the error by less than 0.1% on 2022-23 and 2023-24.

The return dates, kinds of news, bans and minutes when fit lower the error in every group. Without them, and with only FPL's chance of playing, it grows by (change in RMSE over the three seasons, with 95% intervals over gameweeks):

| Gameweeks ahead | All players | Regulars |
| --- | --- | --- |
| 1 | +0.26% (+0.19% to +0.34%) | +0.10% (+0.04% to +0.17%) |
| 3 | +0.62% (+0.52% to +0.73%) | +0.38% (+0.28% to +0.49%) |
| 6 | +0.49% (+0.40% to +0.59%) | +0.25% (+0.16% to +0.35%) |

Average points per gameweek of the 4-4-2 each method would pick, with no budget and no captain:

| | 2024-25 | 2025-26 | 2026-27 to GW16 |
| --- | --- | --- | --- |
| **Model** | 64.0 | 55.4 | 56.2 |
| Average, last 38 matches | 51.1 | 43.6 | 46.9 |
| Average, last 20 | 49.7 | 47.1 | 48.8 |
| Average, last 10 | 49.3 | 42.2 | 48.6 |
| Average, last 5 | 50.0 | 43.0 | 44.9 |
| Random past result | 13.9 | 13.2 | 12.9 |

Six gameweeks ahead:

| | 2024-25 | 2025-26 | 2026-27 to GW16 |
| --- | --- | --- | --- |
| **Model** | 53.4 | 49.2 | 41.0 |
| Average, last 38 matches | 48.6 | 40.3 | 41.4 |
| Average, last 20 | 45.5 | 42.4 | 40.3 |
| Average, last 10 | 45.4 | 41.6 | 35.7 |
| Average, last 5 | 43.9 | 39.6 | 34.4 |
| Random past result | 15.8 | 14.4 | 17.0 |

Eight gameweeks ahead:

| | 2024-25 | 2025-26 | 2026-27 to GW16 |
| --- | --- | --- | --- |
| **Model** | 51.2 | 49.6 | 42.2 |
| Average, last 38 matches | 47.9 | 39.5 | 43.0 |
| Average, last 20 | 45.3 | 43.0 | 42.4 |
| Average, last 10 | 44.5 | 43.1 | 42.4 |
| Average, last 5 | 46.7 | 39.1 | 41.4 |
| Random past result | 12.8 | 14.4 | 16.0 |

In 2026-27 the model's 4-4-2 no longer beats the best average from six gameweeks ahead, with only 9 to 11 gameweeks to compare.

How good the chances are, for regulars in the next gameweek. The Brier score is the average squared gap between the chance and what happened (lower is better), over the three seasons:

| | Predicted | Happened | Model | Player's last 20 | Position average |
| --- | --- | --- | --- | --- | --- |
| Clean sheet, club | 25.0% | 24.8% | 0.178 | 0.192 | 0.186 |
| Clean sheet, GK and DEF | 20.9% | 21.1% | 0.157 | 0.171 | 0.166 |
| Goal | 9.4% | 9.5% | 0.076 | 0.082 | 0.081 |
| Assist | 8.9% | 8.8% | 0.077 | 0.083 | 0.079 |
| 3+ saves (GK) | 51.1% | 48.1% | 0.233 | 0.271 | 0.250 |
| 60+ minutes | 78.4% | 78.5% | 0.121 | 0.186 | 0.167 |

The first row has one entry per club and match, and compares with the club's last 20 matches and the average club. On 2018-19 to 2021-22, where we have average bookmaker odds, the club chances scored 0.187 against 0.186 for chances worked out from the odds, and 0.201 for the average.

The typical error of the expected minutes is 25 minutes, against 33 for the average of the player's last 20 matches.

The full tables are in `data/predictions/players/backtest/`: `metrics.csv` (by season, horizon, position and method), `events.csv` (minutes and chances), `improvement.csv` and `best_eleven.csv`.

## Limits

- Single matches are mostly luck. Among regulars the model's rank correlation with actual points is only 0.34 to 0.43, against 0.16 to 0.28 for the averages over 10 to 38 matches.
- The injury news in the history was saved about four hours before each deadline since April 2021, and often days before it in earlier seasons. Run `predict.py` close to the deadline to have news as fresh as in the tests.
- Team news given after that, such as leaked line-ups, is not known to the model.
- Fixtures several gameweeks ahead use the final schedule. Postponements and double gameweeks were not all known at the time. This holds for the baselines too.
- Defensive contribution counts from 2016-17 to 2018-19 come from another provider. They carry the model only in the first gameweeks of 2025-26.
