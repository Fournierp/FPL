# Player history

Training data for the points model, built by `processing/player_history.py`.

- `gameweeks/<season>.csv.gz`: one row per player and gameweek. A double gameweek is one row, with the stats of both matches summed.
- `fixtures/<season>.csv.gz`: one row per player and match, with the opponent and venue.
- `coverage.csv`: players, forecasts and match rates for every gameweek.
- `name_matches.csv`: how each FBref and Understat name was tied to an FPL player.
- `official/`: gameweeks taken from the FPL site because the archive did not have them yet.

Rebuild from the repository root. `--update` fetches the latest archive, and `--live` adds this season's finished gameweeks from the FPL site:

```bash
uv run --locked python processing/player_history.py --update --live
```

The script clones two archives, which git ignores:

- [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) into `data/fpl_official/vaastav/archive`, for the results and the older injury news
- [Randdalf/fplcache](https://github.com/Randdalf/fplcache) into `data/fpl_official/fplcache`, for FPL's player list as it stood before each deadline. It has saved four copies a day since April 2021.

These files were built from commits `7ca01d38` and `12f0db1e`, plus gameweeks 11 to 16 of 2026-27 from the FPL site.

## What was known when

| Prefix | Meaning |
| --- | --- |
| `pre_` | Known at the deadline. Safe to use as a feature for that gameweek. |
| `post_` | Known only after the match. `post_points` is the target. Lag the others before using them. |

Columns without a prefix identify the player, club and match. `player_code` stays the same across seasons; `element` changes every season.

`pre_price`, `pre_selected` and the transfer counts are the values at the deadline. `pre_ep_next`, `pre_form`, `pre_points_per_game`, `pre_status`, `pre_chance_of_playing`, `pre_penalties_order`, `pre_news` and `pre_news_added` come from the last copy of FPL's player list saved before the deadline. `pre_snapshot_hours` says how long before the deadline that was: about four hours since April 2021, and often two or three days before that. fplcache's copy is used where there is one from the last two days, if FPL showed that gameweek as the next one. Otherwise it is the last one in vaastav's archive, if its season totals equal the points scored up to the previous gameweek. An empty `pre_chance_of_playing` means FPL had flagged nothing. `pre_news` is FPL's own text, such as "Knee injury - Expected back 18 Jan", and `pre_news_added` the day it was added.

`post_ep_scraped_after` is the archive's `xP`. It was collected after the matches and is not a forecast: for players who featured, it correlates with points at 0.62, against 0.27 for `pre_ep_next`. Do not use it as a feature or a baseline.

## Coverage

| Season | Gameweeks | With `pre_ep_next` | Expected goals from |
| --- | --- | --- | --- |
| 2016-17 | 38 | 0 | Understat |
| 2017-18 | 38 | 1 | FBref, Understat |
| 2018-19 | 38 | 37 | FBref, Understat |
| 2019-20 | 38 | 34 | FBref, Understat |
| 2020-21 | 38 | 37 | FBref, Understat |
| 2021-22 | 38 | 38 | FBref, Understat to 7 November |
| 2022-23 | 37 | 37 | FPL |
| 2023-24 | 38 | 38 | FPL |
| 2024-25 | 38 | 38 | FPL |
| 2025-26 | 38 | 38 | FPL |
| 2026-27 | 16 | 16 | FPL |

## Things to know

- Read the files with `pd.read_csv(path, low_memory=False)`.
- A player has no row in a gameweek in which their club did not play.
- 2022-23 has no gameweek 7: every match was postponed.
- `post_xg`, `post_xa`, `post_xgc` and `post_starts` are zero for everyone before gameweek 16 of 2022-23, when FPL began publishing them. Treat those zeros as missing.
- In 2019-20 the archive numbers the last nine gameweeks 39 to 47. They are 30 to 38 here.
- Defensive contribution points started in 2025-26, so points before and after are not on the same scale. The columns behind them are empty in earlier seasons.
- Assistant managers (2024-25) are left out.
- FBref shot counts leave out some penalties. Its expected goals include them.
- Understat lists only players with a shot or a key pass. The others get zero when every name on their side was matched.
