# Our model vs FPL Review

**FPL Review is slightly better.** Its typical miss is about 1.6% smaller for the next gameweek, and from four gameweeks ahead the two are too close to call.

FPL Review means its past Massive Data predictions, from 2021-22 GW24 to 2022-23 GW38. This page holds scores only: the predictions themselves are not in this repository. [index.html](index.html) is the same comparison as a web page.

## Result

Next gameweek, over the same 52 gameweeks:

| Measure | Our model | FPL Review | Last 20 matches average |
| --- | ---: | ---: | ---: |
| Typical miss (RMSE), in points. Lower is better | 3.13 | 3.08 | 3.31 |
| Average miss (MAE), in points. Lower is better | 2.26 | 2.23 | 2.41 |
| Right order of players (rank correlation). 1 is perfect | 0.39 | 0.43 | 0.26 |
| Points from its best 4-4-2. Higher is better | 65.3 | 69.4 | 59.6 |

FPL Review leads on all four, though on the 4-4-2 only just beyond what luck could explain (95% interval of the difference -8.1 to -0.3 points). The 4-4-2 picks from everyone, with no budget. The other rows cover regular starters: 60 minutes or more on average over the last five matches.

## Where the gap is

How much bigger our typical miss is than FPL Review's. Regular starters and the next gameweek, unless the row says otherwise.

![How much bigger our typical miss is than FPL Review's, for each group in the table below](gap.svg)

<details>
<summary>The figures behind the chart</summary>

| Group |  | Our miss | Their miss | Gap | 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Weeks ahead | Next gameweek | 3.13 | 3.08 | +1.6% | +1.0% to +2.2% |
| Weeks ahead | 2 gameweeks ahead | 3.04 | 3.01 | +1.0% | +0.5% to +1.6% |
| Weeks ahead | 3 gameweeks ahead | 3.01 | 2.99 | +0.6% | +0.1% to +1.1% |
| Weeks ahead | 4 gameweeks ahead | 3.01 | 3.00 | +0.5% | -0.1% to +1.0% |
| Weeks ahead | 5 gameweeks ahead | 3.01 | 3.01 | +0.3% | -0.4% to +0.9% |
| Weeks ahead | 6 gameweeks ahead | 3.01 | 3.01 | +0.1% | -0.8% to +0.8% |
| Position | Goalkeepers | 3.02 | 3.00 | +0.6% | -0.7% to +2.0% |
| Position | Defenders | 3.03 | 2.99 | +1.5% | +0.5% to +2.4% |
| Position | Midfielders | 3.15 | 3.10 | +1.6% | +0.7% to +2.7% |
| Position | Forwards | 3.55 | 3.47 | +2.5% | +0.7% to +4.3% |
| Price | Up to £5.0m | 2.81 | 2.78 | +1.1% | +0.4% to +1.8% |
| Price | £5.1m to £8.0m | 3.28 | 3.23 | +1.6% | +0.7% to +2.5% |
| Price | Over £8.0m | 4.75 | 4.60 | +3.2% | +1.5% to +4.9% |
| Season | 2021-22, from GW24 | 3.39 | 3.35 | +1.3% | +0.1% to +2.5% |
| Season | 2022-23 | 3.03 | 2.98 | +1.7% | +1.0% to +2.4% |
| Players | Regular starters | 3.13 | 3.08 | +1.6% | +1.0% to +2.2% |
| Players | Everyone listed | 2.06 | 2.02 | +2.0% | +1.3% to +2.7% |
| Players | Only those who played | 3.02 | 2.98 | +1.3% | +0.7% to +1.9% |

"Only those who played" uses hindsight, since nobody knows at the deadline who will play.

</details>

## Why

**FPL Review is better at spotting who won't play.** Those players are 10% of predictions but 50% of the gap in squared error. Average points, by minutes played:

| Minutes | Our model | FPL Review | Scored |
| --- | ---: | ---: | ---: |
| Did not play | 2.07 | 1.63 | 0.00 |
| 1 to 59 | 2.82 | 2.82 | 1.21 |
| 60 or more | 3.29 | 3.42 | 3.85 |

## Limits

- **FPL Review may have had later news.** Commit dates prove only 3 of its 52 gameweeks were saved before the deadline. That is too few to compare on their own.
- **The data is old.** It stops at 2022-23 GW38, and 2022-23 GW7 is missing.
- **2022-23 may flatter our model.** Some of its settings were chosen on that season.
- **Several gameweeks ahead**, only matches already scheduled at the time count.

Our model learned only from earlier matches, with expected goals and assists from FotMob since 2020-21. See [how the model works](../points-model/README.md).
