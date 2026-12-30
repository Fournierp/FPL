# Our model vs FPL Review

**FPL Review is slightly better.** Its typical miss is about 0.7% smaller for the next gameweek, and from three gameweeks ahead the two are too close to call.

FPL Review means its past Massive Data predictions, from 2021-22 GW24 to 2022-23 GW38. This page holds scores only: the predictions themselves are not in this repository. [index.html](index.html) is the same comparison as a web page.

## Result

Next gameweek, over the same 52 gameweeks:

| Measure | Our model | FPL Review | Last 20 matches average |
| --- | ---: | ---: | ---: |
| Typical miss (RMSE), in points. Lower is better | 3.10 | 3.08 | 3.31 |
| Average miss (MAE), in points. Lower is better | 2.23 | 2.23 | 2.41 |
| Right order of players (rank correlation). 1 is perfect | 0.41 | 0.43 | 0.26 |
| Points from its best 4-4-2. Higher is better | 67.0 | 69.4 | 59.6 |

FPL Review is ahead on the typical miss and on the order of players. The average miss is nearly the same, and the 4-4-2 is too close to call (95% interval of the difference -5.6 to +0.8 points). The 4-4-2 picks from everyone, with no budget. The other rows cover regular starters: 60 minutes or more on average over the last five matches.

## Where the gap is

How much bigger our typical miss is than FPL Review's. Regular starters and the next gameweek, unless the row says otherwise.

![How much bigger our typical miss is than FPL Review's, for each group in the table below](gap.svg)

<details>
<summary>The figures behind the chart</summary>

| Group |  | Our miss | Their miss | Gap | 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Weeks ahead | Next gameweek | 3.10 | 3.08 | +0.7% | +0.3% to +1.2% |
| Weeks ahead | 2 gameweeks ahead | 3.02 | 3.01 | +0.6% | +0.1% to +1.1% |
| Weeks ahead | 3 gameweeks ahead | 3.00 | 2.99 | +0.2% | -0.3% to +0.6% |
| Weeks ahead | 4 gameweeks ahead | 3.00 | 3.00 | +0.2% | -0.4% to +0.7% |
| Weeks ahead | 5 gameweeks ahead | 3.01 | 3.01 | +0.0% | -0.6% to +0.6% |
| Weeks ahead | 6 gameweeks ahead | 3.01 | 3.01 | -0.1% | -1.0% to +0.6% |
| Position | Goalkeepers | 3.01 | 3.00 | +0.4% | -1.0% to +1.7% |
| Position | Defenders | 3.01 | 2.99 | +0.7% | -0.1% to +1.4% |
| Position | Midfielders | 3.12 | 3.10 | +0.7% | -0.1% to +1.4% |
| Position | Forwards | 3.52 | 3.47 | +1.4% | -0.4% to +3.2% |
| Price | Up to £5.0m | 2.79 | 2.78 | +0.4% | -0.2% to +1.0% |
| Price | £5.1m to £8.0m | 3.26 | 3.23 | +0.9% | +0.1% to +1.7% |
| Price | Over £8.0m | 4.67 | 4.60 | +1.4% | -0.3% to +3.3% |
| Season | 2021-22, from GW24 | 3.35 | 3.35 | +0.3% | -0.6% to +1.1% |
| Season | 2022-23 | 3.00 | 2.98 | +1.0% | +0.4% to +1.5% |
| Players | Regular starters | 3.10 | 3.08 | +0.7% | +0.3% to +1.2% |
| Players | Everyone listed | 2.04 | 2.02 | +1.0% | +0.5% to +1.6% |
| Players | Only those who played | 3.01 | 2.98 | +0.8% | +0.4% to +1.3% |

"Only those who played" uses hindsight, since nobody knows at the deadline who will play.

</details>

## Why

**Most of the gap is now in players who last 60 minutes.** They are 80% of predictions and 96% of the gap in squared error: FPL Review expects a little more from them. Players who don't play used to be half of the gap. With fresher injury news, return dates and bans they are 17%. Average points, by minutes played:

| Minutes | Our model | FPL Review | Scored |
| --- | ---: | ---: | ---: |
| Did not play | 1.73 | 1.63 | 0.00 |
| 1 to 59 | 2.82 | 2.82 | 1.21 |
| 60 or more | 3.31 | 3.42 | 3.85 |

## Limits

- **FPL Review may have had later news.** Commit dates prove only 3 of its 52 gameweeks were saved before the deadline. That is too few to compare on their own.
- **The data is old.** It stops at 2022-23 GW38, and 2022-23 GW7 is missing.
- **2022-23 may flatter our model.** Some of its settings were chosen on that season.
- **Several gameweeks ahead**, only matches already scheduled at the time count.

Our model learned only from earlier matches, with expected goals and assists from FotMob since 2020-21. See [how the model works](../points-model/README.md).
