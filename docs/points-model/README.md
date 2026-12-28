# How the points model works

It predicts every player's FPL points for the next six gameweeks: first how long they play, then what they score in that time.

[index.html](index.html) is the same page with an example to play with. Download it and open it in a browser. The code and full results are in [modeling/players](../../modeling/players/README.md).

## Architecture

Gradient boosted tree models answer three questions, combined into one number.

```mermaid
flowchart TD
    A["Known before the deadline<br/>Past minutes and points, price, ownership, injury status, team ratings"]
    A --> B["Minutes<br/>Chance of 0, 1 to 59 and 60+ minutes"]
    A --> C["Points<br/>Points if short, points if long"]
    A --> D["Defensive bonus<br/>Chance if short, chance if long"]
    B --> E["Expected points"]
    C --> E
    D --> E
```

> Expected points = chance of short × points if short + chance of long × points if long

- The defensive bonus is separate because it only exists since 2025-26. That keeps older seasons usable for the rest.
- Team ratings come from past scores, with recent matches weighing more.
- The next gameweek has its own minutes model with the same settings, because injury news says much more about it than about later ones. Players FPL lists at 0% get at most a 4% chance of playing it.

| Setting | Minutes | Points | Defensive bonus |
| --- | ---: | ---: | ---: |
| Features | 31 | 36 | 8 |
| Rounds of trees | 150 | 120 | 80 |
| Learning rate | 0.06 | 0.04 | 0.05 |
| Leaves per tree | 15 | 15 | 15 |
| Matches per leaf | 200+ | 300+ | 200+ |
| L2 penalty | 10 | 50 | 50 |

## Example

Haaland (Man City, FWD, £15.8m) at home to Hull City in 2026-27 GW16. The team ratings expected 1.85 goals for and 0.96 against.

| Minutes | Chance | Points if so | Contribution |
| --- | ---: | ---: | ---: |
| None | 2% | 0.00 | 0.00 |
| 1 to 59 | 2% | 2.38 | 0.06 |
| 60 or more | 96% | 6.59 | 6.32 |
| **Expected points** |  |  | **6.38** |

"Points if so" includes the 2 points for the defensive bonus times its chance. Haaland played 90 minutes and scored 13.

## Features

56 features, all known before the deadline. No FPL forecast, betting odds or line-ups. Rates are per 90 minutes and favour recent gameweeks. Players with few minutes are pulled towards the average of their position.

| Group | Features | Used by |
| --- | --- | --- |
| Recent minutes | Last four gameweeks, share of minutes and starts, time since last appearance, new club or season | Minutes, points |
| Injury status | FPL’s chance of playing | Minutes |
| Ownership and transfers | Share of managers, rank in the team, net transfers | Minutes, points |
| Match and opponent | Venue, goals expected for and against, clean sheet chance, double gameweek | Minutes, points, defensive bonus |
| Points and bonus | Points, bonus, bonus system score, ICT index | Points |
| Price | Price, compared with position and teammates | Minutes, points, defensive bonus |
| Goals and assists | Actual and expected | Points |
| Saves, cards, defending | Saves, yellow cards, defensive actions | Points, defensive bonus |
| Penalties | Place in the penalty order | Points |
| Context | Position, gameweek, gameweeks ahead | Minutes, points, defensive bonus |

How much the error grows without each group (2024-25):

| Group | Error |
| --- | ---: |
| Recent minutes | +17.6% |
| Injury status | +10.4% |
| Ownership and transfers | +2.2% |
| Match and opponent | +1.6% |
| Price | +1.1% |
| Points and bonus rates | +0.8% |
| Goal and assist rates | +0.4% |
| Position | +0.2% |
| Saves, cards and defending rates | +0.1% |
| Gameweek and distance | +0.1% |
| Penalty order | +0.1% |

## Training matches

Every Premier League match from 2017-18 to 2026-27 GW16, with all listed players: 3,580 matches and 240,466 players in a match, of which 103,143 with minutes played. Each is used three times: as seen 1, 3 and 6 gameweeks before.

| Season | Matches | Weight | Expected goals | Injury status | Defensive actions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2016-17 | 380 | Averages only | Understat | None | Yes |
| 2017-18 | 380 | 56% | Understat | 3% | Yes |
| 2018-19 | 380 | 60% | Understat | 96% | Yes |
| 2019-20 | 380 | 64% | Understat | 94% | None |
| 2020-21 | 380 | 69% | FotMob | 93% | None |
| 2021-22 | 380 | 74% | FotMob | 99% | None |
| 2022-23 | 380 | 79% | FotMob | 93% | None |
| 2023-24 | 380 | 85% | FotMob | 96% | None |
| 2024-25 | 380 | 91% | FotMob | 90% | None |
| 2025-26 | 380 | 97% | FotMob | 27% | Yes |
| 2026-27 | 160 | 100% | FotMob | 11% | Yes |

Weight compares a match at the end of that season with the latest one. Injury status is the share of the season for which we have it.

## Testing

Each gameweek is predicted using only earlier matches. Typical miss (RMSE) for regular starters, in points:

| Method | 2024-25 | 2025-26 | 2026-27, to GW16 |
| --- | ---: | ---: | ---: |
| Our model | 3.01 | 3.06 | 3.11 |
| Best simple average | 3.16 | 3.25 | 3.31 |

## Limits

- **Injury news** is mostly missing from the last two seasons of training data.
- **Line-ups and rotation** are not known to it.
- **It gives an average**, not the chance of a big score.
- **New signings** start as an average player of their position.
