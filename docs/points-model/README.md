# How the points model works

It predicts how long every player plays and their chances of a goal, an assist, a clean sheet and saves in the next eight gameweeks. FPL's rules then turn these into points.

[index.html](index.html) is the same page with an example to play with. Download it and open it in a browser. The code and full results are in [modeling/players](../../modeling/players/README.md).

## Architecture

No model predicts points directly. Each one predicts something that happens in a match.

```mermaid
flowchart TD
    A["Known before the deadline<br/>Past minutes, goals, expected goals and other stats, injury news, bans, team mates in the same position, team ratings"]
    A --> B["Minutes<br/>Exact minutes, and the chance of 0, 1 to 59 and 60+"]
    A --> C["Player, per 90 minutes<br/>Goals, assists, saves, bonus, cards"]
    A --> D["Club<br/>One clean sheet chance for the whole club"]
    B --> E["Expected points"]
    C --> E
    D --> E
```

> Expected points = FPL's points for each event × how often it is expected in those minutes

- **Clean sheets** belong to the club, so team mates share the same chance. A player also needs 60 minutes, and only goals while they are on the pitch count.
- **Goals and assists** grow with the goals expected of the club.
- **The next gameweek** has its own minutes models, because that is where injury news matters most.

<details>
<summary>Settings and details</summary>

| Gradient boosted trees | Features | Rounds | Leaves per tree | Matches per leaf | L2 penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Minutes | 37 | 150 | 31 | 400+ | 30 |
| Goals, assists | 24 | 100 | 15 | 300+ | 50 |
| Saves | 2 | 60 | 6 | 150+ | 50 |
| Bonus | 22 | 100 | 15 | 300+ | 50 |
| Cards | 12 | 60 | 8 | 300+ | 50 |
| Defensive bonus | 8 | 80 | 15 | 200+ | 50 |

- The learning rate is 0.05 everywhere. Bonus, cards and the defensive bonus also use whether the player lasts 60 minutes.
- Goals and assists are learned from 40% actual and 60% expected ones, which are less down to luck.
- Team ratings come from past goals (30%) and expected goals (70%), with recent matches weighing more.
- Players FPL lists at 0% get at most a 4% chance of playing the next gameweek.
- The defensive bonus only exists since 2025-26, so it has its own model.

</details>

## Example

Haaland at home to Hull City in 2026-27 GW16. The team ratings expected 1.99 goals for and 0.92 against. The model expected 85 minutes and a 98% chance of playing.

|  | Chance | Points |
| --- | ---: | ---: |
| 60 minutes or more | 95% | 1.93 |
| Goal | 49% | 2.71 |
| Assist | 14% | 0.47 |
| Defensive bonus | 1% | 0.03 |
| Bonus points |  | 0.92 |
| Cards and other |  | -0.10 |
| **Expected points** |  | **5.96** |

The points also count a second goal, or the single point for playing less than 60 minutes. Haaland played 90 minutes and scored 13 points, with 2 goals.

## Features

62 features, all known before the deadline. No FPL forecast, betting odds or line-ups.

Price, ownership and transfers are left out. Transfer counts run up to the deadline itself, so they hold news that an earlier prediction would not have, and price added nothing measurable.

How much the error in points grows when each group is shuffled between players (2024-25):

| Group | Error |
| --- | ---: |
| Recent minutes | +27.4% |
| Injuries and bans | +14.0% |
| Goal and assist rates | +3.1% |
| Match and opponent | +2.8% |
| Points and bonus rates | +0.8% |
| Rivals for the place | +0.3% |
| Position | +0.2% |
| Penalty order | +0.1% |
| Gameweek and distance | 0.0% |
| Saves, cards and defending rates | 0.0% |

<details>
<summary>What is in each group</summary>

| Group | Features | Used for |
| --- | --- | --- |
| Recent minutes | Last four gameweeks, share of minutes and starts, minutes when fit, time since last appearance, new club or season | Minutes, goals and assists, bonus, cards |
| Injuries and bans | FPL's chance of playing, what its news is about and how old it is, the expected return date, and bans worked out from cards | Minutes |
| Rivals for the place | Recent minutes of team mates in the same position, both fit and missing, and the player's rank among them | Minutes |
| Match and opponent | Venue, goals expected for and against, double gameweek | Minutes, goals and assists, saves, bonus, cards, defensive bonus |
| Points and bonus | Points, bonus, bonus system score, ICT index | Goals and assists, bonus |
| Goals and assists | Actual and expected | Goals and assists, bonus |
| Saves | Saves, alone and times the goals expected against | Saves, bonus |
| Cards | Yellow cards | Cards |
| Defending | Tackles, clearances, blocks, interceptions, recoveries | Cards, defensive bonus |
| Penalties | Place in the penalty order | Goals and assists |
| Context | Position, gameweek, gameweeks ahead | Minutes, goals and assists, bonus, cards, defensive bonus |

Rates are per 90 minutes and favour recent gameweeks. Players with few minutes are pulled towards the average of their position.

</details>

## Training matches

Every Premier League match from 2017-18 to 2026-27 GW16, with all listed players: 3,580 matches and 240,466 players in a match, of which 103,143 with minutes played. Each is used three times: as seen 1, 3 and 6 gameweeks before.

| Season | Matches | Weight | Expected goals | Injury status | Defensive actions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2016-17 | 380 | Averages only | Understat | None | Yes |
| 2017-18 | 380 | 56% | Understat | 3% | Yes |
| 2018-19 | 380 | 60% | Understat | 97% | Yes |
| 2019-20 | 380 | 64% | Understat | 94% | None |
| 2020-21 | 380 | 69% | FotMob | 95% | None |
| 2021-22 | 380 | 74% | FotMob | 99% | None |
| 2022-23 | 380 | 79% | FotMob | 99% | None |
| 2023-24 | 380 | 85% | FotMob | 99% | None |
| 2024-25 | 380 | 91% | FotMob | 100% | None |
| 2025-26 | 380 | 97% | FotMob | 100% | Yes |
| 2026-27 | 160 | 100% | FotMob | 100% | Yes |

Weight compares a match at the end of that season with the latest one. Injury status is the share of the season for which we have it. Since April 2021 it was saved about four hours before each deadline.

## Testing

Settings were chosen on 2022-23 and 2023-24. The three seasons below were kept apart, and each gameweek is predicted using only earlier matches.

Typical miss (RMSE) for regular starters in the next gameweek, in points. Lower is better:

| Method | 2024-25 | 2025-26 | 2026-27, to GW16 |
| --- | ---: | ---: | ---: |
| Our model | 2.98 | 3.02 | 3.08 |
| Best simple average | 3.16 | 3.25 | 3.31 |

Average chances over the same three seasons, for regular starters in the next gameweek:

|  | Predicted | Happened |
| --- | ---: | ---: |
| Clean sheet, club | 25.0% | 24.8% |
| Clean sheet, goalkeepers and defenders | 20.9% | 21.1% |
| Goal | 9.4% | 9.5% |
| Assist | 8.9% | 8.8% |
| 3 or more saves, goalkeepers | 51.1% | 48.1% |
| 60 minutes or more | 78.4% | 78.5% |

Expected minutes miss by 25 (RMSE), against 33 for a player's average over the last 20 matches. Club clean sheet chances are nearly as good as the bookmakers', with a Brier score of 0.187 against 0.186 from 2018-19 to 2021-22.

See also [how it compares with FPL Review](../fpl-review/README.md).

## Limits

- **Injury news** from before April 2021 is often days old. In 2017-18 it is almost all missing.
- **Line-ups and rotation** are not known to it.
- **Saves** come out a little high: 3 or more are predicted 51% of the time and happen 48%.
- **Points are an average.** It gives the chance of a goal, not of a 10-point score.
- **New signings** start as an average player of their position.
