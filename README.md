# Fantasy-Premier-League

## Introduction

Fantasy Premier League related analytics. In this repository, I conduct data analysis on the numerous facets of football and particularly apply it to the fantasy game.

## Installation

Firstly, ensure that you have pip install. In which case follow these steps using the command line:

```{bash}
curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py
python get-pip.py
```

Then install the required libraries listed in the requirements.txt

```{bash}
pip install -r requirements.txt
```

## Usage Example

### FotMob Expected Goals

Saves every finished Premier League match from [FotMob](https://www.fotmob.com/), with player stats and shots, then writes one row per player and match to `data/fotmob/<year>.csv.gz`. The year is the one in which the season starts. Seasons before 2020-21 have no expected goals.

```{bash}
python3 scraping/fotmob.py 2024 2025
```

- With no year, it collects the current season. Matches already saved are not requested again.
- `player_code` is FPL's own player code, so the rows join to FPL data by player and match date.
- It reads one page every two seconds, about 15 minutes per season, and stops if FotMob refuses a request.
- Check FotMob's [terms](https://www.fotmob.com/tos.txt) before running it. Git ignores the data.

### Fixture Predictions

**Note:** Prior to running this, add the command line argument with *predict* if you want to see the prediction for next gameweek and *backtest* if you want to save evaluate the model on a whole season.

```{bash}
python3 modeling/fixtures/dixon_coles.py
```

### Player History

Builds one row per player and gameweek since 2016-17, to train the points model. See [data/player_history](data/player_history/README.md) for the columns and coverage.

```{bash}
python3 processing/player_history.py
```

### Player Points

Predicts every player's points for the next six gameweeks. See [modeling/players](modeling/players/README.md) for the method and the results.

```{bash}
python3 modeling/players/predict.py
```

To write them for the FPL-Optimization app, with the selling prices of your squad:

```{bash}
python3 modeling/players/optimizer_export.py --team-id 123456 --optimizer ../FPL-Optimization
```

## Features

- Github Actions to scrape:
  - Daily betting odds
  - FiveThirtyEight SPIs before the games
  - FPL ownership data per gameweek
  - FPL Review Predictive data (Deprecated)

- Predictions of match scores


## Release history

* 0.0
  * Data collections of managers season data through the Official Fantasy Premier League API.

* 1.0
  * Github Actions scraper
  * Basic gameweek FPL Team optimization
  * Benchmark match scores predictive models
  * Football analysis metrics

* 2.0
  * Master Thesis code

## Acknowledgements

[FPL](https://fantasy.premierleague.com/) - Official data on player ownership, chips used etc.

[Football-Data.co.uk](https://www.football-data.co.uk/data.php) - Historical Football Results and Betting Odds Data

[FBref](https://fbref.com/en/) - Football Stats and History Statistics, scores and history

[FiveThirtyEight](https://projects.fivethirtyeight.com/soccer-predictions/premier-league/) - Forecasts and Soccer Power Index (SPI) ratings

[FotMob](https://www.fotmob.com/) - Expected goals and assists per match

[FPL Review](https://fplreview.com/) - FPL Predictions

[Logos](https://www.transfermarkt.com/premier-league/transfers/wettbewerb/GB1) - Premier League clubs logos

[Understat](https://understat.com/league/EPL) - Shot Expected goals and locations

[Forecast-Based Optimization Model for Fantasy Premier League](https://ntnuopen.ntnu.no/ntnu-xmlui/handle/11250/2577003) - Linear Optimization model

[sertalpbilal/FPL-Optimization-Tools](https://github.com/sertalpbilal/FPL-Optimization-Tools) - Tutorials and recipes to use optimization for winning Fantasy Premier League

[livefpl.net](https://www.livefpl.net/elite) - Best 1000 Managers of All Time

[vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) - Historical FPL data

## Contribute

To build on this tool, please fork it and make pull requests. Or simply send me some suggestions !

## Authors

* **Paul Fournier** - *Initial work* - [Fournierp](https://github.com/Fournierp)
