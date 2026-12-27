"""Predict the points of every player for the next gameweeks.

Reads the players, prices and fixtures of today from the FPL site and writes
data/predictions/players/<season>/GW<next>.csv.

Usage: python modeling/players/predict.py [--horizon 6]
"""
import argparse
import os

import pandas as pd
import requests

import features
from points_model import TRAIN_HORIZONS, PointsModel, per_gameweek

API = 'https://fantasy.premierleague.com/api'
OUTPUT = 'data/predictions/players'
FIRST_SEASON = '2017-18'
POSITIONS = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}


def get(endpoint):
    """ Read one page of the FPL API """
    response = requests.get(f'{API}/{endpoint}/', timeout=30)
    response.raise_for_status()
    return response.json()


def upcoming(static, fixtures, season, next_gw, horizon):
    """ One row per player and fixture in the coming gameweeks

    Args:
        static (dict): The API's bootstrap-static page
        fixtures (list): The API's fixtures page
        season (str): Current season
        next_gw (int): Gameweek of the next deadline
        horizon (int): Number of gameweeks

    Returns:
        (pd.DataFrame): Same columns as the player history, without results
    """
    teams = pd.DataFrame(static['teams']).set_index('id')
    games = pd.DataFrame(fixtures)
    games = games[games['event'].between(next_gw, next_gw + horizon - 1)]
    sides = pd.concat([
        games.assign(team_id=games['team_h'], other=games['team_a'],
                     was_home=True),
        games.assign(team_id=games['team_a'], other=games['team_h'],
                     was_home=False)])
    sides = pd.DataFrame({
        'season': season, 'gw': sides['event'].astype(int),
        'fixture': sides['id'], 'kickoff_time': sides['kickoff_time'],
        'team_id': sides['team_id'],
        'team': sides['team_id'].map(teams['name']),
        'team_code': sides['team_id'].map(teams['code']),
        'opponent': sides['other'].map(teams['name']),
        'opponent_code': sides['other'].map(teams['code']),
        'was_home': sides['was_home']})

    players = pd.DataFrame(static['elements'])
    players = players[players['element_type'].isin(POSITIONS)]
    # Players who left stay listed with status 'u'
    players = players[players['status'] != 'u']
    players = pd.DataFrame({
        'player_code': players['code'], 'element': players['id'],
        'name': players['first_name'] + ' ' + players['second_name'],
        'web_name': players['web_name'],
        'position': players['element_type'].map(POSITIONS),
        'team_id': players['team'], 'pre_price': players['now_cost'] / 10,
        'pre_selected': (
            players['selected_by_percent'].astype(float) / 100 *
            static['total_players']),
        'pre_transfers_in': players['transfers_in_event'],
        'pre_transfers_out': players['transfers_out_event'],
        'pre_status': players['status'],
        'pre_chance_of_playing': pd.to_numeric(
            players['chance_of_playing_next_round']),
        'pre_penalties_order': pd.to_numeric(players['penalties_order'])})
    return players.merge(sides, on='team_id').drop(columns='team_id')


def predict(history, rows):
    """ Fit on all finished matches and predict `rows`

    Args:
        history (pd.DataFrame): Output of `features.load_fixtures`
        rows (pd.DataFrame): Output of `upcoming`

    Returns:
        (pd.DataFrame): One row per player and gameweek. x_points is the sum
            over the gameweek's matches, x_minutes the minutes per match
    """
    rows = features.prepare(rows.reindex(columns=history.columns))
    everything = pd.concat([history, rows], ignore_index=True)
    states = features.player_states(history)
    deadlines = features.deadline_features(everything)
    ratings = features.team_ratings(everything)
    tables = (states, deadlines, ratings)

    train = features.build(
        history[history['season'] >= FIRST_SEASON], *tables,
        horizons=TRAIN_HORIZONS)
    first = rows['t'].min()
    ahead = range(1, rows['t'].max() - first + 2)
    test = features.build(rows, *tables, horizons=ahead)
    test = test[test['asof'] == first]

    test = test.join(PointsModel().fit(train).predict(test))
    test['x_minutes'] = expected_minutes(train, test)
    test['matches'] = 1
    table = per_gameweek(test, columns=('x_points', 'x_minutes', 'matches'))
    table['x_minutes'] /= table['matches']
    return table


def expected_minutes(train, test):
    """ Minutes per match: the chances of 1 to 59 and of 60 or more, times
    the average minutes of players of that position in each case """
    typical = (
        train.groupby(['position', 'minutes_class'])['post_minutes'].mean())
    short, full = (
        test['position'].map(typical.xs(c, level='minutes_class'))
        for c in (1, 2))
    return (test['p_play'] - test['p_60']) * short + test['p_60'] * full


def predict_next(horizon):
    """ Predict the coming gameweeks from today's FPL site

    Args:
        horizon (int): Number of gameweeks

    Returns:
        (tuple): Output of `predict`, the API's bootstrap-static page, the
            season and the gameweek of the next deadline
    """
    static, fixtures = get('bootstrap-static'), get('fixtures')
    next_gw = next(e['id'] for e in static['events'] if e['is_next'])
    year = int(static['events'][0]['deadline_time'][:4])
    season = f'{year}-{(year + 1) % 100}'

    history = features.load_fixtures()
    last_gw = history.loc[history['season'] == season, 'gw'].max()
    if not last_gw == next_gw - 1:
        print(f'Warning: the history stops at GW{last_gw} and the next '
              f'deadline is GW{next_gw}. Run processing/player_history.py '
              '--live once the gameweeks in between are finished.')

    predictions = predict(
        history, upcoming(static, fixtures, season, next_gw, horizon))
    return predictions, static, season, next_gw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizon', type=int, default=6,
                        help='gameweeks to predict (tested up to 6)')
    args = parser.parse_args()

    predictions, static, season, next_gw = predict_next(args.horizon)
    names = ['player_code', 'element', 'web_name', 'position', 'team']
    table = predictions.pivot(
        index=names, columns='gw', values='x_points')
    table.columns = [f'GW{gw}' for gw in table.columns]
    # A club without a match in a gameweek scores nothing
    table = table.fillna(0).round(2)
    table['total'] = table.sum(axis=1).round(2)
    prices = {e['code']: e['now_cost'] / 10 for e in static['elements']}
    table = table.reset_index()
    table.insert(5, 'price', table['player_code'].map(prices))
    table = table.sort_values('total', ascending=False)

    os.makedirs(f'{OUTPUT}/{season}', exist_ok=True)
    path = f'{OUTPUT}/{season}/GW{next_gw}.csv'
    table.to_csv(path, index=False)
    print(table.head(20).to_string(index=False))
    print(f'Saved {len(table)} players to {path}')


if __name__ == '__main__':
    main()
