"""Test the points model on past gameweeks, against simple baselines.

The model is refitted during the season and only ever sees gameweeks from
before the deadline it predicts from. Settings were chosen on 2022-23 and
2023-24, so the seasons tested here played no part in them.

Usage: python modeling/players/backtest.py [--seasons 2024-25 2025-26 2026-27]
"""
import argparse
import os

import numpy as np
import pandas as pd

import features
from baselines import NAMES, add_baselines
from points_model import TRAIN_HORIZONS, PointsModel, per_gameweek

OUTPUT = 'data/predictions/players/backtest'
SEASONS = ['2024-25', '2025-26', '2026-27']
FIRST_SEASON = '2017-18'  # The season before only feeds the averages
HORIZONS = (1, 2, 3, 4, 5, 6)
REFIT_EVERY = 6
FORMATION = {'GK': 1, 'DEF': 4, 'MID': 4, 'FWD': 2}
PREDICTORS = ['model'] + NAMES


def backtest(df, season):
    """ Predict every gameweek of a season from each deadline

    Args:
        df (pd.DataFrame): Output of `features.load_fixtures`
        season (str): Season to predict

    Returns:
        (pd.DataFrame): One row per player, gameweek and horizon
    """
    states = features.player_states(df)
    deadlines = features.deadline_features(df)
    ratings = features.team_ratings(df)
    tables = (states, deadlines, ratings)
    in_season = df['season'] == season
    train = features.build(
        df[(df['season'] >= FIRST_SEASON) & (df['season'] <= season)],
        *tables, horizons=TRAIN_HORIZONS)
    test = features.build(df[in_season], *tables, horizons=HORIZONS)
    test = add_baselines(test, df)

    start = df.loc[in_season, 't'].min()
    refit = start + (test['asof'] - start) // REFIT_EVERY * REFIT_EVERY
    predictions = []
    for t, rows in test.groupby(refit):
        model = PointsModel().fit(train[train['t'] < t])
        predictions.append(model.predict(rows))
    test = test.join(pd.concat(predictions))
    test = test.rename(columns={
        'x_points': 'model', 'post_points': 'points',
        'post_minutes': 'minutes'})
    return (
        per_gameweek(test, PREDICTORS + ['points', 'minutes', 'p_play',
                                         'p_60'])
        .merge(test.groupby(['t', 'horizon', 'player_code'])['regular']
               .first().reset_index()))


def evaluate(predictions):
    """ Score every predictor by season, horizon and group of players """
    groups = {
        'all': predictions['points'].notna(),
        'regulars': predictions['regular'],
        'played': predictions['minutes'] > 0}
    for position in features.POSITIONS:
        groups[f'regulars {position}'] = (
            predictions['regular'] & (predictions['position'] == position))
    out = []
    for group, mask in groups.items():
        for (season, horizon), df in predictions[mask].groupby(
                ['season', 'horizon']):
            for name in PREDICTORS:
                error = df[name] - df['points']
                out.append({
                    'season': season, 'horizon': horizon, 'group': group,
                    'predictor': name, 'rows': len(df),
                    'rmse': np.sqrt((error ** 2).mean()),
                    'mae': error.abs().mean(), 'bias': error.mean(),
                    'rank_correlation': rank_correlation(df, name)})
    return pd.DataFrame(out)


def rank_correlation(df, name):
    """ Spearman correlation within each gameweek, averaged """
    ranks = df.groupby('t')[[name, 'points']].rank()
    ranks['t'] = df['t']
    return (
        ranks.groupby('t')
        .apply(lambda g: g[name].corr(g['points'])
               if g[name].nunique() > 1 else np.nan)
        .mean())


def best_eleven(predictions):
    """ Points of the 4-4-2 with the highest predictions, without a budget """
    out = {}
    for name in PREDICTORS:
        total = 0
        for position, n in FORMATION.items():
            total = total + (
                predictions[predictions['position'] == position]
                .sort_values(name, ascending=False, kind='stable')
                .groupby(['season', 'horizon', 't'])
                .head(n)
                .groupby(['season', 'horizon', 't'])['points'].sum())
        out[name] = total
    return pd.DataFrame(out)


def improvement(predictions, baseline, group, draws=2000, seed=0):
    """ Error removed by the model, with a 95% interval over gameweeks

    Returns:
        (tuple): Share of the baseline's RMSE removed, lower and upper bound
    """
    df = predictions[predictions['horizon'] == 1]
    if group == 'regulars':
        df = df[df['regular']]
    errors = pd.DataFrame({
        't': df['t'], 'n': 1,
        'model': (df['model'] - df['points']) ** 2,
        'baseline': (df[baseline] - df['points']) ** 2}).groupby('t').sum()
    values = errors.to_numpy(float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), (draws, len(values)))
    sums = np.vstack([values.sum(0), values[picks].sum(1)])
    gain = 1 - np.sqrt(sums[:, 1] / sums[:, 2])
    return gain[0], *np.quantile(gain[1:], [0.025, 0.975])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seasons', nargs='*', default=SEASONS,
                        help='leave empty to only score saved predictions')
    args = parser.parse_args()

    os.makedirs(OUTPUT, exist_ok=True)
    df = features.load_fixtures()
    for season in args.seasons:
        backtest(df[df['season'] <= season], season).round(3).to_csv(
            f'{OUTPUT}/{season}.csv.gz', index=False)

    predictions = pd.concat(
        [pd.read_csv(f'{OUTPUT}/{s}.csv.gz') for s in SEASONS
         if os.path.exists(f'{OUTPUT}/{s}.csv.gz')], ignore_index=True)
    evaluate(predictions).round(4).to_csv(
        f'{OUTPUT}/metrics.csv', index=False)
    best_eleven(predictions).reset_index().to_csv(
        f'{OUTPUT}/best_eleven.csv', index=False)

    gains = []
    for season, rows in predictions.groupby('season'):
        for group in ['all', 'regulars']:
            for baseline in NAMES:
                gain, low, high = improvement(rows, baseline, group)
                gains.append((season, group, baseline, gain, low, high))
    pd.DataFrame(gains, columns=[
        'season', 'group', 'baseline', 'rmse_reduction', 'low', 'high']
        ).round(4).to_csv(f'{OUTPUT}/improvement.csv', index=False)


if __name__ == '__main__':
    main()
