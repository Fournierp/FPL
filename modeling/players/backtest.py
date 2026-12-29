"""Settings were chosen on 2022-23 and 2023-24, so test on other seasons."""
import argparse
import os

import numpy as np
import pandas as pd

import features
from baselines import NAMES, add_baselines, last_average
from points_model import TRAIN_HORIZONS, PointsModel, per_gameweek

OUTPUT = 'data/predictions/players/backtest'
SEASONS = ['2024-25', '2025-26', '2026-27']
FIRST_SEASON = '2017-18'  # The season before only feeds the averages
HORIZONS = (1, 2, 3, 4, 5, 6)
REFIT_EVERY = 6
FORMATION = {'GK': 1, 'DEF': 4, 'MID': 4, 'FWD': 2}
PREDICTORS = ['model'] + NAMES
# What happened, for each expected event or chance the model gives
OUTCOMES = {
    'x_minutes': lambda df: df['post_minutes'],
    'p_60': lambda df: df['post_minutes'] >= 60,
    'p_goal': lambda df: df['post_goals'] > 0,
    'p_assist': lambda df: df['post_assists'] > 0,
    'p_team_clean_sheet': lambda df: df['post_opponent_goals'] == 0,
    'p_clean_sheet': lambda df: df['post_clean_sheets'] > 0,
    'p_3_saves': lambda df: df['post_saves'] > 2}


def backtest(df, season):
    """ Predict every gameweek of a season from each deadline

    Args:
        df (pd.DataFrame): Output of `features.load_fixtures`
        season (str): Season to predict

    Returns:
        (pd.DataFrame): One row per player, gameweek and horizon
    """
    states = features.player_states(df)
    deadlines = features.deadline_features(df, states)
    ratings = features.team_ratings(df)
    tables = (states, deadlines, ratings)
    in_season = df['season'] == season
    train = features.build(
        df[(df['season'] >= FIRST_SEASON) & (df['season'] <= season)],
        *tables, horizons=TRAIN_HORIZONS)
    test = features.build(df[in_season], *tables, horizons=HORIZONS)
    test = add_baselines(test, df)
    for event, happened in OUTCOMES.items():
        history = df.sort_values('kickoff_time')
        history[f'did_{event}'] = happened(history).astype(float)
        test[f'did_{event}'] = happened(test).astype(float)
        test = last_average(
            test, history, 20, f'last_20_{event}', f'did_{event}')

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
    test['matches'] = 1
    events = [f'{prefix}{event}' for event in OUTCOMES
              for prefix in ('', 'did_', 'last_20_')]
    return (
        per_gameweek(test, PREDICTORS + ['points', 'minutes', 'matches',
                                         'p_play'] + events)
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


def evaluate_events(predictions):
    """ Score the expected minutes and chances in weeks with one match

    Brier score for the chances and squared error for the minutes, against
    the average of the club's last 20 matches and that of the position. Only
    regulars count, except for the club's clean sheet: one row per club.
    """
    single = predictions[predictions['matches'] == 1]
    df = single[single['regular']]
    club = 'p_team_clean_sheet'
    clubs = (
        single.groupby(['season', 'horizon', 't', 'team'], as_index=False)
        [[club, f'did_{club}', f'last_20_{club}']].median()
        .assign(position='club'))
    out = []
    for event in OUTCOMES:
        rows = df
        if event == 'p_3_saves':
            rows = df[df['position'] == 'GK']
        elif event in ('p_goal', 'p_assist'):
            rows = df[df['position'] != 'GK']
        elif event == club:
            rows = clubs
        elif event == 'p_clean_sheet':
            rows = df[df['position'].isin(['GK', 'DEF'])]
        for (season, horizon), group in rows.groupby(['season', 'horizon']):
            did = group[f'did_{event}']
            average = did.groupby(group['position']).transform('mean')
            out.append({
                'season': season, 'horizon': horizon, 'event': event,
                'rows': len(group), 'predicted': group[event].mean(),
                'happened': did.mean(),
                'model': ((group[event] - did) ** 2).mean(),
                'last_20': ((group[f'last_20_{event}'] - did) ** 2).mean(),
                'position_average': ((average - did) ** 2).mean()})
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
    parser = argparse.ArgumentParser()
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
    evaluate_events(predictions).round(4).to_csv(
        f'{OUTPUT}/events.csv', index=False)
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
