"""Compare the points model with FPL Review's past predictions.

Reads the Massive Data predictions (fplreview_mp.csv files) saved by the
FPL-Scraper-secret repository, from 2021-22 GW24 to 2022-23 GW38. Predicts the
same gameweeks with the points model, refitted on earlier matches only, and
scores both on the same players and gameweeks.

The predictions themselves stay out of git, only the scores are saved.

Usage: python modeling/players/fpl_review.py ../FPL-Scraper-secret
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import features
from backtest import FORMATION, OUTPUT as BACKTEST, backtest

OUTPUT = 'data/predictions/players/fpl_review'
SEASONS = ['2021-22', '2022-23']
HORIZONS = range(1, 7)
METHODS = ['model', 'fpl_review', 'blend', 'last_5', 'last_10', 'last_20',
           'last_38']


def load_reviews(path):
    """ Read FPL Review's predictions, one row per player and gameweek

    Args:
        path (str): Folder of the FPL-Scraper-secret repository

    Returns:
        (pd.DataFrame): Predicted points and minutes
    """
    frames = []
    for season in SEASONS:
        for folder in glob.glob(f'{path}/data/{season}/gameweek/*'):
            made = int(os.path.basename(folder))
            file = f'{folder}/fplreview_mp.csv'
            if not os.path.exists(file):
                continue
            df = pd.read_csv(file, encoding='utf-8-sig')
            df = df.rename(columns={'ID': 'element', 'id': 'element',
                                    'player_id': 'element'})
            # One file (2021-22 GW32) lists 85 players twice with different
            # numbers. There is no telling which is right, so leave them out.
            df = df.drop_duplicates('element', keep=False)
            df = df.set_index('element')
            parts = []
            for column, name in [('Pts', 'fpl_review'),
                                 ('xMins', 'review_minutes')]:
                part = df.filter(regex=rf'^\d+_{column}$')
                part.columns = [int(c.split('_')[0]) for c in part]
                parts.append(
                    part.rename_axis(columns='gw').stack().rename(name))
            long = pd.concat(parts, axis=1).reset_index()
            frames.append(long.assign(
                season=season, horizon=long['gw'].astype(int) - made + 1))
    df = pd.concat(frames, ignore_index=True)
    return df.astype({'gw': int, 'element': int})


def predictions(history, season):
    """ Model predictions for a season, kept on disk between runs """
    path = f'{BACKTEST}/{season}.csv.gz'
    if not os.path.exists(path):
        os.makedirs(BACKTEST, exist_ok=True)
        backtest(history[history['season'] <= season], season).round(3).to_csv(
            path, index=False)
    return pd.read_csv(path)


def same_schedule(df):
    """ Drop matches that were not yet scheduled when FPL Review predicted

    Our backtest uses the final fixture list, so several gameweeks ahead it
    knows about postponements and double gameweeks that nobody knew then. That
    alone would make the model look better. Beyond the next gameweek, keep
    clubs with one match for which FPL Review also expected one: their total
    must be close to its total at the deadline.
    """
    team = ['season', 'gw', 'team']
    totals = df.groupby(team + ['horizon'])['fpl_review'].sum().unstack()
    ratio = totals.div(totals[1], axis=0).stack().rename('ratio')
    df = df.join(ratio, on=team + ['horizon'])
    known = (df['n_fixtures'] == 1) & df['ratio'].between(0.65, 1.5)
    return df[(df['horizon'] == 1) | known]


def score(df, draws=1000, seed=0):
    """ Score every method on the same rows

    `gain` is the share of the method's RMSE that the model removes, with a
    95% interval from resampling gameweeks.
    """
    weeks = df['t'].to_numpy()
    _, week = np.unique(weeks, return_inverse=True)
    n = np.bincount(week)
    squared = {
        m: np.bincount(week, (df[m] - df['points']) ** 2) for m in METHODS}
    actual = df.groupby('t')['points'].rank()
    picks = np.random.default_rng(seed).integers(0, len(n), (draws, len(n)))
    rows = []
    for m in METHODS:
        ranks = pd.DataFrame({
            't': weeks, 'a': df.groupby('t')[m].rank(), 'b': actual})
        ratio = np.sqrt(
            squared['model'][picks].sum(1) / squared[m][picks].sum(1))
        rows.append({
            'method': m, 'rows': len(df), 'gameweeks': len(n),
            'rmse': np.sqrt(squared[m].sum() / n.sum()),
            'mae': (df[m] - df['points']).abs().mean(),
            'bias': (df[m] - df['points']).mean(),
            'rank_correlation': (
                ranks.groupby('t')[['a', 'b']].corr()
                .xs('a', level=1)['b'].mean()),
            'gain': 1 - np.sqrt(squared['model'].sum() / squared[m].sum()),
            'low': np.quantile(1 - ratio, 0.025),
            'high': np.quantile(1 - ratio, 0.975)})
    return rows


def best_eleven(df):
    """ Points per gameweek of the 4-4-2 with the highest predictions """
    out = {}
    for m in METHODS:
        out[m] = sum(
            df[df['position'] == position]
            .sort_values(m, ascending=False, kind='stable')
            .groupby('t').head(n).groupby('t')['points'].sum()
            for position, n in FORMATION.items())
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scraper', help='folder of FPL-Scraper-secret')
    args = parser.parse_args()

    history = features.load_fixtures()
    ours = pd.concat([predictions(history, s) for s in SEASONS])
    df = ours.merge(
        load_reviews(args.scraper), on=['season', 'gw', 'horizon', 'element'])
    matches = (
        history.groupby(['season', 'gw', 'element']).size()
        .rename('n_fixtures'))
    df = same_schedule(df.join(matches, on=['season', 'gw', 'element']))
    df['blend'] = (df['model'] + df['fpl_review']) / 2

    os.makedirs(OUTPUT, exist_ok=True)
    metrics, elevens = [], []
    for season in ['all'] + SEASONS:
        for horizon in HORIZONS:
            rows = df[(df['horizon'] == horizon) &
                      ((df['season'] == season) | (season == 'all'))]
            groups = {
                'all': rows, 'regulars': rows[rows['regular']],
                'played': rows[rows['minutes'] > 0]}
            for group, players in groups.items():
                for position in ['all'] + features.POSITIONS:
                    part = players if position == 'all' else players[
                        players['position'] == position]
                    metrics += [
                        {'season': season, 'horizon': horizon,
                         'group': group, 'position': position, **r}
                        for r in score(part)]
            eleven = best_eleven(rows)
            difference = eleven['model'] - eleven['fpl_review']
            picks = np.random.default_rng(0).choice(
                difference.to_numpy(), (4000, len(difference))).mean(1)
            elevens.append({
                'season': season, 'horizon': horizon,
                'gameweeks': len(eleven), **eleven.mean(),
                'difference_low': np.quantile(picks, 0.025),
                'difference_high': np.quantile(picks, 0.975)})
    pd.DataFrame(metrics).round(4).to_csv(
        f'{OUTPUT}/metrics.csv', index=False)
    pd.DataFrame(elevens).round(2).to_csv(
        f'{OUTPUT}/best_eleven.csv', index=False)


if __name__ == '__main__':
    main()
