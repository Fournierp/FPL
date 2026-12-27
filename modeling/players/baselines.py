"""Simple predictions that the points model has to beat.

Each one predicts the points of a player in one fixture, using only matches
from before the deadline.
"""
import numpy as np
import pandas as pd

WINDOWS = (1, 3, 5, 10, 20, 38)
NAMES = (
    ['random', 'random_position', 'position_average'] +
    [f'last_{w}' for w in WINDOWS] + ['last_10_played'])


def add_baselines(df, history, seed=0):
    """ Add one column per baseline

    * random: the points of a random earlier player and match.
    * random_position: the same, among players of the same position.
    * position_average: the average of all earlier matches of the position.
    * last_x: the player's average over the club's last x matches, with zero
      for matches the player missed.
    * last_10_played: the average over the last 10 matches the player was in.

    Players without a match so far get the position average.

    Args:
        df (pd.DataFrame): Output of `features.build`
        history (pd.DataFrame): Output of `features.prepare`
        seed (int): Random seed

    Returns:
        (pd.DataFrame): df with the baselines
    """
    rng = np.random.default_rng(seed)
    history = history.sort_values('kickoff_time')
    df = df.copy()

    for name in ['random', 'random_position', 'position_average']:
        df[name] = np.nan
    times = history['t'].to_numpy()
    points = history['post_points'].to_numpy(float)
    for asof, rows in df.groupby('asof'):
        past = times < asof
        df.loc[rows.index, 'random'] = rng.choice(points[past], len(rows))
        for position, group in rows.groupby('position'):
            pool = points[past & (history['position'] == position).to_numpy()]
            df.loc[group.index, 'random_position'] = (
                rng.choice(pool, len(group)))
            df.loc[group.index, 'position_average'] = pool.mean()

    for window in WINDOWS:
        df = _last_average(df, history, window, f'last_{window}')
    df = _last_average(df, history[history['post_minutes'] > 0], 10,
                       'last_10_played')
    # Regular starters, known at the deadline: 60 minutes on average or more
    # over the club's last 5 matches
    df = _last_average(df, history, 5, 'recent_minutes', 'post_minutes')
    df['regular'] = df['recent_minutes'] >= 60
    return df


def _last_average(df, history, window, name, column='post_points'):
    """ Average of the last matches of each player before the deadline """
    average = (
        history.groupby('player_code')[column]
        .rolling(window, min_periods=1).mean()
        .reset_index(level=0, drop=True))
    table = (
        history[['player_code', 't']].assign(**{name: average})
        .drop_duplicates(['player_code', 't'], keep='last')
        .rename(columns={'t': 'asof'}).sort_values('asof'))
    df = pd.merge_asof(
        df.sort_values('asof'), table, on='asof', by='player_code',
        allow_exact_matches=False)
    if column == 'post_points':
        df[name] = df[name].fillna(df['position_average'])
    return df
