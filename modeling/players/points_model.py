"""Expected FPL points per player and fixture.

The prediction is built in three steps:
    1. Minutes: the chance of no minutes, of 1 to 59 and of 60 or more. The
       next gameweek has a model of its own, because injury news says much
       more about it than about the gameweeks after.
    2. Points given the minutes, under the rules every season shares.
    3. The chance of earning the defensive contribution points, which only
       exist since 2025-26. Kept apart so that older seasons stay usable.

Expected points = sum over minutes of P(minutes) * E(points | minutes).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor)

from features import (
    DC_FEATURES, DC_FIRST_SEASON, DC_POINTS, MINUTES_FEATURES,
    POINTS_FEATURES)

TRAIN_HORIZONS = (1, 3, 6)
OLD_DC_WEIGHT = 0.05
# Highest chance of playing the next gameweek for a player FPL lists at 0%.
# Regular starters listed so within two days of the deadline did play about 4%
# of the time.
RULED_OUT_CHANCE = 0.04


class PointsModel:
    """ Minutes model times points model """

    def __init__(self, half_life=10.0, seed=0):
        """
        Args:
            half_life (float): Seasons after which a match counts half
            seed (int): Random seed
        """
        self.half_life = half_life
        common = dict(
            early_stopping=False, max_leaf_nodes=15, random_state=seed)
        self.minutes, self.minutes_next = (
            HistGradientBoostingClassifier(
                learning_rate=0.06, max_iter=150, min_samples_leaf=200,
                l2_regularization=10, **common)
            for _ in range(2))
        self.points = HistGradientBoostingRegressor(
            learning_rate=0.04, max_iter=120, min_samples_leaf=300,
            l2_regularization=50, **common)
        self.defensive = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=80, min_samples_leaf=200,
            l2_regularization=50, **common)

    def fit(self, train):
        """ Fit every part

        Args:
            train (pd.DataFrame): Output of `features.build`, finished matches
        """
        age = (train['t'].max() - train['t']) / 38
        weight = 0.5 ** (age / self.half_life)
        self.minutes.fit(
            train[MINUTES_FEATURES], train['minutes_class'],
            sample_weight=weight)
        near = train['horizon'] == 1
        self.minutes_next.fit(
            train.loc[near, MINUTES_FEATURES],
            train.loc[near, 'minutes_class'], sample_weight=weight[near])

        played = train['minutes_class'] > 0
        self.points.fit(
            with_minutes(train[played], POINTS_FEATURES),
            train.loc[played, 'core_points'], sample_weight=weight[played])

        counted = (
            played & train['dc_hit'].notna() & (train['position'] != 'GK'))
        # The 2016-17 to 2018-19 counts come from another provider. They only
        # carry the model until the first gameweeks with the real ones.
        real = train['season'] >= DC_FIRST_SEASON
        self.defensive.fit(
            with_minutes(train[counted], DC_FEATURES),
            train.loc[counted, 'dc_hit'],
            sample_weight=np.where(real[counted], 1.0, OLD_DC_WEIGHT))
        return self

    def predict(self, df):
        """ Predict each fixture

        Args:
            df (pd.DataFrame): Output of `features.build`

        Returns:
            (pd.DataFrame): p_play, p_60 and x_points
        """
        chances = self.predict_minutes(df)
        points = np.zeros(len(df))
        awarded = (
            (df['season'] >= DC_FIRST_SEASON) & (df['position'] != 'GK'))
        for minutes_class in (1, 2):
            given = df.assign(minutes_class=minutes_class)
            expected = self.points.predict(
                with_minutes(given, POINTS_FEATURES))
            hit = self.defensive.predict_proba(
                with_minutes(given, DC_FEATURES))[:, 1]
            points += chances[:, minutes_class] * (
                expected + DC_POINTS * hit * awarded.to_numpy())
        return pd.DataFrame({
            'p_play': chances[:, 1] + chances[:, 2],
            'p_60': chances[:, 2],
            'x_points': points}, index=df.index)

    def predict_minutes(self, df):
        """ Chance of each minutes class, one column per class """
        chances = self.minutes.predict_proba(df[MINUTES_FEATURES])
        near = (df['horizon'] == 1).to_numpy()
        if near.any():
            chances[near] = self.minutes_next.predict_proba(
                df.loc[near, MINUTES_FEATURES])
        out = near & (df['available'] == 0).to_numpy()
        play = chances[out, 1:].sum(1)
        chances[out, 1:] *= np.minimum(1, RULED_OUT_CHANCE / play)[:, None]
        chances[out, 0] = 1 - chances[out, 1:].sum(1)
        return chances


def with_minutes(df, columns):
    """ Features of the parts that depend on the minutes played """
    return df[columns + ['minutes_class']].astype(float)


def per_gameweek(df, columns=('x_points',)):
    """ Sum fixtures into gameweeks, so that double gameweeks count twice """
    keys = ['season', 'gw', 't', 'horizon', 'player_code']
    return (
        df.groupby(keys, as_index=False)
        .agg(**{c: (c, 'sum') for c in columns},
             element=('element', 'first'), web_name=('web_name', 'first'),
             position=('position', 'first'), team=('team', 'first')))
