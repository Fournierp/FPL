"""Expected minutes times what a player does per 90, under FPL's rules."""
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor)

from features import (
    ATTACK_FEATURES, BONUS_FEATURES, CARD_FEATURES, DC_FEATURES,
    DC_FIRST_SEASON, DC_POINTS, MINUTES_FEATURES, SAVES_FEATURES)

TRAIN_HORIZONS = (1, 3, 6)
OLD_DC_WEIGHT = 0.05
# Highest chance of playing the next gameweek for a player FPL lists at 0%.
# Regular starters listed so within two days of the deadline did play about 4%
# of the time.
RULED_OUT_CHANCE = 0.04
# The goal and assist rates learn from a mix of what happened and expected
# goals or assists, which are less noisy
ACTUAL_SHARE = 0.4

GOAL_POINTS = {'GK': 10, 'DEF': 6, 'MID': 5, 'FWD': 4}
ASSIST_POINTS = 3
CLEAN_SHEET_POINTS = {'GK': 4, 'DEF': 4, 'MID': 1, 'FWD': 0}
SAVES_PER_POINT = 3
CONCEDED_PER_POINT = 2

# Expected events and chances in each match. Chances allow for not playing.
EVENTS = ['x_minutes', 'p_play', 'p_60', 'x_goals', 'p_goal', 'x_assists',
          'p_assist', 'p_team_clean_sheet', 'p_clean_sheet', 'x_saves',
          'p_3_saves', 'x_conceded', 'x_bonus', 'p_dc', 'x_card_points']


class PointsModel:
    """ Minutes, then events per 90 minutes, then FPL's points for them """

    def __init__(self, half_life=10.0, seed=0):
        """
        Args:
            half_life (float): Seasons after which a match counts half
            seed (int): Random seed
        """
        self.half_life = half_life
        self.seed = seed

    def fit(self, train):
        """ Fit every part

        Args:
            train (pd.DataFrame): Output of `features.build`, finished matches
        """
        age = (train['t'].max() - train['t']) / 38
        weight = 0.5 ** (age / self.half_life)
        near = train['horizon'] == 1
        # Injury news matters most next gameweek, hence its own minutes model
        self.minutes = {
            is_next: self._fit_minutes(train[rows], weight[rows])
            for is_next, rows in [(False, near | ~near), (True, near)]}

        played = train['minutes_class'] > 0
        train, weight = train[played], weight[played]
        self.typical = train.groupby(
            ['position', 'minutes_class'])['post_minutes'].mean()
        outfield = train['position'] != 'GK'
        everyone = outfield | ~outfield
        cards = train['post_yellow_cards'] + 3 * train['post_red_cards']
        self.rates = {
            'goals': self._fit_rate(
                train, mixed(train, 'goals', outfield), weight, outfield,
                ATTACK_FEATURES, 'team_xg'),
            'assists': self._fit_rate(
                train, mixed(train, 'assists', outfield), weight, outfield,
                ATTACK_FEATURES, 'team_xg'),
            'saves': self._fit_rate(
                train, train['post_saves'], weight, ~outfield, SAVES_FEATURES,
                None, max_iter=60, max_leaf_nodes=6, min_samples_leaf=150),
            'bonus': self._fit_rate(
                train, train['post_bonus'], weight, everyone,
                BONUS_FEATURES),
            'cards': self._fit_rate(
                train, cards, weight, everyone, CARD_FEATURES,
                max_iter=60, max_leaf_nodes=8)}
        # Penalties saved and missed and own goals are too rare to model
        rare = (5 * train['post_penalties_saved']
                - 2 * train['post_penalties_missed']
                - 2 * train['post_own_goals'])
        by_position = train['position']
        self.rare = (
            rare.groupby(by_position).sum() * 90 /
            train['post_minutes'].groupby(by_position).sum())
        # Goalkeepers' assists, too few for the assists model
        self.keeper_assists = (
            train.loc[~outfield, 'post_assists'].sum() * 90 /
            train.loc[~outfield, 'post_minutes'].sum())

        counted = outfield & train['dc_hit'].notna()
        # The 2016-17 to 2018-19 counts come from another provider. They only
        # carry the model until the first gameweeks with the real ones.
        real = train['season'] >= DC_FIRST_SEASON
        self.defensive = self._boosted(
            HistGradientBoostingClassifier, max_iter=80, min_samples_leaf=200
            ).fit(
                numbers(train[counted], DC_FEATURES),
                train.loc[counted, 'dc_hit'],
                sample_weight=np.where(real[counted], 1.0, OLD_DC_WEIGHT))
        return self

    def _boosted(self, kind, **settings):
        return kind(**{
            'learning_rate': 0.05, 'max_iter': 100, 'max_leaf_nodes': 15,
            'min_samples_leaf': 300, 'l2_regularization': 50,
            'early_stopping': False, 'random_state': self.seed, **settings})

    def _fit_minutes(self, train, weight):
        """ Exact minutes, and the chances of none, 1 to 59 and 60 or more """
        settings = dict(max_iter=150, max_leaf_nodes=31, min_samples_leaf=400,
                        l2_regularization=30)
        x = numbers(train, MINUTES_FEATURES)
        return (
            self._boosted(HistGradientBoostingRegressor, **settings).fit(
                x, train['post_minutes'], sample_weight=weight),
            self._boosted(HistGradientBoostingClassifier, **settings).fit(
                x, train['minutes_class'], sample_weight=weight))

    def _fit_rate(self, train, count, weight, rows, columns, scale=None,
                  **settings):
        """ Events per 90 minutes, in proportion to `scale` if given """
        exposure = train['post_minutes'] / 90
        if scale:
            exposure = exposure * train[scale]
        model = self._boosted(
            HistGradientBoostingRegressor, loss='poisson', **settings)
        model.fit(
            numbers(train[rows], columns), (count / exposure)[rows],
            sample_weight=(weight * exposure)[rows])
        return model, columns, scale

    def rate(self, name, df):
        """ Expected events per 90 minutes """
        model, columns, scale = self.rates[name]
        per_90 = model.predict(numbers(df, columns))
        return per_90 * df[scale].to_numpy() if scale else per_90

    def predict_minutes(self, df):
        """ Predict the exact minutes and the chance of each minutes class

        Returns:
            (tuple): Expected minutes, then one column of chances per class
        """
        x = numbers(df, MINUTES_FEATURES)
        near = (df['horizon'] == 1).to_numpy()
        minutes, chances = np.zeros(len(df)), np.zeros((len(df), 3))
        for is_next, (exact, classes) in self.minutes.items():
            rows = near == is_next
            if rows.any():
                minutes[rows] = exact.predict(x[rows])
                chances[rows] = classes.predict_proba(x[rows])
        minutes = minutes.clip(0, 90)
        out = near & (df['available'] == 0).to_numpy()
        play = chances[out, 1:].sum(1)
        cut = np.minimum(1, RULED_OUT_CHANCE / play)
        chances[out, 1:] *= cut[:, None]
        chances[out, 0] = 1 - chances[out, 1:].sum(1)
        minutes[out] *= cut
        return minutes, chances

    def predict(self, df):
        """ Predict each fixture

        Args:
            df (pd.DataFrame): Output of `features.build`

        Returns:
            (pd.DataFrame): EVENTS and x_points
        """
        minutes, chances = self.predict_minutes(df)
        position = df['position']
        short, full = (
            position.map(self.typical.xs(c, level='minutes_class')).to_numpy()
            for c in (1, 2))
        # Minutes in a short and in a long match that agree with the exact
        # minutes on average
        scale = (minutes / np.maximum(
            chances[:, 1] * short + chances[:, 2] * full, 1e-6)).clip(0.5, 1.5)

        keeper = (position == 'GK').to_numpy()
        back = position.isin(['GK', 'DEF']).to_numpy()
        awarded = (df['season'] >= DC_FIRST_SEASON).to_numpy() & ~keeper
        rates = {name: self.rate(name, df)
                 for name in ('goals', 'assists', 'saves')}
        # The whole club concedes together: the team ratings alone decide
        rates['conceded'] = df['opponent_xg'].to_numpy(float)
        rates['goals'] = np.where(keeper, 0, rates['goals'])
        rates['assists'] = np.where(
            keeper, self.keeper_assists, rates['assists'])
        rates['saves'] = np.where(keeper, rates['saves'], 0)

        out = pd.DataFrame(0.0, index=df.index, columns=EVENTS)
        out['p_team_clean_sheet'] = np.exp(-rates['conceded'])
        points = chances[:, 1] + 2 * chances[:, 2]
        out['x_minutes'] = minutes
        out['p_play'], out['p_60'] = 1 - chances[:, 0], chances[:, 2]
        for minutes_class, usual in ((1, short), (2, full)):
            chance = chances[:, minutes_class]
            nineties = np.minimum(usual * scale, 90) / 90
            expected = {n: rate * nineties for n, rate in rates.items()}
            given = df.assign(minutes_class=minutes_class)
            bonus = self.rate('bonus', given) * nineties
            cards = self.rate('cards', given) * nineties
            hit = self.defensive.predict_proba(
                numbers(given, DC_FEATURES))[:, 1] * awarded

            for name in ('goals', 'assists', 'saves', 'conceded'):
                out[f'x_{name}'] += chance * expected[name]
            out['p_goal'] += chance * -np.expm1(-expected['goals'])
            out['p_assist'] += chance * -np.expm1(-expected['assists'])
            out['p_3_saves'] += chance * poisson.sf(2, expected['saves'])
            if minutes_class == 2:
                # The club's chance, for the minutes the player is on
                out['p_clean_sheet'] = chance * np.exp(-expected['conceded'])
            out['x_bonus'] += chance * bonus
            out['x_card_points'] -= chance * cards
            out['p_dc'] += chance * hit
            points += chance * (
                expected['goals'] * position.map(GOAL_POINTS).to_numpy()
                + expected['assists'] * ASSIST_POINTS
                + expected_multiples(expected['saves'], SAVES_PER_POINT)
                - back * expected_multiples(
                    expected['conceded'], CONCEDED_PER_POINT)
                + bonus - cards + DC_POINTS * hit
                + position.map(self.rare).to_numpy() * nineties)
        out['x_points'] = points + (
            out['p_clean_sheet'] * position.map(CLEAN_SHEET_POINTS))
        return out


def mixed(train, stat, rows):
    """ Goals or assists mixed with expected ones, at the same level """
    actual = train[f'post_{stat}'].astype(float)
    expected = train[{'goals': 'match_xg', 'assists': 'match_xa'}[stat]]
    expected = expected.fillna(actual)
    level = actual[rows].sum() / expected[rows].sum()
    return ACTUAL_SHARE * actual + (1 - ACTUAL_SHARE) * level * expected


def expected_multiples(mean, size, highest=20):
    """ Expected number of complete groups of `size` events, for a Poisson
    number of events with this mean """
    counts = np.arange(size, highest, size)
    return poisson.sf(counts[None, :] - 1, np.asarray(mean)[:, None]).sum(1)


def numbers(df, columns):
    return df[columns].astype(float)


def per_gameweek(df, columns=('x_points',)):
    """ Sum fixtures into gameweeks, so that double gameweeks count twice """
    keys = ['season', 'gw', 't', 'horizon', 'player_code']
    return (
        df.groupby(keys, as_index=False)
        .agg(**{c: (c, 'sum') for c in columns},
             element=('element', 'first'), web_name=('web_name', 'first'),
             position=('position', 'first'), team=('team', 'first')))
