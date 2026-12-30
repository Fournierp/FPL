import numpy as np

import pandas as pd
from scipy.stats import poisson

import features
from points_model import (
    ASSIST_POINTS, CLEAN_SHEET_POINTS, DC_POINTS, GOAL_POINTS,
    RULED_OUT_CHANCE, TRAIN_HORIZONS, PointsModel, expected_multiples)

# 2018-19 brings the defensive actions that the model also trains on
SEASONS = ['2018-19', '2022-23', '2023-24', '2024-25']


def test_ruled_out_players():
    df = features.load_fixtures()
    df = df[df['season'].isin(SEASONS)]
    states = features.player_states(df)
    tables = (states, features.deadline_features(df, states),
              features.team_ratings(df))
    built = features.build(df, *tables, horizons=TRAIN_HORIZONS)
    last = built['season'] == SEASONS[-1]
    model = PointsModel().fit(built[~last])

    # Regular starters, as if FPL listed them at 0% and then at 100%
    rows = built[last & (built['minutes_share_6'] > 0.9)]
    out = model.predict(rows.assign(available=0.0))
    fit = model.predict(rows.assign(available=100.0))
    near = rows['horizon'] == 1
    assert near.sum() > 500
    assert out.loc[near, 'p_play'].max() <= RULED_OUT_CHANCE + 1e-9
    assert out.loc[near, 'x_points'].max() < 1
    assert fit.loc[near, 'p_play'].mean() > 0.8
    # They may be back later, so the limit stops at the next gameweek
    assert out.loc[~near, 'p_play'].mean() > RULED_OUT_CHANCE
    # Chances still add up, and nothing changes in the rows' order
    _, chances = model.predict_minutes(rows.assign(available=0.0))
    np.testing.assert_allclose(chances.sum(1), 1)
    np.testing.assert_allclose(chances[:, 1:].sum(1), out['p_play'])

    # Chances stay possible, and no one scores without playing
    for events in (out, fit):
        assert events.notna().all().all()
        chance = events.filter(like='p_')
        assert chance.min().min() >= 0 and chance.max().max() <= 1
        assert (events['p_goal'] <= events['p_play'] + 1e-9).all()
        assert (events['p_clean_sheet'] <= events['p_60'] + 1e-9).all()
        assert events['x_minutes'].between(0, 90).all()
        # Team mates share their club's clean sheet chance
        club = events['p_team_clean_sheet'].groupby(
            [rows['t'], rows['horizon'], rows['fixture'], rows['team_code']])
        assert (club.nunique() == 1).all()


def test_scoring_rules():
    """ The points FPL gave follow from the events and the rules here """
    df = features.load_fixtures()
    df = df[(df['season'] >= '2024-25') & (df['post_minutes'] > 0)]
    position = df['position']
    points = (
        1 + (df['post_minutes'] >= 60)
        + df['post_goals'] * position.map(GOAL_POINTS)
        + df['post_assists'] * ASSIST_POINTS
        + df['post_clean_sheets'] * position.map(CLEAN_SHEET_POINTS)
        + (df['post_saves'] // 3).where(position == 'GK', 0)
        - (df['post_goals_conceded'] // 2).where(
            position.isin(['GK', 'DEF']), 0)
        + df['post_bonus'] - df['post_yellow_cards']
        - 3 * df['post_red_cards'] - 2 * df['post_own_goals']
        + 5 * df['post_penalties_saved'] - 2 * df['post_penalties_missed']
        + DC_POINTS * df['dc_hit'].fillna(0) * (df['season'] >= '2025-26'))
    pd.testing.assert_series_equal(
        points.astype(float), df['post_points'].astype(float),
        check_names=False)


def test_expected_multiples():
    counts = np.arange(60)
    direct = [(counts // 3 * poisson.pmf(counts, m)).sum() for m in (0.5, 3)]
    np.testing.assert_allclose(
        expected_multiples([0.5, 3], 3), direct, rtol=1e-6)


if __name__ == '__main__':
    test_ruled_out_players()
    test_scoring_rules()
    test_expected_multiples()
    print('Ruled-out players get next to nothing, and points follow the rules')
