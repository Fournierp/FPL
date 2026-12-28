"""Check that players FPL rules out get next to nothing for the next gameweek.

Usage: python modeling/players/test_points_model.py
"""
import numpy as np

import features
from points_model import RULED_OUT_CHANCE, TRAIN_HORIZONS, PointsModel

# 2018-19 brings the defensive actions that the model also trains on
SEASONS = ['2018-19', '2022-23', '2023-24', '2024-25']


def test_ruled_out_players():
    df = features.load_fixtures()
    df = df[df['season'].isin(SEASONS)]
    tables = (features.player_states(df), features.deadline_features(df),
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
    chances = model.predict_minutes(rows.assign(available=0.0))
    np.testing.assert_allclose(chances.sum(1), 1)
    np.testing.assert_allclose(chances[:, 1:].sum(1), out['p_play'])


if __name__ == '__main__':
    test_ruled_out_players()
    print('Ruled-out players get next to nothing for the next gameweek')
