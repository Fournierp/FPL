"""Check that no feature or baseline sees past the deadline.

Usage: python modeling/players/test_features.py
"""
import numpy as np
import pandas as pd

import features
from baselines import NAMES, add_baselines

SEASON = '2025-26'
GW = 10


def inputs(raw, horizon):
    """ Everything the predictions for one gameweek are made from """
    df = features.prepare(raw)
    targets = df[(df['season'] == SEASON) & (df['gw'] == GW + horizon - 1)]
    tables = (features.player_states(df), features.deadline_features(df),
              features.team_ratings(df[df['season'] >= '2024-25']))
    built = features.build(targets, *tables, horizons=(horizon,))
    built = add_baselines(built, df)
    columns = sorted(set(
        features.MINUTES_FEATURES + features.POINTS_FEATURES +
        features.DC_FEATURES + NAMES + ['regular']))
    return (
        built.sort_values(['player_code', 'fixture'])[columns]
        .reset_index(drop=True).astype(float))


def test_results_after_the_deadline_do_not_matter():
    raw = pd.concat([
        pd.read_csv(f'{features.HISTORY}/fixtures/{season}.csv.gz',
                    low_memory=False)
        for season in ['2021-22', '2023-24', '2024-25', '2025-26']],
        ignore_index=True)
    later = (raw['season'] == SEASON) & (raw['gw'] >= GW)
    changed = raw.copy()
    rng = np.random.default_rng(0)
    for column in raw.filter(like='post_'):
        if raw.loc[later, column].notna().any():
            changed[column] = changed[column].astype(float)
            changed.loc[later, column] = rng.integers(0, 90, later.sum())
    for column in ['pre_price', 'pre_selected', 'pre_transfers_in']:
        after = (raw['season'] == SEASON) & (raw['gw'] > GW)
        changed[column] = changed[column].astype(float)
        changed.loc[after, column] = rng.integers(0, 90, after.sum())

    for horizon in (1, 3):
        before, after = inputs(raw, horizon), inputs(changed, horizon)
        assert len(before) > 500
        pd.testing.assert_frame_equal(before, after)


if __name__ == '__main__':
    test_results_after_the_deadline_do_not_matter()
    print('No feature or baseline changed with later results')
