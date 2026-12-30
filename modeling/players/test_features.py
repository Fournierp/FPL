import numpy as np
import pandas as pd

import features
from baselines import NAMES, add_baselines

SEASONS = ['2021-22', '2023-24', '2024-25', '2025-26']
SEASON = SEASONS[-1]
GW = 10


def inputs(raw, horizon):
    """ Everything the predictions for one gameweek are made from """
    df = features.prepare(raw)
    targets = df[(df['season'] == SEASON) & (df['gw'] == GW + horizon - 1)]
    states = features.player_states(df)
    tables = (states, features.deadline_features(df, states),
              features.team_ratings(df[df['season'] >= '2024-25']))
    built = features.build(targets, *tables, horizons=(horizon,))
    built = add_baselines(built, df)
    # The model fills in the minutes class itself, for each case
    columns = sorted(set(
        features.MINUTES_FEATURES +
        features.ATTACK_FEATURES + features.SAVES_FEATURES +
        features.BONUS_FEATURES + features.CARD_FEATURES +
        features.DC_FEATURES + NAMES + ['regular']) - {'minutes_class'})
    return (
        built.sort_values(['player_code', 'fixture'])[columns]
        .reset_index(drop=True).astype(float))


def test_results_after_the_deadline_do_not_matter():
    raw = features.read_fixtures()
    raw = raw[raw['season'].isin(SEASONS)].reset_index(drop=True)
    later = (raw['season'] == SEASON) & (raw['gw'] >= GW)
    changed = raw.copy()
    rng = np.random.default_rng(0)
    for column in raw.filter(like='post_'):
        if raw.loc[later, column].notna().any():
            changed[column] = changed[column].astype(float)
            changed.loc[later, column] = rng.integers(0, 90, later.sum())
    # Price, ownership and transfers at the deadline itself must not count
    # either: they hold news that earlier predictions cannot have
    for column, first in [('pre_price', GW), ('pre_selected', GW),
                          ('pre_transfers_in', GW), ('pre_transfers_out', GW),
                          ('pre_chance_of_playing', GW + 1)]:
        after = (raw['season'] == SEASON) & (raw['gw'] >= first)
        changed[column] = changed[column].astype(float)
        changed.loc[after, column] = rng.integers(0, 90, after.sum())

    for horizon in (1, 3):
        before, after = inputs(raw, horizon), inputs(changed, horizon)
        assert len(before) > 500
        pd.testing.assert_frame_equal(before, after)


if __name__ == '__main__':
    test_results_after_the_deadline_do_not_matter()
    print('No feature or baseline changed with later results')
