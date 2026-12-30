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

    # Injury news from after the prediction must not count
    after = (raw['season'] == SEASON) & (raw['gw'] > GW)
    changed.loc[after, 'pre_status'] = 'i'
    changed.loc[after, 'pre_news'] = 'Knee injury - Expected back 1 Mar'
    changed.loc[after, 'pre_news_added'] = '2025-08-01'

    for horizon in (1, 3, 8):
        before, after = inputs(raw, horizon), inputs(changed, horizon)
        assert len(before) > 500
        pd.testing.assert_frame_equal(before, after)


def test_injury_news():
    news = pd.DataFrame(
        [('i', 'Knee injury - Expected back 18 Jan', '2025-12-01'),
         ('s', 'Suspended until 27 Dec', '2025-12-26'),
         ('d', 'Knock - 75% chance of playing', '2025-12-25'),
         ('i', 'Calf injury - Unknown return date', '2025-12-01'),
         ('u', 'Has joined another club permanently.', '2025-08-11'),
         ('a', np.nan, np.nan)],
        columns=['pre_status', 'pre_news', 'pre_news_added'])
    start = pd.Series(pd.Timestamp('2025-12-26 15:00', tz='UTC'), news.index)
    out = features._read_news(news, start)
    assert out['news_kind'].tolist() == [6, 1, 3, 6, features.LEFT_CLUB, 0]
    assert out['unknown_return'].tolist() == [0, 0, 0, 1, 0, 0]
    assert out['news_days'].tolist()[:4] == [25, 0, 1, 25]
    # January belongs to the next year
    assert out['expected_back'].dt.strftime('%Y-%m-%d').tolist()[:2] == [
        '2026-01-18', '2025-12-27']
    assert out['expected_back'][2:].isna().all()


def test_bans():
    matches = 21
    df = pd.DataFrame({
        'season': SEASON, 'team_code': 1, 'fixture': range(matches),
        'player_code': 1, 'post_yellow_cards': 0, 'post_red_cards': 0,
        'kickoff_time': pd.date_range('2025-08-16', periods=matches,
                                      freq='7D', tz='UTC')})
    early, late, red = df.copy(), df.copy(), df.copy()
    early.loc[:4, 'post_yellow_cards'] = 1
    # The fifth yellow card comes in the club's 20th match: no ban
    late.loc[[0, 1, 2, 3, 19], 'post_yellow_cards'] = 1
    red.loc[7, ['post_yellow_cards', 'post_red_cards']] = 1
    assert features._bans(early).pipe(lambda x: x[x > 0]).to_dict() == {4: 1}
    assert features._bans(late).sum() == 0
    assert features._bans(red).pipe(lambda x: x[x > 0]).to_dict() == {
        7: features.RED_BAN}


if __name__ == '__main__':
    test_results_after_the_deadline_do_not_matter()
    test_injury_news()
    test_bans()
    print('No feature or baseline changed with later results')
