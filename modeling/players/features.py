"""Only the opponent and venue may come from the gameweek being predicted."""
import glob
import os

import numpy as np
import pandas as pd

HISTORY = 'data/player_history'
FOTMOB = 'data/fotmob'
POSITIONS = ['GK', 'DEF', 'MID', 'FWD']
GWS = 38
HALF_LIVES = [2, 6, 20]  # Gameweeks
FIT_HALF_LIVES = [4, 12]
# Minutes of average play mixed into each per 90 rate, so that a player with
# little history starts from the average of their position.
PRIOR_MINUTES = 270
# Team ratings learn from a mix of goals and expected goals, which say more
# about the next match than goals alone. Chosen on 2020-21 to 2023-24.
GOALS_SHARE = 0.3

# Defensive actions needed for the 2 defensive contribution points
DC_THRESHOLD = {'DEF': 10, 'MID': 12, 'FWD': 12}
DC_POINTS = 2
DC_FIRST_SEASON = '2025-26'

STATS = [
    'core_points', 'xg', 'xa', 'goals', 'assists', 'bps', 'bonus', 'ict',
    'saves', 'yellow', 'dc_actions']
# Yellow cards that bring a ban: (cards, up to which club match, matches out)
YELLOW_BANS = [(5, 19, 1), (10, 32, 2)]
# A red card means one to three matches out
RED_BAN = 2
# What FPL's injury news is about. The first pattern that fits counts, and
# news that fits none gets the next number.
NEWS_KINDS = {
    1: 'suspend', 2: 'illness|covid|virus', 3: 'knock',
    4: 'international|ineligible|parent club|compassion|personal',
    5: 'fitness', 6: 'hamstring|knee|achilles|thigh|calf|groin|muscle'}
LEFT_CLUB, OTHER_NEWS = 7, 8
NEWS_FEATURES = ['news_kind', 'news_days', 'unknown_return']
RIVAL_FEATURES = ['share_rank', 'squad_size', 'rivals_fit', 'rivals_out']
IDS = ['season', 'gw', 'fixture', 'player_code', 'element', 'name',
       'web_name', 'position', 'team', 'team_code', 'opponent',
       'opponent_code', 'was_home', 'kickoff_time']


def load_fixtures(path=HISTORY, fotmob=FOTMOB):
    """ Load one row per player and fixture, with the training targets

    Returns:
        (pd.DataFrame): Player history. `t` counts gameweeks across seasons.
    """
    return prepare(read_fixtures(path, fotmob))


def read_fixtures(path=HISTORY, fotmob=FOTMOB):
    """ Read the player history, with FotMob's expected goals and assists """
    df = pd.concat(
        [pd.read_csv(f, low_memory=False)
         for f in sorted(glob.glob(os.path.join(path, 'fixtures', '*.gz')))],
        ignore_index=True)
    files = sorted(glob.glob(os.path.join(fotmob, '*.csv.gz')))
    if not files:
        print(f'Warning: no FotMob data in {fotmob}. Expected goals come from '
              'the other sources.')
        return df.assign(post_fotmob_xg=np.nan, post_fotmob_xa=np.nan)
    stats = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # A player never has two matches on one day
    stats['day'] = stats['kickoff_time'].str[:10]
    df['day'] = df['kickoff_time'].str[:10]
    return df.merge(
        stats[['player_code', 'day', 'xg', 'xa']].rename(columns={
            'xg': 'post_fotmob_xg', 'xa': 'post_fotmob_xa'}),
        on=['player_code', 'day'], how='left', validate='one_to_one'
        ).drop(columns='day')


def prepare(df):
    """ Add the time index, the targets and one column per lagged stat """
    df = df.copy()
    df['t'] = gameweek_index(df['season'], df['gw'])
    df['kickoff_time'] = pd.to_datetime(df['kickoff_time'], utc=True)

    # FPL's chance of playing. It leaves the chance empty for fit players.
    df['available'] = (
        pd.to_numeric(df['pre_chance_of_playing'])
        .fillna(df['pre_status'].map({'a': 100}).fillna(0))
        .where(df['pre_status'].notna()))
    df['ban'] = _bans(df)

    df['minutes_class'] = np.select(
        [df['post_minutes'] >= 60, df['post_minutes'] > 0], [2, 1], 0)

    # Defensive actions that count: defenders do not get recoveries. The
    # 2016-17 to 2018-19 seasons have the parts but not the total.
    actions = (
        df['post_clearances_blocks_interceptions'] + df['post_tackles'] +
        np.where(df['position'] == 'DEF', 0, df['post_recoveries']))
    df['dc_actions'] = df['post_defensive_contribution'].fillna(actions)
    df.loc[df['position'] == 'GK', 'dc_actions'] = 0
    df['dc_hit'] = np.where(
        df['dc_actions'].isna(), np.nan,
        df['dc_actions'] >= df['position'].map(DC_THRESHOLD).fillna(np.inf))
    awarded = df['season'] >= DC_FIRST_SEASON
    # Points under the rules every season shares
    df['core_points'] = (
        df['post_points'] - DC_POINTS * df['dc_hit'].fillna(0) * awarded)

    # One expected goals column from whichever source covers the match, and
    # FPL's own threat and creativity, rescaled, where none does.
    for stat, fpl in [('xg', 'threat'), ('xa', 'creativity')]:
        # FPL shows zero for everyone before 2022-23 GW16, when it began
        # publishing expected goals
        published = (
            df.groupby(['season', 'gw'])[f'post_{stat}'].transform('max') > 0)
        merged = (
            df[f'post_fotmob_{stat}']
            .fillna(df[f'post_{stat}'].where(published))
            .fillna(df[f'post_understat_{stat}'])
            .fillna(df[f'post_fbref_{stat}']))
        known = merged.notna() & (df['season'] < '2022-23')
        if known.any():
            scale = merged[known].sum() / df.loc[known, f'post_{fpl}'].sum()
            merged = merged.fillna(df[f'post_{fpl}'] * scale)
        df[stat] = merged
        df[f'match_{stat}'] = merged

    for stat, column in {
            'goals': 'goals', 'assists': 'assists', 'bps': 'bps',
            'bonus': 'bonus', 'ict': 'ict_index', 'saves': 'saves',
            'yellow': 'yellow_cards'}.items():
        df[stat] = df[f'post_{column}']
    return df


def gameweek_index(season, gw):
    """ Number gameweeks across seasons, so that lags cross the summer """
    return season.str[:4].astype(int) * GWS + gw.astype(int)


def _bans(df):
    """ Matches each player will miss for the cards in each match """
    order = df.sort_values('kickoff_time')
    clubs = order.drop_duplicates(['season', 'team_code', 'fixture'])
    number = clubs.groupby(['season', 'team_code']).cumcount() + 1
    number = clubs[['season', 'team_code', 'fixture']].assign(number=number)
    order = order[['season', 'team_code', 'fixture', 'player_code',
                   'post_yellow_cards', 'post_red_cards']].reset_index()
    order = order.merge(
        number, on=['season', 'team_code', 'fixture'], how='left')
    red = order['post_red_cards'] > 0
    # A second yellow counts as a red card, not towards the yellow card bans
    yellow = order['post_yellow_cards'].where(~red, 0).fillna(0)
    cards = yellow.groupby(
        [order['player_code'], order['season']]).cumsum()
    ban = red * RED_BAN
    for limit, last_match, matches in YELLOW_BANS:
        reached = (cards >= limit) & (cards - yellow < limit)
        ban += reached * (order['number'] <= last_match) * matches
    return pd.Series(ban.to_numpy(), order['index']).reindex(df.index)


def player_states(df):
    """ Summarise what each player had done up to and including a gameweek

    Args:
        df (pd.DataFrame): Output of `prepare`

    Returns:
        (pd.DataFrame): One row per player and gameweek
    """
    gws = (
        df.assign(appeared=df['minutes_class'] > 0,
                  full=df['minutes_class'] == 2)
        .groupby(['player_code', 't'], sort=True)
        .agg(minutes=('post_minutes', 'sum'),
             matches=('fixture', 'size'),
             played=('appeared', 'sum'),
             hour=('full', 'sum'),
             ban=('ban', 'max'),
             available=('available', 'last'),
             state_team=('team_code', 'last'),
             state_season=('season', 'last'),
             position=('position', 'last'))
        .reset_index())
    # Sums that stay empty where a stat was never recorded
    stats = df.groupby(['player_code', 't'], sort=True)[STATS]
    gws[STATS] = (
        stats.sum().where(stats.count() > 0).reset_index(drop=True))
    by_player = gws.groupby('player_code', sort=False)

    out = gws[['player_code', 't', 'state_team', 'state_season']].copy()
    share = gws['minutes'] / gws['matches']
    for lag in range(4):
        out[f'minutes_lag{lag + 1}'] = (
            share.groupby(gws['player_code'], sort=False).shift(lag))
    out['n_gws'] = by_player.cumcount() + 1
    last_played = gws['t'].where(gws['minutes'] > 0)
    out['last_played_t'] = (
        last_played.groupby(gws['player_code'], sort=False).ffill())

    # Matches still to miss, from the last gameweek and the one before
    out['ban_now'] = gws['ban']
    out['ban_left'] = (by_player['ban'].shift(1).fillna(0) - 1).clip(lower=0)

    # Minutes when fit, so that a long injury does not look like a lost place
    fit = (gws['available'] / 100).fillna(1).where(gws['minutes'] == 0, 1)
    unused = ((gws['minutes'] == 0) & (fit == 1)).astype(float)
    out['fit_unused_4'] = (
        unused.groupby(gws['player_code'], sort=False)
        .rolling(4, min_periods=1).sum().to_numpy())

    prior_90 = {s: _position_average(gws, s) for s in STATS}
    seen = gws[STATS].notna()
    inputs = pd.concat([
        gws[['minutes', 'matches', 'played', 'hour']],
        gws[STATS].fillna(0),
        seen.mul(gws['minutes'], axis=0).add_suffix('_seen')], axis=1)
    order = by_player.cumcount().to_numpy()
    for hl in FIT_HALF_LIVES:
        total = _decayed(
            np.column_stack([fit * share / 90, fit, np.ones(len(gws))]),
            order, 1 - 0.5 ** (1 / hl))
        out[f'fit_share_{hl}'] = (
            total[:, 0] / (total[:, 1] + 0.05 * total[:, 2]))
    for hl in HALF_LIVES:
        alpha = 1 - 0.5 ** (1 / hl)
        total = pd.DataFrame(
            _decayed(inputs.to_numpy(float), order, alpha),
            columns=inputs.columns)
        out[f'minutes_share_{hl}'] = total['minutes'] / total['matches'] / 90
        out[f'play_rate_{hl}'] = total['played'] / total['matches']
        out[f'hour_rate_{hl}'] = total['hour'] / total['matches']
        prior = PRIOR_MINUTES * alpha
        for stat in STATS:
            out[f'{stat}_90_{hl}'] = (
                (total[stat] * 90 + prior * prior_90[stat]) /
                (total[f'{stat}_seen'] + prior))
    return out


def _decayed(values, order, alpha):
    """ Exponentially weighted running totals, restarted for each player

    Args:
        values (array): One row per player and gameweek, players contiguous
        order (array): 0 for the first gameweek of a player, 1 for the next...
        alpha (float): Weight of the newest gameweek
    """
    out = values * alpha
    for step in range(1, order.max() + 1):
        rows = np.flatnonzero(order == step)
        out[rows] += (1 - alpha) * out[rows - 1]
    return out


def _position_average(gws, stat):
    """ Average per 90 of the position up to each gameweek, never after """
    seen = gws[stat].notna()
    totals = (
        pd.DataFrame({
            'position': gws['position'], 't': gws['t'],
            'total': gws[stat].fillna(0),
            'minutes': gws['minutes'] * seen})
        .groupby(['position', 't']).sum()
        .groupby(level='position').cumsum())
    rate = (totals['total'] / totals['minutes'] * 90).rename('rate')
    return (
        gws[['position', 't']]
        .merge(rate.reset_index(), on=['position', 't'], how='left')['rate'])


def deadline_features(df, states):
    """ What FPL showed about each player and their rivals at each deadline

    Price, ownership and transfers are left out on purpose. Transfer counts
    run up to the deadline itself, so they hold news from the last hours that
    a prediction made earlier cannot have. Price adds nothing measurable.

    Args:
        df (pd.DataFrame): Output of `prepare`
        states (pd.DataFrame): Output of `player_states`

    Returns:
        (pd.DataFrame): One row per player and gameweek
    """
    pre = (
        df.sort_values('kickoff_time')
        .drop_duplicates(['player_code', 't'])
        [['player_code', 't', 'team_code', 'position', 'pre_status',
          'available', 'pre_penalties_order', 'pre_news', 'pre_news_added']]
        .copy())
    known = pre['pre_status'].notna()
    start = pre['t'].map(df.groupby('t')['kickoff_time'].min())
    pre = pre.join(_read_news(pre, start).where(known))
    pre['penalty_taker'] = pre['pre_penalties_order'].fillna(9).where(known)

    # Recent minutes of the other players of the club in the same position:
    # those who can play, and those who are missing
    shares = ['minutes_share_6', 'minutes_share_20']
    pre = pd.merge_asof(
        pre.sort_values('t'),
        states[['player_code', 't', 'state_team'] + shares].sort_values('t'),
        on='t', by='player_code', allow_exact_matches=False)
    here = pre['state_team'] == pre['team_code']
    recent, usual = (pre[c].where(here, 0).fillna(0) for c in shares)
    fit = (pre['available'] / 100).fillna(1)
    group = [pre['t'], pre['team_code'], pre['position']]
    pre['share_rank'] = recent.groupby(group).rank(ascending=False)
    pre['squad_size'] = recent.groupby(group).transform('size')
    for name, minutes in [('rivals_fit', recent * fit),
                          ('rivals_out', usual * (1 - fit))]:
        pre[name] = minutes.groupby(group).transform('sum') - minutes
    return pre[['player_code', 't', 'available', 'penalty_taker',
                'expected_back'] + NEWS_FEATURES + RIVAL_FEATURES]


def _read_news(pre, start):
    """ Kind, age and return date of FPL's injury news

    Args:
        pre (pd.DataFrame): pre_news, pre_news_added and pre_status
        start (pd.Series): First kickoff of the gameweek
    """
    news = pre['pre_news'].fillna('').astype(str)
    text = news.str.lower()
    rules = [text == '', pre['pre_status'] == 'u']
    rules += [text.str.contains(words) for words in NEWS_KINDS.values()]
    out = pd.DataFrame(index=pre.index)
    out['news_kind'] = np.select(
        rules, [0, LEFT_CLUB] + list(NEWS_KINDS), OTHER_NEWS).astype(float)
    out['unknown_return'] = text.str.contains('unknown return').astype(float)
    added = pd.to_datetime(
        pre['pre_news_added'].astype('string').str[:10], utc=True)
    out['news_days'] = (
        (start.dt.normalize() - added).dt.days.clip(0, 200))

    # 'Expected back 18 Jan' or 'Suspended until 3 Dec': FPL leaves out the
    # year, so take the closest one, with injuries lasting months ahead
    date = news.str.extract(
        r'(?:Expected back|until) (\d{1,2} [A-Z][a-z]{2})')[0]
    back = pd.to_datetime(
        date + ' ' + start.dt.year.astype(str), format='%d %b %Y',
        errors='coerce', utc=True)
    days = (back - start).dt.days
    back = back.mask(days < -120, back + pd.DateOffset(years=1))
    out['expected_back'] = back.mask(days > 250, back - pd.DateOffset(years=1))
    return out


def team_ratings(df, half_life=150, ridge=5.0):
    """ Rate attack and defence of every club before every gameweek

    Goals, mixed with expected goals, are Poisson with a time weighted
    attack, defence and home effect.
    Clubs with no match in the previous season start from the average of
    promoted clubs, not from the league average.

    Args:
        df (pd.DataFrame): Output of `prepare`
        half_life (float): Days after which a match counts half
        ridge (float): Pull of each rating towards its starting point

    Returns:
        (pd.DataFrame): attack and defence per club and gameweek, in log goals
    """
    games = (
        df.dropna(subset=['post_team_goals', 'post_opponent_goals'])
        .drop_duplicates(['season', 'fixture', 'team_code'])
        [['season', 'fixture', 't', 'kickoff_time', 'team_code',
          'opponent_code', 'was_home', 'post_team_goals']]
        .merge(df.groupby(['season', 'fixture', 'team_code'])['xg'].sum()
               .rename('xg').reset_index(), how='left',
               on=['season', 'fixture', 'team_code']))
    seasons = sorted(df['season'].unique())
    clubs = {s: set(df.loc[df['season'] == s, 'team_code']) for s in seasons}
    codes = np.sort(df['team_code'].unique())
    index = {c: i for i, c in enumerate(codes)}
    n = len(codes)

    starts = df.groupby('t').agg(
        start=('kickoff_time', 'min'), season=('season', 'first'))
    rows, theta = [], np.zeros(2 * n + 4)
    for t, (start, season) in starts.iterrows():
        past = games[games['t'] < t]
        previous = seasons.index(season) - 1
        promoted = np.array([
            previous >= 0 and c in clubs[season]
            and c not in clubs[seasons[previous]] for c in codes])
        if len(past):
            # Expected goals leave out own goals, so bring them to the level
            # of goals in the matches so far
            goals = past['post_team_goals']
            xg = past['xg'] * goals.sum() / past['xg'].sum()
            past = past.assign(
                target=GOALS_SHARE * goals + (1 - GOALS_SHARE) * xg)
            theta = _fit_poisson(past, start, index, promoted, half_life,
                                 ridge, theta)
        attack = theta[:n] + theta[-2] * promoted
        defence = theta[n:2 * n] + theta[-1] * promoted
        for code in clubs[season]:
            i = index[code]
            rows.append((t, code, attack[i], defence[i], theta[2 * n],
                         theta[2 * n + 1]))
    return pd.DataFrame(rows, columns=[
        't', 'team_code', 'attack', 'defence', 'intercept', 'home_adv'])


def _fit_poisson(games, now, index, promoted, half_life, ridge, theta):
    """ Penalised, weighted Poisson regression by Newton steps """
    n = len(index)
    team = games['team_code'].map(index).to_numpy()
    opponent = games['opponent_code'].map(index).to_numpy()
    age = (now - games['kickoff_time']).dt.total_seconds() / 86400
    weight = 0.5 ** (age.to_numpy() / half_life)
    rows = np.arange(len(games))
    # Attack, defence, intercept, home, promoted attack, promoted defence
    x = np.zeros((len(games), 2 * n + 4))
    x[rows, team] = 1
    x[rows, n + opponent] = 1
    x[:, 2 * n] = 1
    x[:, 2 * n + 1] = games['was_home'].astype(float)
    x[:, 2 * n + 2] = promoted[team]
    x[:, 2 * n + 3] = promoted[opponent]
    y = games['target'].to_numpy(float)
    penalty = np.full(2 * n + 4, ridge)
    penalty[2 * n:2 * n + 2] = 1e-6
    prior = np.zeros(2 * n + 4)
    # What promoted clubs have done on average: fewer goals, more conceded
    prior[2 * n + 2:] = [-0.25, 0.2]
    for _ in range(25):
        mu = np.exp(np.clip(x @ theta, -4, 3))
        gradient = x.T @ (weight * (y - mu)) - penalty * (theta - prior)
        hessian = (x * (weight * mu)[:, None]).T @ x + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        theta = theta + step
        if np.abs(step).max() < 1e-6:
            break
    return theta


def build(targets, states, deadlines, ratings, horizons=(1,)):
    """ Join each fixture with what was known `horizon` gameweeks earlier

    Args:
        targets (pd.DataFrame): Fixtures to predict, one row per player
        states (pd.DataFrame): Output of `player_states`
        deadlines (pd.DataFrame): Output of `deadline_features`
        ratings (pd.DataFrame): Output of `team_ratings`
        horizons (iterable): Gameweeks ahead, 1 for the next one

    Returns:
        (pd.DataFrame): `targets` with features, repeated for every horizon
    """
    targets = targets[[
        c for c in targets if not c.startswith('pre_')
        and c not in STATS + ['available', 'ban'] or c == 'core_points']]
    frames = []
    for horizon in horizons:
        df = targets[targets['gw'] >= horizon].copy()
        df['horizon'] = horizon
        # The deadline from which the prediction is made
        df['asof'] = df['t'] - horizon + 1
        df = _latest(df, states, before=True)
        df = _latest(df, deadlines, before=False)
        for side, prefix in [('team_code', 'team'),
                             ('opponent_code', 'opponent')]:
            # A gameweek without any match (2022-23 GW7) has no ratings, and
            # those of the next one use the same matches
            df = pd.merge_asof(
                df.sort_values('asof'),
                ratings.rename(columns={
                    't': 'asof', 'team_code': side,
                    'attack': f'{prefix}_attack',
                    'defence': f'{prefix}_defence'})
                [['asof', side, f'{prefix}_attack', f'{prefix}_defence'] +
                 (['intercept', 'home_adv'] if prefix == 'team' else [])]
                .sort_values('asof'),
                on='asof', by=side, direction='forward')
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    home = df['was_home'].astype(float)
    df['home'] = home
    df['team_xg'] = np.exp(
        df['intercept'] + df['home_adv'] * home +
        df['team_attack'] + df['opponent_defence'])
    df['opponent_xg'] = np.exp(
        df['intercept'] + df['home_adv'] * (1 - home) +
        df['opponent_attack'] + df['team_defence'])

    df['saves_x_opponent'] = df['saves_90_20'] * df['opponent_xg']

    # Days from the expected return to the match, negative if still out
    df['days_since_return'] = (
        (df['kickoff_time'].dt.normalize() - df['expected_back'])
        .dt.days.clip(-60, 60))
    # Bans end with the season, and shrink with every gameweek in between
    ahead = df['horizon'] - 1
    same_season = df['state_season'] == df['season']
    df['ban_due'] = sum(
        (df[ban].fillna(0) - ahead).clip(lower=0) * same_season
        for ban in ['ban_now', 'ban_left'])

    df['gws_since_played'] = (df['asof'] - df['last_played_t']).clip(upper=60)
    df['new_club'] = (df['state_team'] != df['team_code']).astype(float)
    df['new_season'] = (df['state_season'] != df['season']).astype(float)
    df['position_id'] = df['position'].map(
        {p: i for i, p in enumerate(POSITIONS)})
    df['n_fixtures'] = (
        df.groupby(['player_code', 't', 'horizon'])['fixture']
        .transform('size'))
    return df


def _latest(df, table, before):
    """ Attach the last row of `table` per player as of the deadline """
    table = table.rename(columns={'t': 'asof'}).sort_values('asof')
    return pd.merge_asof(
        df.sort_values('asof'), table, on='asof', by='player_code',
        allow_exact_matches=not before)


STATE_FEATURES = (
    [f'minutes_lag{i}' for i in range(1, 5)] +
    [f'{name}_{hl}' for hl in HALF_LIVES
     for name in ['minutes_share', 'play_rate', 'hour_rate']] +
    ['n_gws', 'gws_since_played', 'new_club', 'new_season'])
ABSENCE_FEATURES = (
    NEWS_FEATURES + ['days_since_return', 'ban_due', 'fit_unused_4'] +
    [f'fit_share_{hl}' for hl in FIT_HALF_LIVES])
FIXTURE_FEATURES = ['home', 'team_xg', 'opponent_xg', 'n_fixtures']
MINUTES_FEATURES = (
    ['position_id', 'gw', 'horizon', 'available'] + STATE_FEATURES +
    ABSENCE_FEATURES + RIVAL_FEATURES + FIXTURE_FEATURES)
MATCH_FEATURES = ['position_id', 'home', 'team_xg', 'opponent_xg']
MINUTES_SHARES = [f'minutes_share_{hl}' for hl in HALF_LIVES]


def _rates(*stats):
    return [f'{stat}_90_{hl}' for stat in stats for hl in HALF_LIVES[1:]]


ATTACK_FEATURES = (
    MATCH_FEATURES + MINUTES_SHARES + ['penalty_taker'] +
    _rates('xg', 'xa', 'goals', 'assists', 'ict', 'bps', 'core_points',
           'bonus'))
SAVES_FEATURES = ['opponent_xg', 'saves_x_opponent']
# Bonus points and cards per minute differ between substitutes and starters
BONUS_FEATURES = (
    MATCH_FEATURES + ['minutes_class'] + MINUTES_SHARES +
    _rates('bonus', 'bps', 'xg', 'xa', 'ict', 'saves', 'core_points'))
CARD_FEATURES = (
    MATCH_FEATURES + ['minutes_class'] + MINUTES_SHARES +
    _rates('yellow', 'dc_actions'))
DC_FEATURES = (
    MATCH_FEATURES + ['minutes_class'] +
    [f'dc_actions_90_{hl}' for hl in HALF_LIVES])
