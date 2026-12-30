"""pre_ columns were known at the deadline, post_ only after the match."""
import argparse
import difflib
import io
import json
import lzma
import os
import re
import subprocess
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

API = 'https://fantasy.premierleague.com/api'
ARCHIVE_URL = 'https://github.com/vaastav/Fantasy-Premier-League.git'
ARCHIVE = 'data/fpl_official/vaastav/archive'
# Four copies a day of FPL's player list since April 2021
NEWS_URL = 'https://github.com/Randdalf/fplcache.git'
NEWS_ARCHIVE = 'data/fpl_official/fplcache'
OUTPUT = 'data/player_history'
OFFICIAL = os.path.join(OUTPUT, 'official')

POSITIONS = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}

# FPL set its deadline at most 90 minutes before the first kickoff.
DEADLINE_MARGIN = pd.Timedelta(minutes=90)
# Share of players whose season total must equal the total up to the previous
# gameweek for a snapshot to count as taken between the two gameweeks.
SNAPSHOT_MATCH = 0.99
MAX_NEWS_AGE = pd.Timedelta(days=2)

# Post-match FPL columns: archive name -> output name
FPL_POST = {
    'total_points': 'points', 'minutes': 'minutes', 'starts': 'starts',
    'goals_scored': 'goals', 'assists': 'assists',
    'clean_sheets': 'clean_sheets', 'goals_conceded': 'goals_conceded',
    'own_goals': 'own_goals', 'penalties_saved': 'penalties_saved',
    'penalties_missed': 'penalties_missed', 'yellow_cards': 'yellow_cards',
    'red_cards': 'red_cards', 'saves': 'saves', 'bonus': 'bonus',
    'bps': 'bps', 'influence': 'influence', 'creativity': 'creativity',
    'threat': 'threat', 'ict_index': 'ict_index', 'expected_goals': 'xg',
    'expected_assists': 'xa', 'expected_goals_conceded': 'xgc',
    'defensive_contribution': 'defensive_contribution',
    'clearances_blocks_interceptions': 'clearances_blocks_interceptions',
    'recoveries': 'recoveries', 'tackles': 'tackles',
}
SNAPSHOT_COLUMNS = {
    'ep_next': 'ep_next', 'form': 'form', 'points_per_game': 'points_per_game',
    'status': 'status', 'chance_of_playing_next_round': 'chance_of_playing',
    'penalties_order': 'penalties_order', 'news': 'news',
    'news_added': 'news_added',
}
FBREF_POST = {
    'Min': 'minutes', 'Expected xG': 'xg', 'Expected npxG': 'npxg',
    'Expected xA': 'xa', 'Performance Sh': 'shots',
    'Performance SoT': 'shots_on_target', 'Unnamed: 22_level_0 KP': 'key_passes',
    'SCA SCA': 'shot_creating_actions', 'Touches Att Pen': 'touches_in_box',
}
TEAM_NAMES = {
    'Cardiff City': 'Cardiff', 'Leeds United': 'Leeds',
    'Leicester City': 'Leicester', 'Manchester City': 'Man City',
    'Manchester Utd': 'Man Utd', 'Manchester United': 'Man Utd',
    'Newcastle Utd': 'Newcastle', 'Newcastle United': 'Newcastle',
    'Norwich City': 'Norwich', 'Sheffield United': 'Sheffield Utd',
    'Stoke City': 'Stoke', 'Swansea City': 'Swansea', 'Tottenham': 'Spurs',
    'West Bromwich Albion': 'West Brom', 'Wolverhampton Wanderers': 'Wolves',
}
# Names no rule can link: source name -> FPL name
NAME_ALIASES = {'Franck Zambo': 'André-Frank Zambo Anguissa'}
SIDE = ['season', 'fixture', 'was_home']


# Archive access

def git(*args, folder=ARCHIVE):
    return subprocess.run(
        ['git', '-C', folder, *args], check=True, capture_output=True).stdout


def prepare_archive(url, folder, update):
    """Clone an archive's history without the file contents."""
    if not os.path.exists(os.path.join(folder, '.git')):
        subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout',
                        url, folder], check=True)
    elif update:
        git('fetch', 'origin', folder=folder)
        git('update-ref', 'HEAD', 'origin/HEAD', folder=folder)


def download(blobs, folder=ARCHIVE):
    """Fetch many file versions in one request."""
    git('-c', 'fetch.negotiationAlgorithm=noop', 'fetch', 'origin', '--no-tags',
        '--no-write-fetch-head', '--filter=blob:none', *blobs, folder=folder)


def prefetch(ref, seasons):
    """Download every file version the build reads in one request."""
    paths = ['data/master_team_list.csv']
    for season in seasons:
        paths += [f'data/{season}/{x}' for x in (
            'players_raw.csv', 'teams.csv', 'gws/merged_gw.csv')]
    log = git('log', '--format=', '--raw', '--no-abbrev', '--no-renames', ref,
              '--', *[p for p in paths if p.endswith('players_raw.csv')])
    blobs = {line.split()[3] for line in log.decode().splitlines()}
    tree = git('ls-tree', ref, *paths).decode()
    blobs |= {line.split()[2] for line in tree.splitlines()}
    download(sorted(blobs - {'0' * 40}))


def read_archive(ref, path):
    raw = git('show', f'{ref}:{path}')
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        text = raw.decode('latin-1')
    return pd.read_csv(io.StringIO(text), low_memory=False)


# FPL data

def get_api(path):
    response = requests.get(f'{API}/{path}/', timeout=30)
    response.raise_for_status()
    return response.json()


def fetch_official(ref, season):
    """Save the finished gameweeks the archive lacks for the current season."""
    data = get_api('bootstrap-static')
    if data['events'][0]['deadline_time'][:4] != season[:4]:
        print('The FPL site is not on season', season)
        return
    archived = read_archive(ref, f'data/{season}/gws/merged_gw.csv').GW.max()
    # data_checked: bonus points and corrections are final
    wanted = [e['id'] for e in data['events']
              if e['data_checked'] and e['id'] > archived]
    players = pd.DataFrame(data['elements'])
    with ThreadPoolExecutor(8) as pool:
        details = pool.map(lambda i: get_api(f'element-summary/{i}'), players.id)
        rows = [row for detail in details for row in detail['history']]
    gws = pd.DataFrame(rows)
    gws = gws[gws['round'].isin(wanted)].assign(GW=lambda x: x['round'])
    os.makedirs(OFFICIAL, exist_ok=True)
    compression = {'method': 'gzip', 'mtime': 0}
    gws.to_csv(f'{OFFICIAL}/{season}_gameweeks.csv.gz', index=False,
               compression=compression)
    columns = ['id', 'code', 'first_name', 'second_name', 'web_name',
               'element_type', 'team', 'team_code']
    players[columns].to_csv(f'{OFFICIAL}/{season}_players.csv.gz', index=False,
                            compression=compression)
    print('Official FPL site: gameweeks', wanted)


def load_season(ref, season):
    """One row per player and fixture for a season."""
    path = f'data/{season}'
    gws = read_archive(ref, f'{path}/gws/merged_gw.csv')
    players = read_archive(ref, f'{path}/players_raw.csv')
    if os.path.exists(f'{OFFICIAL}/{season}_gameweeks.csv.gz'):
        recent = pd.read_csv(f'{OFFICIAL}/{season}_gameweeks.csv.gz')
        gws = pd.concat([gws, recent[recent.GW > gws.GW.max()]], ignore_index=True)
        latest = pd.read_csv(f'{OFFICIAL}/{season}_players.csv.gz')
        players = pd.concat([players, latest[~latest.id.isin(players.id)]],
                            ignore_index=True)
    listed = git('ls-tree', '--name-only', ref, f'{path}/').decode().split()
    if f'{path}/teams.csv' in listed:
        teams = read_archive(ref, f'{path}/teams.csv').set_index('id')['name']
    else:
        teams = read_archive(ref, 'data/master_team_list.csv')
        teams = teams[teams.season == season].set_index('team').team_name
    team_codes = players.drop_duplicates('team').set_index('team').team_code

    # A postponed match can appear twice: keep the date it was played.
    gws = gws.sort_values(['GW', 'kickoff_time'], kind='stable')
    gws = gws.drop_duplicates(['element', 'fixture'], keep='last')
    gws['kickoff_time'] = pd.to_datetime(gws.kickoff_time, utc=True)
    gws['was_home'] = gws.was_home.astype(str).eq('True')

    # The archive's own team column is the player's latest club, so take the
    # club from the fixture: it is the one the other side played against.
    clubs = gws.groupby(['fixture', 'was_home']).opponent_team.first()
    side = pd.MultiIndex.from_arrays([gws.fixture, ~gws.was_home])
    gws['team_id'] = clubs.reindex(side).to_numpy()

    players = players[players.element_type.isin(POSITIONS)].set_index('id')
    gws = gws[gws.element.isin(players.index)]
    info = players.loc[gws.element]
    out = pd.DataFrame({
        'season': season,
        'gw': gws.GW.to_numpy(),
        'fixture': gws.fixture.to_numpy(),
        'kickoff_time': gws.kickoff_time.to_numpy(),
        'player_code': info.code.to_numpy(),
        'element': gws.element.to_numpy(),
        'name': (info.first_name + ' ' + info.second_name).to_numpy(),
        'web_name': info.web_name.to_numpy(),
        'position': info.element_type.map(POSITIONS).to_numpy(),
        'team': gws.team_id.map(teams).to_numpy(),
        'team_code': gws.team_id.map(team_codes).to_numpy(),
        'opponent': gws.opponent_team.map(teams).to_numpy(),
        'opponent_code': gws.opponent_team.map(team_codes).to_numpy(),
        'was_home': gws.was_home.to_numpy(),
        'pre_price': gws.value.to_numpy() / 10,
        'pre_selected': gws.selected.to_numpy(),
        'pre_transfers_in': gws.transfers_in.to_numpy(),
        'pre_transfers_out': gws.transfers_out.to_numpy(),
    })
    for column, name in FPL_POST.items():
        out['post_' + name] = (pd.to_numeric(gws[column]).to_numpy()
                               if column in gws else np.nan)
    home, away = gws.team_h_score.to_numpy(), gws.team_a_score.to_numpy()
    out['post_team_goals'] = np.where(gws.was_home, home, away)
    out['post_opponent_goals'] = np.where(gws.was_home, away, home)
    # ep_this as scraped after the gameweek: not safe as a feature.
    xp = pd.to_numeric(gws['xP']) if 'xP' in gws else pd.Series(np.nan, gws.index)
    empty = xp.fillna(0).eq(0).groupby(gws.GW).transform('all')
    out['post_ep_scraped_after'] = xp.mask(empty).to_numpy()
    return out


def load_snapshots(ref, season, history):
    """What FPL published before each deadline, from the archive's history.

    A version of players_raw.csv is used for a gameweek only if it was
    committed before the deadline and its season totals equal the points
    scored up to the previous gameweek. The second archive's copies replace
    these where it has one, since they are taken closer to the deadline.
    """
    path = f'data/{season}/players_raw.csv'
    deadlines = history.groupby('gw').kickoff_time.min() - DEADLINE_MARGIN
    totals = history.pivot_table(
        index='element', columns='gw', values='post_points', aggfunc='sum')
    totals = totals.fillna(0).cumsum(axis=1)
    previous = dict(zip(deadlines.index[1:], deadlines.index[:-1]))

    snapshots = {}
    log = git('log', '--reverse', '--format=%H %cI', ref, '--', path)
    for line in log.decode().splitlines():
        commit, date = line.split()
        date = pd.to_datetime(date, utc=True)
        upcoming = deadlines[deadlines > date]
        if upcoming.empty:
            continue
        gw, deadline = upcoming.index[0], upcoming.iloc[0]
        players = read_archive(commit, path).set_index('id')
        players = players[players.element_type.isin(POSITIONS)]
        if gw in previous:
            before = totals[previous[gw]].reindex(players.index).fillna(0)
            if players.total_points.eq(before).mean() < SNAPSHOT_MATCH:
                continue
        # the latest one before the deadline wins
        snapshots[gw] = to_snapshot(players, gw, deadline - date)
    snapshots.update(load_news_archive(deadlines))
    if not snapshots:
        return pd.DataFrame(columns=['gw', 'element'])
    return pd.concat(snapshots.values(), ignore_index=True)


def to_snapshot(players, gw, age):
    """The columns known before the deadline of `gw`, one row per player."""
    snapshot = pd.DataFrame({'gw': gw, 'element': players.index})
    for column, name in SNAPSHOT_COLUMNS.items():
        values = (players[column].replace(['None', ''], np.nan).to_numpy()
                  if column in players else np.nan)
        snapshot['pre_' + name] = values
        if name not in ('status', 'news', 'news_added'):
            snapshot['pre_' + name] = pd.to_numeric(snapshot['pre_' + name])
    # The day is enough, and keeps the files small
    snapshot['pre_news_added'] = snapshot.pre_news_added.str[:10]
    # FPL publishes no forecast when no next gameweek is scheduled.
    if snapshot.pre_ep_next.fillna(0).eq(0).all():
        snapshot['pre_ep_next'] = np.nan
    snapshot['pre_snapshot_hours'] = round(age.total_seconds() / 3600, 1)
    return snapshot


def load_news_archive(deadlines):
    """Last copy of FPL's player list before each deadline, by gameweek."""
    listed = git('ls-tree', '-r', 'HEAD', 'cache/', folder=NEWS_ARCHIVE)
    copies = pd.DataFrame(
        [(line.split()[2], line.split()[3]) for line in
         listed.decode().splitlines() if line.endswith('.json.xz')],
        columns=['blob', 'path'])
    copies['date'] = pd.to_datetime(
        copies.path.str.extract(r'cache/(.+)\.json')[0],
        format='%Y/%m/%d/%H%M', utc=True)
    copies = copies.sort_values('date')
    wanted = {}
    for gw, deadline in deadlines.items():
        earlier = copies[copies.date < deadline]
        if len(earlier) and deadline - earlier.date.iloc[-1] < MAX_NEWS_AGE:
            wanted[gw] = earlier.iloc[-1]
    if not wanted:
        return {}
    download(sorted({copy.blob for copy in wanted.values()}), NEWS_ARCHIVE)

    snapshots = {}
    for gw, copy in wanted.items():
        data = json.loads(lzma.decompress(
            git('cat-file', 'blob', copy.blob, folder=NEWS_ARCHIVE)))
        # 2024-25 GW15: the copy already belongs to the gameweek after
        if [e['id'] for e in data['events'] if e['is_next']] != [gw]:
            continue
        players = pd.DataFrame(data['elements']).set_index('id')
        players = players[players.element_type.isin(POSITIONS)]
        snapshots[gw] = to_snapshot(players, gw, deadlines[gw] - copy.date)
    return snapshots


# Name matching

def tokens(name):
    name = str(name).replace('ø', 'o').replace('Ø', 'O').replace('ł', 'l')
    name = name.replace('Ł', 'L').replace('ß', 'ss').replace('æ', 'ae')
    name = name.replace('đ', 'd').replace('Đ', 'D').replace('ı', 'i')
    name = unicodedata.normalize('NFKD', name.replace('&#039;', "'"))
    name = ''.join(c for c in name if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9 ]", ' ', name.replace("'", '')).split()


def similarity(source, full, web):
    """1 for the same name, 0.95 when one contains the other, else fuzzy."""
    source = NAME_ALIASES.get(source, source)
    source, full, web = tokens(source), tokens(full), tokens(web)
    if source == full:
        return 1.0
    if (set(source) <= set(full) or set(full) <= set(source)
            or source == web or (web and set(web) <= set(source))):
        return 0.95
    return max(difflib.SequenceMatcher(None, ' '.join(source), ' '.join(x)).ratio()
               for x in (full, web))


def match_names(source, history):
    """Tie each source name to one FPL player within a season.

    Args:
        source: rows with SIDE, name and, when known, minutes.
        history: FPL rows.

    Only players on the same side of the same matches are compared. A pair is
    kept when the FPL player featured in the source player's matches and
    either the names agree or the minutes identify the player.
    """
    played = history.loc[history.post_minutes > 0, SIDE + [
        'player_code', 'name', 'web_name', 'post_minutes']]
    pairs = source.rename(columns={'name': 'source_name'}).merge(played, on=SIDE)
    pairs['close'] = (pairs.minutes - pairs.post_minutes).abs() <= 3
    pairs = pairs.groupby(['season', 'source_name', 'player_code']).agg(
        name=('name', 'first'), web_name=('web_name', 'first'),
        together=('fixture', 'size'), minutes_agree=('close', 'mean')).reset_index()
    rows = source.groupby(['season', 'name']).size()
    pairs['matches'] = rows.reindex(
        pd.MultiIndex.from_frame(pairs[['season', 'source_name']])).to_numpy()
    pairs['overlap'] = pairs.together / pairs.matches
    pairs['similarity'] = [similarity(*x) for x in zip(
        pairs.source_name, pairs.name, pairs.web_name)]

    known = source.minutes.notna().any()
    evidence = pairs.overlap * (pairs.minutes_agree if known else 1)
    if not known:
        pairs['minutes_agree'] = np.nan
    pairs['method'] = np.select(
        [(pairs.similarity >= 0.95) & (pairs.overlap >= 0.75),
         (pairs.similarity >= 0.6) & (evidence >= 0.9),
         known & (evidence >= 0.9) & (pairs.together >= 8)],
        ['name', 'similar name', 'minutes only'], '')
    pairs['score'] = pairs.similarity + evidence
    pairs = pairs[pairs.method != ''].sort_values('score', ascending=False)
    # One to one: best pair first.
    kept, used = [], set()
    for row in pairs.itertuples():
        a, b = (row.season, row.source_name), (row.season, row.player_code)
        if ('s', a) not in used and ('p', b) not in used:
            used.update([('s', a), ('p', b)])
            kept.append(row.Index)
    return pairs.loc[kept].drop(columns='score')


def add_fixture_ids(source, history):
    """Look up the FPL fixture id from the season and the two clubs."""
    home = history[history.was_home].drop_duplicates(['season', 'fixture'])
    ids = home.set_index(['season', 'team', 'opponent']).fixture
    clubs = pd.MultiIndex.from_arrays([
        source.season, source.squad_h.replace(TEAM_NAMES),
        source.squad_a.replace(TEAM_NAMES)])
    source = source.assign(fixture=ids.reindex(clubs).to_numpy())
    return source.dropna(subset=['fixture']).astype({'fixture': int})


def season_of(dates):
    """A season runs from August to July."""
    start = dates.dt.year - (dates.dt.month < 8)
    return start.astype(str) + '-' + (start % 100 + 1).astype(str).str.zfill(2)


def merge_source(history, stats, source, prefix, report):
    """Attach a source's stats to the FPL rows through the matched names."""
    names = match_names(source, history)
    report.append(names.assign(source=prefix))
    link = names[['season', 'source_name', 'player_code']]
    stats = stats.merge(link, left_on=['season', 'name'],
                        right_on=['season', 'source_name'])
    stats = stats.drop(columns=['name', 'source_name'])
    return history.merge(stats, on=SIDE + ['player_code'], how='left')


def add_fbref(history, report):
    use = ['Player', 'home', 'date', 'squad_h', 'squad_a']
    players = pd.read_csv('data/fbref/games_players.csv',
                          usecols=use + list(FBREF_POST))
    lineups = pd.read_csv('data/fbref/games_lineup.csv', usecols=use + ['Starter'])
    # Two matches can hold the same player twice only through a scraping slip.
    players = players.drop_duplicates(use).merge(
        lineups.drop_duplicates(use), on=use, how='left')
    players['season'] = season_of(pd.to_datetime(players.date))
    players['was_home'] = players.home == 1
    players = add_fixture_ids(players, history).rename(columns={'Player': 'name'})
    names = {k: 'post_fbref_' + v for k, v in FBREF_POST.items()}
    names['Starter'] = 'post_fbref_starts'
    stats = players[SIDE + ['name'] + list(names)].rename(columns=names)
    source = players[SIDE + ['name']].assign(minutes=players.Min)
    return merge_source(history, stats, source, 'fbref', report)


def add_understat(history, report):
    folders = sorted(os.listdir('data/understat'))
    files = [f'data/understat/{x}/shots.csv' for x in folders]
    shots = pd.concat([pd.read_csv(f) for f in files if re.search(r'/\d{4}-', f)
                       and os.path.exists(f)]).drop_duplicates('id')
    shots = shots.rename(columns={'h_team': 'squad_h', 'a_team': 'squad_a'})
    shots['season'] = shots.season.astype(str) + '-' + (
        shots.season % 100 + 1).astype(str).str.zfill(2)
    shots['was_home'] = shots.h_a == 'h'
    shots = add_fixture_ids(shots, history)
    shots = shots[shots.result != 'OwnGoal']

    shooters = shots.assign(
        name=shots.player, post_understat_xg=shots.xG,
        post_understat_npxg=shots.xG.where(shots.situation != 'Penalty', 0),
        post_understat_shots=1)
    creators = shots.dropna(subset=['player_assisted'])
    creators = creators.assign(name=creators.player_assisted,
                               post_understat_xa=creators.xG,
                               post_understat_key_passes=1)
    stats = pd.concat([shooters, creators])
    columns = [c for c in stats if c.startswith('post_understat_')]
    stats = stats.groupby(SIDE + ['name'])[columns].sum().reset_index()
    source = stats[SIDE + ['name']].assign(minutes=np.nan)
    history = merge_source(history, stats, source, 'understat', report)

    # Players without a shot are absent from the source. That means zero in a
    # covered match, unless someone on that side could not be matched.
    matched = report[-1][['season', 'source_name']].assign(ok=True)
    known = stats.merge(matched, left_on=['season', 'name'],
                        right_on=['season', 'source_name'], how='left')
    complete = known.ok.notna().groupby([known[c] for c in SIDE]).all()
    side = pd.MultiIndex.from_frame(history[SIDE])
    fill = complete.reindex(side).fillna(False).to_numpy(dtype=bool)
    fill &= (history.post_minutes > 0).to_numpy()
    linked = history[columns[0]].notna().to_numpy()
    # A linked player's zero is certain even if a team mate is unmatched.
    codes = report[-1][['season', 'player_code']].apply(tuple, axis=1)
    has_link = history[['season', 'player_code']].apply(tuple, axis=1).isin(set(codes))
    covered = pd.Series(side.isin(complete.index), history.index)
    fill |= (covered & has_link & (history.post_minutes > 0)).to_numpy() | linked
    for column in columns:
        history.loc[fill, column] = history.loc[fill, column].fillna(0)
    return history


# Gameweek table

def to_gameweeks(fixtures):
    """Sum the fixtures of a gameweek: two rows become one in a double."""
    keys = ['season', 'gw', 'player_code']
    fixtures = fixtures.sort_values(keys + ['kickoff_time'], kind='stable')
    venue = np.where(fixtures.was_home, ' (H)', ' (A)')
    fixtures = fixtures.assign(opponents=fixtures.opponent + venue)
    first = ['element', 'name', 'web_name', 'position', 'team', 'team_code']
    pre = [c for c in fixtures if c.startswith('pre_')]
    post = [c for c in fixtures if c.startswith('post_')
            and c != 'post_ep_scraped_after']
    groups = fixtures.groupby(keys, sort=False)
    out = groups[first].first()
    out['n_fixtures'] = groups.size()
    out['n_home'] = groups.was_home.sum().astype(int)
    out['opponents'] = groups.opponents.agg(' + '.join)
    out['first_kickoff'] = groups.kickoff_time.first()
    out = out.join(groups[pre].first())
    # min_count keeps a gap when any of the fixtures lacks the stat
    sums = groups[post].sum(min_count=1)
    gaps = fixtures[post].isna().groupby([fixtures[k] for k in keys]).any()
    out = out.join(sums.mask(gaps.reindex(sums.index)))
    out['post_ep_scraped_after'] = groups.post_ep_scraped_after.first()
    return out.reset_index()


def coverage(gameweeks):
    played = gameweeks[gameweeks.post_minutes > 0]
    keys = ['season', 'gw']
    out = gameweeks.groupby(keys).agg(
        players=('player_code', 'size'),
        double_fixtures=('n_fixtures', lambda x: int((x > 1).sum())),
        snapshot_hours=('pre_snapshot_hours', 'median'))
    out['ep_next_share'] = gameweeks.pre_ep_next.notna().groupby(
        [gameweeks[k] for k in keys]).mean()
    for name, column in [('fpl_xg', 'post_xg'), ('fbref', 'post_fbref_minutes'),
                         ('understat', 'post_understat_xg')]:
        out[f'{name}_share_of_played'] = played[column].notna().groupby(
            [played[k] for k in keys]).mean()
    return out.round(3).reset_index()


def save(table, folder):
    os.makedirs(os.path.join(OUTPUT, folder), exist_ok=True)
    for season, rows in table.groupby('season'):
        # A fixed mtime keeps unchanged seasons byte identical in git.
        rows.to_csv(os.path.join(OUTPUT, folder, f'{season}.csv.gz'), index=False,
                    compression={'method': 'gzip', 'mtime': 0})


def check(fixtures, gameweeks):
    assert not fixtures.duplicated(['season', 'fixture', 'player_code']).any()
    assert not gameweeks.duplicated(['season', 'gw', 'player_code']).any()
    assert not gameweeks.duplicated(['season', 'gw', 'element']).any()
    assert fixtures[['team', 'opponent', 'position', 'name']].notna().all().all()
    assert (fixtures.team != fixtures.opponent).all()
    assert fixtures.post_points.sum() == gameweeks.post_points.sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--update', action='store_true',
                        help='fetch the latest archives first')
    parser.add_argument('--live', action='store_true',
                        help='add finished gameweeks from the FPL site')
    parser.add_argument('--ref', default='HEAD', help='archive commit to use')
    args = parser.parse_args()

    prepare_archive(ARCHIVE_URL, ARCHIVE, args.update)
    prepare_archive(NEWS_URL, NEWS_ARCHIVE, args.update)
    ref = git('rev-parse', args.ref).decode().strip()
    print('Archive commit', ref)
    listed = git('ls-tree', '--name-only', ref, 'data/').decode().split()
    seasons = [x[5:] for x in listed if re.fullmatch(r'data/\d{4}-\d{2}', x)]

    prefetch(ref, seasons)
    if args.live:
        fetch_official(ref, seasons[-1])

    tables = []
    for season in seasons:
        history = load_season(ref, season)
        history = history.merge(load_snapshots(ref, season, history),
                                on=['gw', 'element'], how='left')
        if season == '2019-20':
            # The archive counts the weeks lost to Covid: 39-47 are GW 30-38.
            history['gw'] = history.gw.where(history.gw < 39, history.gw - 9)
        tables.append(history)
        print(season, len(history), 'rows')
    fixtures = pd.concat(tables, ignore_index=True)

    report = []
    fixtures = add_fbref(fixtures, report)
    fixtures = add_understat(fixtures, report)
    lead = [c for c in fixtures if not c.startswith(('pre_', 'post_'))]
    fixtures = fixtures[lead + [c for c in fixtures if c.startswith('pre_')]
                        + [c for c in fixtures if c.startswith('post_')]]
    fixtures = fixtures.sort_values(['season', 'gw', 'fixture', 'player_code'])
    gameweeks = to_gameweeks(fixtures)
    check(fixtures, gameweeks)

    save(fixtures, 'fixtures')
    save(gameweeks, 'gameweeks')
    coverage(gameweeks).to_csv(os.path.join(OUTPUT, 'coverage.csv'), index=False)
    pd.concat(report)[[
        'source', 'season', 'source_name', 'player_code', 'name', 'matches',
        'overlap', 'minutes_agree', 'similarity', 'method',
    ]].sort_values(['source', 'season', 'source_name']).round(3).to_csv(
        os.path.join(OUTPUT, 'name_matches.csv'), index=False)
    print(len(fixtures), 'fixture rows,', len(gameweeks), 'gameweek rows')


if __name__ == '__main__':
    main()
