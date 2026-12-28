"""FotMob's optaId is FPL's player code, so no name matching is needed."""
import argparse
import gzip
import json
import os
import re
import sys
import time
from datetime import date

import pandas as pd
import requests

SITE = 'https://www.fotmob.com'
LEAGUE = f'{SITE}/leagues/47/fixtures/premier-league'
OUTPUT = 'data/fotmob'
# Earlier seasons have no expected goals.
FIRST_YEAR = 2020

PAUSE = 2
PAUSE_AFTER_FAILURE = 20
MAX_FAILURES = 5
REFUSED = {401, 403, 429}

PAGE_DATA = re.compile(r'id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)
PLAYER_COLUMNS = {
    'opta': 'player_code', 'name': 'name', 'team': 'team',
    'minutes_played': 'minutes', 'goals': 'goals', 'assists': 'assists',
    'expected_goals': 'xg', 'expected_goals_non_penalty': 'npxg',
    'expected_assists': 'xa', 'total_shots': 'shots',
    'chances_created': 'chances_created',
}


class Refused(Exception):
    """ FotMob does not want the request, so stop instead of retrying """


class BadPage(Exception):
    """ The page did not load or does not hold what was asked for """


def get_page(session, url, **params):
    """ Read the data embedded in a FotMob page

    Args:
        session (requests.Session): Connection to reuse
        url (str): Address of the page
        params: Query parameters

    Returns:
        (dict): Page properties
    """
    try:
        res = session.get(url, params=params, timeout=40)
    except requests.RequestException as error:
        raise BadPage(f'{url}: {error}') from error
    if res.status_code in REFUSED:
        raise Refused(f'{url}: HTTP {res.status_code}')
    if res.status_code != 200:
        raise BadPage(f'{url}: HTTP {res.status_code}')
    data = PAGE_DATA.search(res.text)
    if data is None:
        raise BadPage(f'{url}: no embedded data')
    try:
        return json.loads(data[1])['props']['pageProps']
    except (ValueError, KeyError) as error:
        raise BadPage(f'{url}: unexpected embedded data') from error


def finished_matches(session, year):
    """ List the matches already played in a season

    Args:
        session (requests.Session): Connection to reuse
        year (int): Year in which the season starts

    Returns:
        (list): Matches, as FotMob describes them
    """
    season = f'{year}/{year + 1}'
    page = get_page(session, LEAGUE, season=season.replace('/', '-'))
    try:
        # FotMob may answer an unknown season with the current one.
        selected = page['details']['selectedSeason']
        matches = page['fixtures']['allMatches']
    except (KeyError, TypeError) as error:
        raise BadPage(f'{season}: no fixture list') from error
    if selected != season:
        raise BadPage(f'{season}: got the fixtures of {selected}')
    return [
        match for match in matches
        if match['status'].get('finished')
        and not match['status'].get('cancelled')]


def parse_match(page, match):
    """ Keep the player stats and shots of a match page

    Args:
        page (dict): Page properties
        match (dict): Entry of the fixture list

    Returns:
        (dict): Match details, players and shots
    """
    try:
        general, content = page['general'], page['content']
        if str(general['matchId']) != str(match['id']):
            raise BadPage(f"{match['id']}: got match {general['matchId']}")
        players = []
        for player_id, player in (content.get('playerStats') or {}).items():
            stats = {
                stat['key']: stat.get('stat', {}).get('value')
                for group in player['stats']
                for stat in group['stats'].values() if stat.get('key')}
            players.append({
                'id': player_id, 'opta': player.get('optaId'),
                'name': player['name'], 'team': player.get('teamName'),
                'gk': player.get('isGoalkeeper'), **stats})
        shots = (content.get('shotmap') or {}).get('shots') or []
        parsed = {
            'id': match['id'], 'utc': general['matchTimeUTCDate'],
            'round': match.get('round'), 'home': general['homeTeam']['name'],
            'away': general['awayTeam']['name'], 'players': players,
            'shots': shots}
    except (KeyError, TypeError, AttributeError) as error:
        raise BadPage(f"{match['id']}: unexpected page: {error!r}") from error
    # Nothing is saved, so the match is tried again on the next run.
    if not players or not shots:
        raise BadPage(f"{match['id']}: no player stats or shots yet")
    return parsed


def save_match(parsed, path):
    """ Write in one step, so that an interrupted run leaves no broken file """
    with gzip.open(f'{path}.tmp', 'wt', encoding='utf-8') as file:
        json.dump(parsed, file)
    os.replace(f'{path}.tmp', path)


def collect_season(session, year, output=OUTPUT):
    """ Save every finished match of a season that is not on disk yet

    Args:
        session (requests.Session): Connection to reuse
        year (int): Year in which the season starts
        output (str): Folder to save to

    Returns:
        (int): Matches that could not be saved
    """
    folder = os.path.join(output, str(year))
    os.makedirs(folder, exist_ok=True)
    missing = [
        (match, path) for match in finished_matches(session, year)
        if not os.path.exists(
            path := os.path.join(folder, f"{match['id']}.json.gz"))]
    print(f'{year}: {len(missing)} matches to collect', flush=True)

    failed = in_a_row = 0
    for match, path in missing:
        time.sleep(PAUSE)
        try:
            page = get_page(session, f"{SITE}/match/{match['id']}")
            save_match(parse_match(page, match), path)
            in_a_row = 0
        except BadPage as error:
            print(f'Skipped {error}', file=sys.stderr, flush=True)
            failed += 1
            in_a_row += 1
            if in_a_row == MAX_FAILURES:
                raise BadPage(f'{MAX_FAILURES} failures in a row') from error
            time.sleep(PAUSE_AFTER_FAILURE)
    return failed


def player_table(year, output=OUTPUT):
    """ Gather the saved matches of a season

    Args:
        year (int): Year in which the season starts
        output (str): Folder the matches were saved to

    Returns:
        (pd.DataFrame): One row per player and match played
    """
    rows = []
    folder = os.path.join(output, str(year))
    for name in sorted(os.listdir(folder)):
        if not name.endswith('.json.gz'):
            continue
        with gzip.open(os.path.join(folder, name), 'rt',
                       encoding='utf-8') as file:
            match = json.load(file)
        for player in match['players']:
            if player.get('minutes_played'):
                rows.append({
                    'match_id': match['id'], 'kickoff_time': match['utc'],
                    'round': match['round'], 'home': match['home'],
                    'away': match['away'],
                    **{new: player.get(old)
                       for old, new in PLAYER_COLUMNS.items()}})
    df = pd.DataFrame(rows, columns=[
        'match_id', 'kickoff_time', 'round', 'home', 'away',
        *PLAYER_COLUMNS.values()])
    # FotMob leaves out the stats a player did not register.
    stats = [c for c in PLAYER_COLUMNS.values()
             if c not in ('player_code', 'name', 'team')]
    df[stats] = df[stats].apply(pd.to_numeric).fillna(0)
    return df.sort_values(['kickoff_time', 'match_id', 'player_code'])


def main():
    today = date.today()
    current = today.year if today.month >= 8 else today.year - 1
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'years', nargs='*', type=int, default=[current],
        help='years in which the seasons start (default: the current season)')
    years = parser.parse_args().years
    if not all(FIRST_YEAR <= year <= current for year in years):
        parser.error(f'years must be from {FIRST_YEAR} to {current}')

    failed = 0
    with requests.Session() as session:
        for year in years:
            try:
                failed += collect_season(session, year)
            except (Refused, BadPage) as error:
                sys.exit(f'Stopped: {error}')
            player_table(year).to_csv(
                os.path.join(OUTPUT, f'{year}.csv.gz'), index=False)
    if failed:
        sys.exit(f'{failed} matches not saved. Run again to retry them.')


if __name__ == '__main__':
    main()
