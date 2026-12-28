"""Runs offline: python scraping/test_fotmob.py"""
import json
import os
import tempfile
from unittest import mock

import fotmob

PLAYED = {'id': '10', 'round': '1', 'status': {'finished': True}}
POSTPONED = {'id': '11', 'status': {'finished': True, 'cancelled': True}}
UPCOMING = {'id': '12', 'status': {'finished': False}}


class Response:
    def __init__(self, page=None, status_code=200):
        self.status_code = status_code
        data = json.dumps({'props': {'pageProps': page}})
        self.text = ('' if page is None else
                     f'<script id="__NEXT_DATA__" type="a">{data}</script>')


class Session:
    """ Answers the requests in order """
    def __init__(self, *responses):
        self.responses = list(responses)

    def get(self, *args, **kwargs):
        return self.responses.pop(0)


def league_page(matches, season='2022/2023'):
    return {'details': {'selectedSeason': season},
            'fixtures': {'allMatches': matches}}


def match_page(match_id='10'):
    def stats(**values):
        return [{'stats': {k: {'key': k, 'stat': {'value': v}}
                           for k, v in values.items()}}]
    return {
        'general': {
            'matchId': match_id, 'matchTimeUTCDate': '2022-08-05T19:00:00Z',
            'homeTeam': {'name': 'Palace'}, 'awayTeam': {'name': 'Arsenal'}},
        'content': {
            'playerStats': {
                '1': {'name': 'Scorer', 'optaId': '100', 'teamName': 'Arsenal',
                      'stats': stats(minutes_played=90, goals=1,
                                     expected_goals=0.4)},
                '2': {'name': 'No shot', 'optaId': '200',
                      'teamName': 'Palace', 'stats': stats(minutes_played=9)},
                '3': {'name': 'Unused', 'optaId': '300', 'teamName': 'Palace',
                      'stats': []}},
            'shotmap': {'shots': [{'expectedGoals': 0.4}]}}}


def raises(error, function, *args):
    try:
        function(*args)
    except error:
        return True
    return False


def test_finished_matches():
    page = league_page([PLAYED, POSTPONED, UPCOMING])
    assert fotmob.finished_matches(Session(Response(page)), 2022) == [PLAYED]
    # Another season's fixtures must not be saved under this one
    assert raises(fotmob.BadPage, fotmob.finished_matches,
                  Session(Response(page)), 2021)


def test_parse_match():
    assert len(fotmob.parse_match(match_page(), PLAYED)['players']) == 3
    assert raises(fotmob.BadPage, fotmob.parse_match, match_page('9'), PLAYED)
    empty = match_page()
    empty['content']['playerStats'] = None
    assert raises(fotmob.BadPage, fotmob.parse_match, empty, PLAYED)


def test_collect_and_table():
    league = Response(league_page([PLAYED]))
    with tempfile.TemporaryDirectory() as folder:
        # A failed match is left for the next run, which does not repeat it
        for session, failed in [
                (Session(league, Response(status_code=500)), 1),
                (Session(league, Response(match_page())), 0),
                (Session(league), 0)]:
            assert fotmob.collect_season(session, 2022, folder) == failed
            assert not session.responses
        assert os.listdir(f'{folder}/2022') == ['10.json.gz']

        df = fotmob.player_table(2022, folder)
        assert df['player_code'].tolist() == ['100', '200']
        assert df['xg'].tolist() == [0.4, 0]


def test_stops():
    matches = [{**PLAYED, 'id': str(i)} for i in range(9)]
    league = Response(league_page(matches))
    with tempfile.TemporaryDirectory() as folder:
        refused = Session(league, Response(status_code=429), Response())
        assert raises(fotmob.Refused, fotmob.collect_season, refused, 2022,
                      folder)
        assert len(refused.responses) == 1
        failing = Session(league, *[Response(status_code=500)] * 9)
        assert raises(fotmob.BadPage, fotmob.collect_season, failing, 2022,
                      folder)
        assert len(failing.responses) == 9 - fotmob.MAX_FAILURES


if __name__ == '__main__':
    with mock.patch('time.sleep'):
        for name, test in list(globals().items()):
            if name.startswith('test_'):
                test()
                print(f'{name}: ok')
