"""Write the predictions in the format of the FPL-Optimization app.

Predicts the next gameweeks, adds what each player of your squad sells for,
and writes enriched_expected_points_GW<next>.csv, which the app reads from its
data/projections folder.

Usage: python modeling/players/optimizer_export.py [--team-id 123456]
           [--optimizer ../FPL-Optimization] [--horizon 6]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from predict import get, predict_next

OUTPUT = 'data/predictions/optimizer'
POSITIONS = {1: 'GK', 2: 'DF', 3: 'MD', 4: 'FW'}


def selling_price(paid, now):
    """ FPL keeps half of the profit, rounded down. Prices in tenths """
    return paid + (now - paid) // 2 if now > paid else now


def squad_prices(players, picks, transfers, free_hits):
    """ What each player of the squad sells for

    Args:
        players (pd.DataFrame): The API's players, indexed by id
        picks (list): Ids of the players in the squad
        transfers (list): The API's transfers of the team
        free_hits (set): Gameweeks in which the free hit was played

    Returns:
        (dict): Selling price in tenths of a million for each id
    """
    # Players never transferred in were bought before the first deadline
    paid = players['now_cost'] - players['cost_change_start']
    paid = paid.loc[picks].to_dict()
    for transfer in sorted(transfers, key=lambda t: t['time']):
        # Free hit transfers are undone after the gameweek
        if (transfer['element_in'] in paid
                and transfer['event'] not in free_hits):
            paid[transfer['element_in']] = transfer['element_in_cost']
    return {p: selling_price(cost, players.at[p, 'now_cost'])
            for p, cost in paid.items()}


def fetch_squad(team_id, next_gw, players):
    """ The squad after the last deadline, as the app reads it

    Args:
        team_id (int): FPL team id, which changes every season
        next_gw (int): Gameweek of the next deadline
        players (pd.DataFrame): The API's players, indexed by id

    Returns:
        (dict): Output of `squad_prices`
    """
    print(f"Squad of team {team_id}: {get(f'entry/{team_id}')['name']}")
    chips = get(f'entry/{team_id}/history')['chips']
    free_hits = {c['event'] for c in chips if c['name'] == 'freehit'}
    # After a free hit the squad goes back to the one before
    gw = next_gw - 1 if next_gw - 1 not in free_hits else next_gw - 2
    picks = get(f'entry/{team_id}/event/{gw}/picks')['picks']
    return squad_prices(
        players, [pick['element'] for pick in picks],
        get(f'entry/{team_id}/transfers'), free_hits)


def unique_names(players):
    """ Web names, with the club added when players share one. The app finds
    players by name in its overrides and drawings. """
    names = players['web_name']
    club = names + ' (' + players['Team'] + ')'
    names = names.where(~names.duplicated(keep=False), club)
    full = players['first_name'] + ' ' + players['second_name']
    return names.where(~names.duplicated(keep=False), full)


def to_optimizer(predictions, players, squad):
    """ One row per player with the app's columns

    Args:
        predictions (pd.DataFrame): Output of `predict.predict`
        players (pd.DataFrame): The API's players, indexed by id, with the
            club's short name in Team
        squad (dict): Output of `squad_prices`

    Returns:
        (pd.DataFrame): Content of enriched_expected_points_GW<next>.csv
    """
    points, minutes = (
        predictions.pivot(index='element', columns='gw', values=values)
        for values in ('x_points', 'x_minutes'))
    # The app needs all of the squad, even players who left the league. A
    # club without a match in a gameweek scores nothing.
    ids = points.index.union(list(squad))
    points = points.reindex(ids).fillna(0).round(2)
    minutes = minutes.reindex(ids).fillna(0).round().astype(int)

    players = players.loc[ids]
    price = players['now_cost'] / 10
    sells_for = pd.Series(squad, dtype=float).reindex(ids) / 10
    table = pd.DataFrame({
        'Name': unique_names(players),
        'Position': players['element_type'].map(POSITIONS),
        'PRICE': price, 'xMins': minutes.iloc[:, 0]})
    # The app counts the columns with GW in their name to get the horizon
    table = table.join(points.add_prefix('GW'))
    table['Total'] = points.sum(axis=1).round(2)
    table['/£M'] = (table['Total'] / points.shape[1] / price).round(2)
    table['fpl_id'] = ids
    table['team_id'] = players['team']
    table['Team'] = players['Team']
    # Buying costs today's price, also for a player sold earlier in the plan
    table['purchase_price'] = price
    table['selling_price'] = sells_for.fillna(price)
    table['in_my_team'] = ids.isin(list(squad))
    # Free hit plans read the points and minutes of each gameweek from these
    table = table.join(points.add_suffix('_Pts'))
    table = table.join(minutes.add_suffix('_xMins'))
    return table.sort_values('Total', ascending=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--team-id', type=int,
                        help='FPL team id (default: team-id in info.json)')
    parser.add_argument('--optimizer', type=Path,
                        help='FPL-Optimization folder to write to '
                             f'(default: write to {OUTPUT})')
    parser.add_argument('--horizon', type=int, default=6,
                        help='gameweeks to predict (tested up to 6)')
    args = parser.parse_args()

    folder = Path(OUTPUT)
    if args.optimizer:
        folder = args.optimizer.expanduser() / 'data/projections'
        if not folder.is_dir():
            parser.error(f'{folder} does not exist')
    if args.team_id is None:
        with open('info.json') as f:
            args.team_id = json.load(f)['team-id']

    predictions, static, _, next_gw = predict_next(args.horizon)
    players = pd.DataFrame(static['elements']).set_index('id')
    clubs = {team['id']: team['short_name'] for team in static['teams']}
    players['Team'] = players['team'].map(clubs)
    squad = fetch_squad(args.team_id, next_gw, players)
    table = to_optimizer(predictions, players, squad)

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'enriched_expected_points_GW{next_gw}.csv'
    table.to_csv(path, index=False)
    mine = table[table['in_my_team']]
    print(mine[['Name', 'Position', 'Team', 'PRICE', 'selling_price',
                'xMins', f'GW{next_gw}', 'Total']].to_string(index=False))
    print(f'Saved {len(table)} players to {path}')


if __name__ == '__main__':
    main()
