"""Check the file written for the FPL-Optimization app.

Usage: python modeling/players/test_optimizer_export.py
"""
import pandas as pd

from optimizer_export import selling_price, squad_prices, to_optimizer


def players():
    """ Three players: two share a name, one has left the league """
    return pd.DataFrame({
        'id': [1, 2, 3], 'web_name': ['Palmer', 'Palmer', 'Gone'],
        'first_name': ['Cole', 'Alex', 'Al'],
        'second_name': ['Palmer', 'Palmer', 'Gone'],
        'element_type': [3, 1, 2], 'team': [6, 12, 6],
        'Team': ['CHE', 'IPS', 'CHE'], 'now_cost': [105, 40, 45],
        'cost_change_start': [5, 0, -5]}).set_index('id')


def test_selling_price():
    assert selling_price(100, 100) == 100
    assert selling_price(100, 101) == 100
    assert selling_price(100, 105) == 102
    assert selling_price(100, 95) == 95


def test_squad_prices():
    transfers = [
        {'element_in': 1, 'element_in_cost': 104, 'event': 9, 'time': 'c'},
        {'element_in': 1, 'element_in_cost': 101, 'event': 5, 'time': 'b'},
        {'element_in': 1, 'element_in_cost': 90, 'event': 3, 'time': 'a'}]
    # Bought before the season, then a fall in price
    assert squad_prices(players(), [1, 3], [], set()) == {1: 102, 3: 45}
    # The last purchase counts, without the free hit's
    assert squad_prices(players(), [1], transfers, {9}) == {1: 103}


def test_to_optimizer():
    predictions = pd.DataFrame({
        'element': [1, 1, 2], 'gw': [18, 19, 19],
        'x_points': [5.0, 6.0, 3.0], 'x_minutes': [80.0, 81.0, 90.0]})
    table = to_optimizer(
        predictions, players(), {1: 102, 3: 45}).set_index('fpl_id')
    assert table['Name'].to_dict() == {
        1: 'Palmer (CHE)', 2: 'Palmer (IPS)', 3: 'Gone'}
    assert [c for c in table if 'GW' in c] == ['GW18', 'GW19']
    # No match in GW18, and a squad player without predictions
    assert table.at[2, 'GW18'] == 0 and table.at[3, 'Total'] == 0
    assert table['selling_price'].to_dict() == {1: 10.2, 2: 4.0, 3: 4.5}
    assert table['purchase_price'].to_dict() == {1: 10.5, 2: 4.0, 3: 4.5}
    assert table['in_my_team'].to_dict() == {1: True, 2: False, 3: True}
    assert not table.isna().any().any()


if __name__ == '__main__':
    test_selling_price()
    test_squad_prices()
    test_to_optimizer()
    print('All checks passed')
