"""Naming uses a separate deterministic stream, never biological state."""
import random

import pytest

from mochi.terrarium.names import generated_name, validate_name
from mochi.terrarium.protocol import parse_player_command


def test_generated_names_are_repeatable_varied_and_do_not_consume_global_rng():
    before = random.getstate()
    names = [generated_name(seed, 'mochi-1') for seed in range(100)]
    assert len(set(names)) > 90
    assert names == [generated_name(seed, 'mochi-1') for seed in range(100)]
    assert random.getstate() == before
    for name in names:
        assert name.isalpha() and name[0].isupper()
        validate_name(name)
    assert generated_name(42, 'mochi-1', [names[42]]) != names[42]


@pytest.mark.parametrize('name', ['', '   ', 'a\nb', '[b]Mochi[/b]', 'a' * 25, 12, None])
def test_invalid_names_rejected_at_command_boundary(name):
    with pytest.raises(ValueError):
        parse_player_command({'command': 'rename_mochling', 'mochling_id': 'mochi-1', 'name': name})


def test_unicode_name_and_explicit_target():
    cmd = parse_player_command({'command': 'rename_mochling', 'mochling_id': 'mochi-2', 'name': 'Žůla-ri'})
    assert cmd.name == 'Žůla-ri'
    with pytest.raises(ValueError):
        parse_player_command({'command': 'rename_mochling', 'name': 'Noru'})
