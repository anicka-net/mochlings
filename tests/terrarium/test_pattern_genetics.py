"""Heritable coat-pattern locus tests: recessive "starry" inheritance.

The pattern_type locus is an authored world-owned appearance mechanic: it
never enters perception, prompts or neural inputs, and grants no behaviour.
These tests pin the recessive expression rule, the deterministic Mendelian
hatch of "starry" from two carriers, backward-compatible save loading, and
the canonical seed-42 founder scenario. CPU only.
"""
import copy
import json
import random

import pytest

from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.genetics import (
    LOCUS_DEFAULTS,
    PATTERN_TYPES,
    Allele,
    Genome,
    LifeRecord,
)
from mochi.terrarium.population import create_founders
from mochi.terrarium.population_persistence import PopulationSaveManager


@pytest.fixture(scope='module')
def checkpoint_path():
    from mochi.checkpoints import LATEST_CHECKPOINT_ID, resolve_checkpoint
    return resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, allow_download=False)


def genome_with_pattern(*alleles):
    """Neutral founder genome whose pattern locus carries the given alleles."""
    genome = Genome.founder_genome(MochlingAppearance())
    genome.pattern_type = tuple(Allele(a) for a in alleles)
    return genome


def pattern_alleles(genome):
    return tuple(a.value for a in genome.locus('pattern_type'))


def expected_expression(alleles):
    """The authored recessive rule, stated independently of the implementation."""
    if alleles == ('starry', 'starry'):
        return 'starry'
    if 'starry' in alleles:
        return next(a for a in alleles if a != 'starry')
    return None  # both non-starry: either allele may be expressed


def test_starry_allele_is_recessive():
    # A single "starry" allele always loses to the other allele.
    assert genome_with_pattern('starry', 'striped').expressed_discrete(
        'pattern_type', random.Random(0)) == 'striped'
    assert genome_with_pattern('dappled', 'starry').expressed_discrete(
        'pattern_type', random.Random(0)) == 'dappled'
    # Only homozygous "starry" expresses "starry".
    assert genome_with_pattern('starry', 'starry').expressed_discrete(
        'pattern_type', random.Random(0)) == 'starry'
    # Carrier expression is deterministic and never "starry", whatever the rng.
    for draw in range(8):
        rng = random.Random(draw)
        assert genome_with_pattern('starry', 'saddle').expressed_discrete(
            'pattern_type', rng) == 'saddle'
        assert genome_with_pattern('striped', 'starry').expressed_discrete(
            'pattern_type', rng) == 'striped'
        assert genome_with_pattern('starry', 'starry').expressed_discrete(
            'pattern_type', rng) == 'starry'
    # Two non-starry alleles still express one of the two inherited alleles.
    for draw in range(8):
        assert genome_with_pattern('striped', 'saddle').expressed_discrete(
            'pattern_type', random.Random(100 + draw)) in ('striped', 'saddle')


def test_carrier_parents_hatch_starry_offspring_deterministically():
    # Two heterozygous carriers: neither expresses "starry" itself...
    parent_a = genome_with_pattern('starry', 'dappled')
    parent_b = genome_with_pattern('striped', 'starry')
    assert parent_a.expressed_discrete('pattern_type', random.Random(1)) == 'dappled'
    assert parent_b.expressed_discrete('pattern_type', random.Random(1)) == 'striped'
    # ...but across deterministic seeds their offspring include homozygous
    # "starry" children, and only those express "starry".
    starry_children = 0
    for seed in range(64):
        child = Genome.sample_child_genome(parent_a, parent_b, 'mochi-1',
                                           'mochi-2', random.Random(seed),
                                           allow_mutation=False)
        alleles = pattern_alleles(child)
        expressed = child.expressed_discrete('pattern_type', random.Random(1000 + seed))
        # Honest Mendelian inheritance: one allele from each parent, in order.
        assert alleles[0] in ('starry', 'dappled')
        assert alleles[1] in ('striped', 'starry')
        if expressed == 'starry':
            assert alleles == ('starry', 'starry')
            starry_children += 1
        else:
            assert 'starry' not in alleles or len(set(alleles)) == 2
            assert expressed in alleles
    assert starry_children >= 4  # ~1/4 of 64 deterministic draws


def test_founder_rng_sampling_produces_carriers_and_keeps_legacy_default():
    appearance = MochlingAppearance()
    # rng=None keeps the exact historical homozygous founder default.
    legacy = Genome.founder_genome(appearance)
    assert pattern_alleles(legacy) == ('dappled', 'dappled')
    # Weighted sampling stays inside the authored domain and, across
    # deterministic seeds, naturally includes recessive "starry" carriers
    # (while homozygous "starry" founders remain rare).
    carriers = 0
    for seed in range(200):
        genome = Genome.founder_genome(appearance,
                                       rng=random.Random(seed * 7919 + 13))
        alleles = pattern_alleles(genome)
        assert alleles[0] in PATTERN_TYPES and alleles[1] in PATTERN_TYPES
        carriers += 'starry' in alleles
    assert carriers >= 10


def test_old_dicts_without_pattern_type_default_to_dappled():
    # A pre-pattern-era genome dict (four original loci only) loads with the
    # safe homozygous default at the new locus.
    donor = Genome.founder_genome(MochlingAppearance())
    legacy_genome = {locus: [a.to_dict() for a in donor.locus(locus)]
                     for locus in ('coat_base', 'coat_accent',
                                   'metabolic_rate', 'fatigue_recovery')}
    restored_genome = Genome.from_dict(copy.deepcopy(legacy_genome))
    assert pattern_alleles(restored_genome) == ('dappled', 'dappled')
    # A life record built on such a genome round-trips unchanged.
    life = LifeRecord.from_dict({'parent_ids': [], 'generation': 0,
                                 'age_seconds': 60.0,
                                 'genome': copy.deepcopy(legacy_genome)})
    assert pattern_alleles(life.genome) == ('dappled', 'dappled')
    # An appearance dict without the field also restores "dappled".
    appearance_dict = MochlingAppearance().to_dict()
    del appearance_dict['pattern_type']
    assert MochlingAppearance.from_dict(appearance_dict).pattern_type == 'dappled'
    assert LOCUS_DEFAULTS['pattern_type'] == 'dappled'


def test_seed_42_founders_stay_dappled_while_other_seeds_vary(checkpoint_path):
    population = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path)
    for actor in population.actors:
        assert pattern_alleles(actor.life.genome) == ('dappled', 'dappled')
        assert actor.cognition.appearance.pattern_type == 'dappled'
    # Any other seed expresses the sampled locus exactly like ear/tail shape.
    seed_pairs = set()
    for seed in (43, 44, 45, 46):
        varied = create_founders(seed=seed, count=2, checkpoint_path=checkpoint_path)
        for actor in varied.actors:
            alleles = pattern_alleles(actor.life.genome)
            seed_pairs.add(alleles)
            expressed = actor.cognition.appearance.pattern_type
            expected = expected_expression(alleles)
            if expected is None:
                assert expressed in alleles
            else:
                assert expressed == expected
    assert len(seed_pairs) > 1  # non-42 seeds produce genuinely varied alleles


def _save(runtime, path, seed):
    return PopulationSaveManager.save_to_file(
        path, runtime, seed=seed, simulation_time=runtime.habitat.sim_clock,
        is_paused=False, speed_multiplier=1.0, last_applied_player_seq=0)


def test_pattern_type_round_trips_through_save_load(checkpoint_path, tmp_path):
    population = create_founders(seed=43, count=2, checkpoint_path=checkpoint_path)
    before = {a.id: (pattern_alleles(a.life.genome),
                     a.cognition.appearance.pattern_type) for a in population.actors}
    assert any(alleles != ('dappled', 'dappled') for alleles, _ in before.values())
    path = _save(population, tmp_path / 'pattern_save.json', seed=43)

    fresh = create_founders(seed=43, count=2, checkpoint_path=checkpoint_path)
    PopulationSaveManager.load_from_file(path, fresh, checkpoint_path=checkpoint_path)
    after = {a.id: (pattern_alleles(a.life.genome),
                    a.cognition.appearance.pattern_type) for a in fresh.actors}
    assert after == before


def test_old_save_without_pattern_type_loads_as_dappled(checkpoint_path, tmp_path):
    population = create_founders(seed=43, count=2, checkpoint_path=checkpoint_path)
    path = _save(population, tmp_path / 'modern_save.json', seed=43)
    data = json.loads(path.read_text())
    # Strip the new locus everywhere, simulating a pre-pattern-era save.
    data['creature']['appearance'].pop('pattern_type', None)
    for record in data['population']['actors']:
        record['cognition']['appearance'].pop('pattern_type', None)
    for record in data['family']['actor_records'].values():
        record['genome'].pop('pattern_type', None)
    for genome in data['family']['scenario']['founder_genomes'].values():
        genome.pop('pattern_type', None)
    legacy_path = tmp_path / 'legacy_save.json'
    legacy_path.write_text(json.dumps(data))

    fresh = create_founders(seed=43, count=2, checkpoint_path=checkpoint_path)
    PopulationSaveManager.load_from_file(legacy_path, fresh,
                                          checkpoint_path=checkpoint_path)
    for actor in fresh.actors:
        assert pattern_alleles(actor.life.genome) == ('dappled', 'dappled')
        assert actor.cognition.appearance.pattern_type == 'dappled'
