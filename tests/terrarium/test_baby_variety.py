"""WS-1 baby variety tests: sibling uniqueness, mutation honesty, persistence.

These exercise the authored genetics mechanics (deterministic mutation,
morphology expression, heritable personality factors) and their save/load
compatibility, not any learned policy. CPU only.
"""
import copy
import json
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState, PhysiologyEngine
from mochi.memory.bank import EngramMemoryBank
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cognition import CognitionState
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.genetics import (
    ALL_LOCI,
    BASELINE_CURIOSITY_NOVELTY_GAIN,
    BASELINE_BASE_METABOLISM,
    BASELINE_FATIGUE_RECOVERY,
    DISCRETE_DOMAINS,
    EAR_SHAPES,
    EYE_PALETTE,
    LOCUS_DEFAULTS,
    LOCUS_RANGES,
    PATTERN_TYPES,
    PERSONALITY_LOCI,
    TAIL_SHAPES,
    Genome,
    LifeRecord,
    apply_expression,
    check_expressed_consistency,
    inherited_pattern_seed,
    neutral_life,
    plausible_mutation,
)
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.population import CreatureActor, SharedWorldRuntime
from mochi.terrarium.population_persistence import PopulationSaveManager

FOUNDER_COATS = (('#A5D8F3', '#6A85D6'), ('#9CDCB4', '#6AAB7B'))


def founder_pair(rng_seeded=True, seed=42):
    """Two founder genomes like create_founders builds them (rng-seeded)."""
    genomes = []
    for i, (base, accent) in enumerate(FOUNDER_COATS):
        appearance = MochlingAppearance(base_color=base, accent_color=accent)
        rng = random.Random(seed * 1000003 + 17 + i) if rng_seeded else None
        genomes.append(Genome.founder_genome(
            appearance,
            metabolic_rate=1.0 if i != 1 else 1.05,
            fatigue_recovery=1.0 if i != 1 else 1.05,
            rng=rng))
    return genomes


def expressed_phenotype(genome, rng):
    return (genome.expressed_coat('coat_base', rng),
            genome.expressed_coat('coat_accent', rng),
            genome.expressed_discrete('ear_shape', rng),
            genome.expressed_discrete('tail_shape', rng),
            genome.expressed_discrete('eye_color', rng))


def test_sibling_pattern_seeds_unique_with_legacy_call_preserved():
    parent_a = MochlingAppearance(base_color='#A5D8F3', pattern_seed=42)
    parent_b = MochlingAppearance(base_color='#9CDCB4', pattern_seed=42)
    legacy = (42 * 1000003 + 42) & 0x7FFFFFFF
    # The two-argument legacy call is preserved exactly.
    assert inherited_pattern_seed(parent_a, parent_b) == legacy
    assert inherited_pattern_seed(parent_a, parent_b, 0) == legacy
    # Every sibling birth index yields a unique, in-range pattern seed.
    seeds = [inherited_pattern_seed(parent_a, parent_b, birth_index=i)
             for i in range(5)]
    assert len(set(seeds)) == 5
    assert all(0 <= s < 2 ** 31 for s in seeds)
    assert seeds[0] == legacy
    # An explicit rng is folded in deterministically and stays unique.
    rng_seeds = [inherited_pattern_seed(parent_a, parent_b, birth_index=i,
                                        rng=random.Random(i))
                 for i in range(5)]
    assert len(set(rng_seeds)) == 5


def test_five_siblings_from_same_parents_vary_in_morphology_and_colors():
    genomes = founder_pair()
    phenotypes, genome_dicts = [], []
    for i in range(5):
        rng = random.Random(9000 + i)
        child = Genome.sample_child_genome(genomes[0], genomes[1],
                                           'mochi-1', 'mochi-2', rng,
                                           allow_mutation=True)
        phenotypes.append(expressed_phenotype(child, rng))
        genome_dicts.append(child.to_dict())
        # Morphology expression always lands on a valid choice.
        assert child.expressed_discrete('ear_shape', rng) in EAR_SHAPES
        assert child.expressed_discrete('tail_shape', rng) in TAIL_SHAPES
    assert len(set(phenotypes)) >= 4
    assert len(set(json.dumps(g, sort_keys=True) for g in genome_dicts)) == 5
    # Siblings inherit real allele provenance at every locus.
    for genome_dict in genome_dicts:
        for locus, alleles in genome_dict.items():
            assert {a['origin_parent_id'] for a in alleles} == {'mochi-1', 'mochi-2'}
    # The variety is honest: it comes from controlled, plausible mutations.
    mutated = [(locus, allele)
               for genome_dict in genome_dicts
               for locus, alleles in genome_dict.items()
               for allele in alleles if allele.get('mutated')]
    assert mutated
    parents = founder_pair()
    for locus, allele in mutated:
        origin = (parents[0] if allele['origin_parent_id'] == 'mochi-1'
                  else parents[1]).locus(locus)[allele['origin_allele_index']]
        assert plausible_mutation(locus, origin.value, allele['value'])
    # Unmutated alleles stay bit-identical to their parental origins.
    for genome_dict in genome_dicts:
        for locus, alleles in genome_dict.items():
            for allele in alleles:
                if not allele.get('mutated'):
                    origin = (parents[0] if allele['origin_parent_id'] == 'mochi-1'
                              else parents[1]).locus(locus)[allele['origin_allele_index']]
                    assert allele['value'] == origin.value


def test_offspring_genomes_and_appearances_are_deterministic_per_seed():
    for _ in range(2):
        genomes = founder_pair(seed=1234)
        assert genomes[0].to_dict() == founder_pair(seed=1234)[0].to_dict()
        assert genomes[1].to_dict() == founder_pair(seed=1234)[1].to_dict()
        first = Genome.sample_child_genome(genomes[0], genomes[1],
                                           'mochi-1', 'mochi-2',
                                           random.Random(555),
                                           allow_mutation=True)
        second = Genome.sample_child_genome(genomes[0], genomes[1],
                                            'mochi-1', 'mochi-2',
                                            random.Random(555),
                                            allow_mutation=True)
        assert first.to_dict() == second.to_dict()
        assert expressed_phenotype(first, random.Random(1)) == \
            expressed_phenotype(second, random.Random(1))
    # The world-seed-derived founder morphology is reproducible bit-for-bit.
    assert founder_pair(seed=99)[1].to_dict() == founder_pair(seed=99)[1].to_dict()
    assert founder_pair(seed=99)[1].to_dict() != founder_pair(seed=100)[1].to_dict()
    # allow_mutation=False is the exact historical recombination: every allele
    # matches its parental origin and nothing is flagged mutated.
    parents = founder_pair(seed=7)
    plain = Genome.sample_child_genome(parents[0], parents[1], 'mochi-1',
                                       'mochi-2', random.Random(7),
                                       allow_mutation=False)
    for locus in ALL_LOCI:
        for allele in plain.locus(locus):
            origin = (parents[0] if allele.origin_parent_id == 'mochi-1'
                      else parents[1]).locus(locus)[allele.origin_allele_index]
            assert allele.value == origin.value
            assert allele.mutated is False


def test_founder_rng_seeds_varied_heterozygous_morphology_only():
    appearance = MochlingAppearance(base_color='#9CDCB4', accent_color='#6AAB7B')
    # rng=None keeps the exact homozygous legacy founder genome.
    legacy = Genome.founder_genome(appearance)
    for locus in ALL_LOCI:
        a, b = legacy.locus(locus)
        assert a.value == b.value
    assert legacy.locus('coat_base')[0].value == '#9CDCB4'
    assert legacy.locus('eye_color')[0].value == '#2B2D42'
    # Seeded founders are heterozygous at morphology loci, with one allele
    # still the actual appearance value; coats and personality stay neutral.
    seeded = Genome.founder_genome(appearance, metabolic_rate=1.05,
                                   fatigue_recovery=1.05,
                                   rng=random.Random(42 * 1000003 + 17 + 1))
    assert seeded.locus('coat_base')[0].value == '#9CDCB4'
    assert seeded.locus('coat_accent')[0].value == '#6AAB7B'
    assert seeded.expressed_factor('metabolic_rate') == 1.05
    for locus in PERSONALITY_LOCI:
        assert [a.value for a in seeded.locus(locus)] == [1.0, 1.0]
    heterozygous = [locus for locus in ALL_LOCI
                    if seeded.locus(locus)[0].value != seeded.locus(locus)[1].value]
    assert heterozygous
    for locus in heterozygous:
        assert locus in ('ear_shape', 'tail_shape', 'eye_color',
                         'ear_size', 'head_scale', 'eye_scale')
        lo, hi = (LOCUS_RANGES[locus] if locus in LOCUS_RANGES
                  else (0.0, 0.0))
        if locus in DISCRETE_DOMAINS:
            assert seeded.locus(locus)[0].value in DISCRETE_DOMAINS[locus]
            assert seeded.locus(locus)[1].value in DISCRETE_DOMAINS[locus]
        else:
            assert lo <= seeded.locus(locus)[0].value <= hi
            assert lo <= seeded.locus(locus)[1].value <= hi
    # The same seed reproduces the same founder bit-for-bit.
    again = Genome.founder_genome(appearance, metabolic_rate=1.05,
                                  fatigue_recovery=1.05,
                                  rng=random.Random(42 * 1000003 + 17 + 1))
    assert seeded.to_dict() == again.to_dict()


def test_mutated_offspring_save_load_roundtrip_and_legacy_genome_dicts():
    parents = founder_pair(seed=31)
    rng = random.Random(123)
    child = Genome.sample_child_genome(parents[0], parents[1],
                                       'mochi-1', 'mochi-2', rng,
                                       allow_mutation=True)
    mutated_loci = [locus for locus in ALL_LOCI
                    if any(a.mutated for a in child.locus(locus))]
    assert mutated_loci  # this stream genuinely produced mutations
    life = LifeRecord(genome=child, parent_ids=('mochi-1', 'mochi-2'),
                      generation=1, age_seconds=0.0)
    data = life.to_dict()
    # Mutated alleles carry an explicit flag; unmutated dicts stay clean.
    assert any(a.get('mutated') for locus in mutated_loci for a in data['genome'][locus])
    restored = LifeRecord.from_dict(copy.deepcopy(data))
    assert restored.to_dict() == data
    assert restored.genome.to_dict() == child.to_dict()
    # The mutated values are honest single-step mutations of their origins.
    for locus in ALL_LOCI:
        for allele in child.locus(locus):
            origin = (parents[0] if allele.origin_parent_id == 'mochi-1'
                      else parents[1]).locus(locus)[allele.origin_allele_index]
            if allele.mutated:
                assert allele.value != origin.value
                assert plausible_mutation(locus, origin.value, allele.value)
            else:
                assert allele.value == origin.value

    # Backward compatibility: a v1.5-era four-locus genome dict (no new loci,
    # no mutated keys) loads with safe homozygous defaults.
    legacy_genome = {locus: [a.to_dict() for a in parents[0].locus(locus)]
                     for locus in ('coat_base', 'coat_accent',
                                   'metabolic_rate', 'fatigue_recovery')}
    for alleles in legacy_genome.values():
        for allele in alleles:
            allele.pop('mutated', None)
    genome = Genome.from_dict(copy.deepcopy(legacy_genome))
    for locus in ('ear_shape', 'tail_shape', 'eye_color', 'ear_size',
                  'head_scale', 'eye_scale', 'curiosity_drive', 'boldness',
                  'social_affinity'):
        a, b = genome.locus(locus)
        assert (a.value, b.value) == (LOCUS_DEFAULTS[locus], LOCUS_DEFAULTS[locus])
        assert a.mutated is False and b.mutated is False
    assert genome.expressed_factor('curiosity_drive') == 1.0
    legacy_life = {
        'parent_ids': [], 'generation': 0, 'age_seconds': 60.0,
        'legacy_phenotype': False, 'genome': copy.deepcopy(legacy_genome),
    }
    parsed = LifeRecord.from_dict(legacy_life)
    assert parsed.stage == 'adult'
    assert parsed.genome.expressed_factor('metabolic_rate') == 1.0


def test_curiosity_drive_modulates_novelty_gain_and_preserves_default():
    engine = PhysiologyEngine()
    apply_expression(engine, Genome.founder_genome(MochlingAppearance()))
    assert engine.curiosity_novelty_gain == BASELINE_CURIOSITY_NOVELTY_GAIN
    assert engine.base_metabolism == BASELINE_BASE_METABOLISM
    assert engine.fatigue_recovery == BASELINE_FATIGUE_RECOVERY
    # A mutated curiosity_drive child modulates only the novelty gain.
    parents = founder_pair(seed=31)
    child = Genome.sample_child_genome(parents[0], parents[1], 'mochi-1',
                                       'mochi-2', random.Random(123),
                                       allow_mutation=True)
    apply_expression(engine, child)
    expected = BASELINE_CURIOSITY_NOVELTY_GAIN * child.expressed_factor('curiosity_drive')
    assert engine.curiosity_novelty_gain == pytest.approx(expected)
    # Idempotent from the baseline (never compounding).
    apply_expression(engine, child)
    assert engine.curiosity_novelty_gain == pytest.approx(expected)


def test_expressed_consistency_rejects_corrupted_coat_and_morphology():
    parents = founder_pair(seed=31)
    rng = random.Random(123)
    child = Genome.sample_child_genome(parents[0], parents[1], 'mochi-1',
                                       'mochi-2', rng)
    life = LifeRecord(genome=child, parent_ids=('mochi-1', 'mochi-2'),
                      generation=1, age_seconds=0.0)
    appearance = MochlingAppearance(
        base_color=child.expressed_coat('coat_base', rng),
        accent_color=child.expressed_coat('coat_accent', rng),
        body_scale=0.65,
        ear_shape=child.expressed_discrete('ear_shape', rng),
        tail_shape=child.expressed_discrete('tail_shape', rng),
        eye_color=child.expressed_discrete('eye_color', rng),
        pattern_type=child.expressed_discrete('pattern_type', rng),
        ear_size=child.expressed_factor('ear_size'),
        head_scale=child.expressed_factor('head_scale'),
        eye_scale=child.expressed_factor('eye_scale'))
    physiology = {'base_metabolism': BASELINE_BASE_METABOLISM
                  * child.expressed_factor('metabolic_rate'),
                  'fatigue_recovery': BASELINE_FATIGUE_RECOVERY
                  * child.expressed_factor('fatigue_recovery'),
                  'curiosity_novelty_gain': BASELINE_CURIOSITY_NOVELTY_GAIN
                  * child.expressed_factor('curiosity_drive')}
    # The honest record passes.
    check_expressed_consistency(life, appearance, physiology)
    # Tampered coat colours are rejected.
    with pytest.raises(ValueError):
        check_expressed_consistency(life, replace(appearance, base_color='#000000'),
                                    physiology)
    with pytest.raises(ValueError):
        check_expressed_consistency(life, replace(appearance, accent_color='#000000'),
                                    physiology)
    # Corrupted morphology disagrees with the expressed genome.
    wrong_ear = next(s for s in EAR_SHAPES
                     if s not in {a.value for a in child.locus('ear_shape')})
    with pytest.raises(ValueError):
        check_expressed_consistency(life, replace(appearance, ear_shape=wrong_ear),
                                    physiology)
    wrong_tail = next(s for s in TAIL_SHAPES
                      if s not in {a.value for a in child.locus('tail_shape')})
    with pytest.raises(ValueError):
        check_expressed_consistency(life, replace(appearance, tail_shape=wrong_tail),
                                    physiology)
    wrong_eye = next(c for c in EYE_PALETTE
                     if c not in {a.value for a in child.locus('eye_color')})
    with pytest.raises(ValueError):
        check_expressed_consistency(life, replace(appearance, eye_color=wrong_eye),
                                    physiology)
    wrong_pattern = next(s for s in PATTERN_TYPES
                         if s not in {a.value for a in child.locus('pattern_type')})
    with pytest.raises(ValueError):
        check_expressed_consistency(life, replace(appearance, pattern_type=wrong_pattern),
                                    physiology)
    # Numeric morphology must match the expressed factor.
    lo, hi = LOCUS_RANGES['head_scale']
    wrong_head = lo if abs(child.expressed_factor('head_scale') - lo) > 1e-6 else hi
    with pytest.raises(ValueError):
        check_expressed_consistency(life, replace(appearance, head_scale=wrong_head),
                                    physiology)
    with pytest.raises(ValueError):
        check_expressed_consistency(life, replace(appearance, ear_size=0.5),
                                    physiology)
    # Stage and physiology agreement still enforced.
    with pytest.raises(ValueError):
        check_expressed_consistency(life, replace(appearance, body_scale=1.0),
                                    physiology)
    with pytest.raises(ValueError):
        check_expressed_consistency(
            life, appearance,
            {**physiology, 'base_metabolism': BASELINE_BASE_METABOLISM * 0.9})


@pytest.fixture(scope='module')
def checkpoint_path():
    from mochi.checkpoints import LATEST_CHECKPOINT_ID, resolve_checkpoint
    return resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, allow_download=False)


def make_eligible(runtime):
    nest = runtime.habitat.nest_pos
    for actor in runtime.actors:
        actor.state.position = Vec2D(nest.x, nest.y)
        actor.state.body_state = BodyState(energy=.9, hunger=.2,
                                            fatigue=.1, curiosity=.5)


def family_world(checkpoint):
    from mochi.terrarium.population import create_founders
    return create_founders(seed=42, count=2, checkpoint_path=checkpoint)


def deliver_one_birth(runtime):
    make_eligible(runtime)
    assert runtime.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    for _ in range(20):
        runtime.step()
    children = [a for a in runtime.actors if a.life.generation > 0]
    assert len(children) == 1
    return children[0]


def _save(runtime, path):
    return PopulationSaveManager.save_to_file(
        path, runtime, seed=42, simulation_time=runtime.habitat.sim_clock,
        is_paused=False, speed_multiplier=1.0, last_applied_player_seq=0)


def test_real_birth_save_load_roundtrip_with_mutated_offspring(checkpoint_path, tmp_path):
    population = family_world(checkpoint_path)
    child = deliver_one_birth(population)
    mutated_loci = [locus for locus in ALL_LOCI
                    if any(a.mutated for a in child.life.genome.locus(locus))]
    assert mutated_loci  # the birth genuinely produced controlled mutations
    appearance = child.cognition.appearance
    assert appearance.ear_shape in EAR_SHAPES
    assert appearance.tail_shape in TAIL_SHAPES
    assert appearance.eye_color in EYE_PALETTE
    lo, hi = LOCUS_RANGES['head_scale']
    assert lo <= appearance.head_scale <= hi
    lo, hi = LOCUS_RANGES['eye_scale']
    assert lo <= appearance.eye_scale <= hi
    lo, hi = LOCUS_RANGES['ear_size']
    assert lo <= appearance.ear_size <= hi
    # Same world seed -> bit-identical second birth in a fresh world.
    twin_world = family_world(checkpoint_path)
    twin_child = deliver_one_birth(twin_world)
    assert twin_child.life.genome.to_dict() == child.life.genome.to_dict()
    assert twin_child.cognition.appearance.to_dict() == appearance.to_dict()

    post_path = _save(population, tmp_path / 'post_birth.json')
    fresh = family_world(checkpoint_path)
    meta = PopulationSaveManager.load_from_file(post_path, fresh,
                                                checkpoint_path=checkpoint_path)
    assert meta['actor_count'] == 3
    restored = next(a for a in fresh.actors if a.id == child.id)
    assert restored.life.genome.to_dict() == child.life.genome.to_dict()
    for locus in mutated_loci:
        for allele in restored.life.genome.locus(locus):
            if allele.mutated:
                origin = (population.actors[0] if allele.origin_parent_id == 'mochi-1'
                          else population.actors[1]).life.genome.locus(locus)[
                              allele.origin_allele_index]
                assert plausible_mutation(locus, origin.value, allele.value)
    assert restored.cognition.appearance.to_dict() == appearance.to_dict()
    # The mutated child steps normally after restore.
    for _ in range(2):
        fresh.step()
    assert restored.cognition.action_event_seq >= 1

    # A tampered "mutated" allele outside any authored mutation step rejects
    # the whole save atomically, leaving the live runtime untouched.
    data = json.loads(post_path.read_text())
    record = data['family']['actor_records'][child.id]
    locus = mutated_loci[0]
    record['genome'][locus][0]['mutated'] = True
    record['genome'][locus][0]['value'] = '#000000' \
        if locus in ('coat_base', 'coat_accent', 'eye_color') else 99.0
    with pytest.raises(ValueError):
        PopulationSaveManager.restore_population(
            data, fresh, checkpoint_path=checkpoint_path)
    assert fresh.family.birth_counter == 1
    assert len(fresh.actors) == 3


def test_legacy_stripped_save_restores_with_safe_defaults(checkpoint_path, tmp_path):
    population = family_world(checkpoint_path)
    child = deliver_one_birth(population)
    post_path = _save(population, tmp_path / 'post_birth.json')
    data = json.loads(post_path.read_text())
    # Simulate a pre-WS1 (v1.5-era) child record: an honest mutation-free
    # recombination of the same two parents carrying only the historical four
    # loci, with no morphology/personality keys in the saved appearance and
    # no curiosity-gain key in the saved physiology.
    legacy_genome = Genome.sample_child_genome(
        population.actors[0].life.genome, population.actors[1].life.genome,
        'mochi-1', 'mochi-2', random.Random(123), allow_mutation=False)
    legacy_loci = ('coat_base', 'coat_accent', 'metabolic_rate', 'fatigue_recovery')
    record = data['family']['actor_records'][child.id]
    record['genome'] = {locus: alleles for locus, alleles
                        in legacy_genome.to_dict().items() if locus in legacy_loci}
    pop_record = next(r for r in data['population']['actors']
                      if r['id'] == child.id)
    appearance_data = pop_record['cognition']['appearance']
    for key in ('ear_shape', 'tail_shape', 'eye_color', 'ear_size',
                'head_scale', 'eye_scale'):
        appearance_data.pop(key, None)
    appearance_data['base_color'] = legacy_genome.locus('coat_base')[0].value
    appearance_data['accent_color'] = legacy_genome.locus('coat_accent')[0].value
    physiology = pop_record['physical']['physiology']
    physiology['base_metabolism'] = (BASELINE_BASE_METABOLISM
                                     * legacy_genome.expressed_factor('metabolic_rate'))
    physiology['fatigue_recovery'] = (BASELINE_FATIGUE_RECOVERY
                                      * legacy_genome.expressed_factor('fatigue_recovery'))
    physiology['curiosity_novelty_gain'] = (BASELINE_CURIOSITY_NOVELTY_GAIN
                                            * legacy_genome.expressed_factor('curiosity_drive'))
    legacy_path = tmp_path / 'legacy_stripped.json'
    legacy_path.write_text(json.dumps(data))

    fresh = family_world(checkpoint_path)
    meta = PopulationSaveManager.load_from_file(legacy_path, fresh,
                                                checkpoint_path=checkpoint_path)
    assert meta['actor_count'] == 3
    restored = next(a for a in fresh.actors if a.id == child.id)
    # Missing loci restore as the safe homozygous defaults.
    for locus in ALL_LOCI:
        if locus in legacy_loci:
            continue
        default = LOCUS_DEFAULTS[locus]
        values = [a.value for a in restored.life.genome.locus(locus)]
        assert values == [default, default]
    assert restored.life.genome.expressed_factor('curiosity_drive') == 1.0
    assert restored.cognition.appearance.ear_shape == LOCUS_DEFAULTS['ear_shape']
    assert restored.cognition.appearance.eye_color == LOCUS_DEFAULTS['eye_color']
    # The legacy restored child still has its historical coat alleles.
    assert restored.life.parent_ids == ('mochi-1', 'mochi-2')
    coats = {a.value for a in restored.life.genome.locus('coat_base')}
    assert restored.cognition.appearance.base_color in coats


def test_actor_exposes_heritable_personality_factors(checkpoint_path):
    population = family_world(checkpoint_path)
    actor = population.actors[0]
    # Neutral founders are exactly at the 1.0 baseline.
    assert actor.boldness == 1.0
    assert actor.social_affinity == 1.0
    child = deliver_one_birth(population)
    # The child's narrow factors stay inside the honest band.
    assert 0.85 <= child.boldness <= 1.15
    assert 0.85 <= child.social_affinity <= 1.15
    assert 0.85 <= child.life.genome.expressed_factor('curiosity_drive') <= 1.15
    # Legacy neutral life keeps the exact baseline (rng=None founder path).
    neutral = neutral_life(MochlingAppearance())
    assert neutral.genome.expressed_factor('boldness') == 1.0
    assert neutral.genome.expressed_factor('social_affinity') == 1.0
