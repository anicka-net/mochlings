"""Genetics unit tests: diploid sampling, provenance, bounded expression.

These tests exercise the explicit genome mechanics (plan section 5), not any
learned policy. CPU only.
"""
import copy
import random

import pytest

from mochi.core.physiology import BodyState, PhysiologyEngine
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.genetics import (
    BASELINE_BASE_METABOLISM,
    BASELINE_FATIGUE_RECOVERY,
    FACTOR_MAX,
    FACTOR_MIN,
    Genome,
    LifeRecord,
    apply_expression,
    check_expressed_consistency,
    inherited_pattern_seed,
    neutral_life,
)

BLUE = MochlingAppearance(base_color='#A5D8F3', accent_color='#6A85D6')
MINT = MochlingAppearance(base_color='#9CDCB4', accent_color='#6AAB7B',
                          pattern_seed=1011)


def test_child_genome_samples_one_allele_per_parent_with_provenance():
    genome_a = Genome.founder_genome(BLUE)
    genome_b = Genome.founder_genome(MINT, metabolic_rate=1.05, fatigue_recovery=1.05)
    before_a, before_b = genome_a.to_dict(), genome_b.to_dict()
    child = Genome.sample_child_genome(genome_a, genome_b, 'mochi-1', 'mochi-2',
                                       random.Random(7))
    # Sampling never mutates the parents (no mutation, no in-place writes).
    assert genome_a.to_dict() == before_a
    assert genome_b.to_dict() == before_b
    for locus in ('coat_base', 'coat_accent', 'metabolic_rate', 'fatigue_recovery'):
        alleles = child.locus(locus)
        assert len(alleles) == 2
        assert alleles[0].origin_parent_id == 'mochi-1'
        assert alleles[1].origin_parent_id == 'mochi-2'
        for allele, parent_genome in ((alleles[0], genome_a), (alleles[1], genome_b)):
            origin = parent_genome.locus(locus)[allele.origin_allele_index]
            assert allele.value == origin.value
            assert allele.origin_allele_index in (0, 1)


def test_child_genome_sampling_is_deterministic_and_bounded():
    genome_a = Genome.founder_genome(BLUE)
    genome_b = Genome.founder_genome(MINT, metabolic_rate=1.05, fatigue_recovery=1.1)
    first = Genome.sample_child_genome(genome_a, genome_b, 'mochi-1', 'mochi-2',
                                       random.Random(42))
    second = Genome.sample_child_genome(genome_a, genome_b, 'mochi-1', 'mochi-2',
                                        random.Random(42))
    assert first.to_dict() == second.to_dict()
    for locus in ('metabolic_rate', 'fatigue_recovery'):
        expressed = first.expressed_factor(locus)
        assert FACTOR_MIN <= expressed <= FACTOR_MAX
        # Bounded mean of the two inherited alleles (clamped to the band).
        values = sorted(float(a.value) for a in first.locus(locus))
        assert expressed == pytest.approx(
            min(max(sum(values) / 2, FACTOR_MIN), FACTOR_MAX))


def test_neutral_expression_exactly_preserves_baseline_physiology():
    engine = PhysiologyEngine()
    apply_expression(engine, Genome.founder_genome(BLUE))
    baseline = PhysiologyEngine()
    assert engine.base_metabolism == baseline.base_metabolism
    assert engine.fatigue_recovery == baseline.fatigue_recovery
    # Idempotent: applying again from baseline never compounds.
    apply_expression(engine, Genome.founder_genome(BLUE))
    assert engine.base_metabolism == BASELINE_BASE_METABOLISM
    assert engine.fatigue_recovery == BASELINE_FATIGUE_RECOVERY
    assert engine.movement_energy_cost == baseline.movement_energy_cost
    assert engine.fatigue_buildup == baseline.fatigue_buildup


def test_nonneutral_expression_changes_matched_physiology_step_results():
    neutral = PhysiologyEngine()
    apply_expression(neutral, Genome.founder_genome(BLUE))
    narrow = PhysiologyEngine()
    apply_expression(narrow, Genome.founder_genome(BLUE, metabolic_rate=1.05,
                                                  fatigue_recovery=1.05))
    assert narrow.base_metabolism == pytest.approx(BASELINE_BASE_METABOLISM * 1.05)
    assert narrow.fatigue_recovery == pytest.approx(BASELINE_FATIGUE_RECOVERY * 1.05)
    start = BodyState(energy=.8, hunger=.5, fatigue=.3, curiosity=.5)
    # Matched conditions: same body, same verb, same inputs.
    state_neutral, _ = neutral.step(current=start, action_verb='wait', in_nest=True)
    state_narrow, _ = narrow.step(current=start, action_verb='wait', in_nest=True)
    assert state_neutral.hunger != state_narrow.hunger  # faster metabolism
    assert state_neutral.energy != state_narrow.energy
    assert state_neutral.fatigue != state_narrow.fatigue  # faster recovery
    # The neutral genome reproduces the untouched baseline exactly.
    pristine = PhysiologyEngine()
    state_pristine, _ = pristine.step(current=start, action_verb='wait', in_nest=True)
    assert state_neutral == state_pristine


def test_categorical_coat_expression_picks_an_inherited_allele():
    genome_a = Genome.founder_genome(BLUE)
    genome_b = Genome.founder_genome(MINT)
    child = Genome.sample_child_genome(genome_a, genome_b, 'mochi-1', 'mochi-2',
                                       random.Random(3))
    rng = random.Random(5)
    for locus in ('coat_base', 'coat_accent'):
        expressed = child.expressed_coat(locus, rng)
        assert expressed in {a.value for a in child.locus(locus)}
        assert expressed in ({BLUE.base_color if locus == 'coat_base' else BLUE.accent_color,
                              MINT.base_color if locus == 'coat_base' else MINT.accent_color})


def test_genome_roundtrip_and_strict_rejections():
    genome = Genome.founder_genome(MINT, metabolic_rate=1.05)
    parsed = Genome.from_dict(copy.deepcopy(genome.to_dict()))
    assert parsed.to_dict() == genome.to_dict()
    data = genome.to_dict()
    data['metabolic_rate'][0]['value'] = float('nan')
    with pytest.raises(ValueError):
        Genome.from_dict(data)
    data = genome.to_dict()
    data['fatigue_recovery'][1]['value'] = 1.5
    with pytest.raises(ValueError):
        Genome.from_dict(data)
    data = genome.to_dict()
    data['coat_base'][0]['value'] = 'not-a-color'
    with pytest.raises(ValueError):
        Genome.from_dict(data)
    data = genome.to_dict()
    data['coat_accent'].append(data['coat_accent'][0])
    with pytest.raises(ValueError):
        Genome.from_dict(data)
    data = genome.to_dict()
    data['metabolic_rate'][0]['origin_parent_id'] = 'mochi-1'  # half provenance
    with pytest.raises(ValueError):
        Genome.from_dict(data)


def test_life_record_roundtrip_rejects_nan_and_negative_age():
    life = LifeRecord(genome=Genome.founder_genome(BLUE))
    assert LifeRecord.from_dict(life.to_dict()).to_dict() == life.to_dict()
    data = life.to_dict()
    data['age_seconds'] = float('nan')
    with pytest.raises(ValueError):
        LifeRecord.from_dict(data)
    data = life.to_dict()
    data['age_seconds'] = -1.0
    with pytest.raises(ValueError):
        LifeRecord.from_dict(data)
    child = LifeRecord(genome=Genome.founder_genome(BLUE),
                       parent_ids=('mochi-1', 'mochi-2'), generation=1, age_seconds=0.0)
    assert child.stage == 'juvenile'
    assert LifeRecord.from_dict(child.to_dict()).stage == 'juvenile'
    assert life.stage == 'adult'


def test_neutral_life_reflects_actual_appearance_arbitrary_colors():
    custom = MochlingAppearance(base_color='#123456', accent_color='#ABCDEF')
    life = neutral_life(custom)
    for allele in life.genome.locus('coat_base'):
        assert allele.value == '#123456'
    for allele in life.genome.locus('coat_accent'):
        assert allele.value == '#ABCDEF'
    assert life.parent_ids == () and life.generation == 0
    assert life.genome.expressed_factor('metabolic_rate') == 1.0


def test_expressed_consistency_rejects_mismatched_new_family_data():
    life = neutral_life(BLUE)
    check_expressed_consistency(life, BLUE, {'base_metabolism': BASELINE_BASE_METABOLISM,
                                             'fatigue_recovery': BASELINE_FATIGUE_RECOVERY})
    mismatched_coat = MochlingAppearance(base_color='#000000', accent_color='#6A85D6')
    with pytest.raises(ValueError):
        check_expressed_consistency(life, mismatched_coat, None)
    wrong_scale = MochlingAppearance(base_color='#A5D8F3', accent_color='#6A85D6',
                                    body_scale=0.65)
    with pytest.raises(ValueError):
        check_expressed_consistency(life, wrong_scale, None)
    with pytest.raises(ValueError):
        check_expressed_consistency(life, BLUE, {'base_metabolism': 0.9,
                                                 'fatigue_recovery': BASELINE_FATIGUE_RECOVERY})
    # A juvenile record requires the juvenile presentation scale.
    child_life = LifeRecord(genome=Genome.founder_genome(BLUE),
                             parent_ids=('mochi-1', 'mochi-2'), generation=1, age_seconds=0.0)
    juvenile = MochlingAppearance(base_color='#A5D8F3', accent_color='#6A85D6',
                                   body_scale=0.65)
    check_expressed_consistency(child_life, juvenile, {
        'base_metabolism': BASELINE_BASE_METABOLISM,
        'fatigue_recovery': BASELINE_FATIGUE_RECOVERY})


def test_inherited_pattern_seed_is_deterministic_and_parental():
    first = inherited_pattern_seed(BLUE, MINT)
    assert first == inherited_pattern_seed(BLUE, MINT)
    assert 0 <= first < 2 ** 31
    assert first != inherited_pattern_seed(MINT, BLUE)  # order-sensitive, still deterministic
