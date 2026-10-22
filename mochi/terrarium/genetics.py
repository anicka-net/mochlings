"""Minimal explicit diploid genome and life records for the October demo.

Plan section 5 (docs/DEMO-IMPLEMENTATION-20261028.md): a small explicit genome
with two alleles per locus, one allele sampled from each parent with stored
provenance, mutation OFF, and narrow numeric factors around the baseline.
Neural weights are never averaged; inherited variation acts only through body
parameters that the unchanged controller observes. This is an authored
simulator mechanic, not a learned social model, and no phenotype here is a
new cognitive capability.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Dict, List, Optional, Tuple

from mochi.core.physiology import PhysiologyEngine
from mochi.terrarium.appearance import MochlingAppearance

# Authored demo constants (world-owned rules, not learned parameters).
FACTOR_MIN = 0.9
FACTOR_MAX = 1.1
JUVENILE_AGE_SECONDS = 60.0
FOUNDER_ADULT_AGE_SECONDS = 60.0
JUVENILE_BODY_SCALE = 0.65
ADULT_BODY_SCALE = 1.0
ALLELES_PER_LOCUS = 2

# Expression is always computed from the canonical baseline defaults, never
# from current (possibly already expressed) values, so applying it repeatedly
# can never compound. Factor 1.0 reproduces the baseline exactly.
_BASELINE = PhysiologyEngine()
BASELINE_BASE_METABOLISM = float(_BASELINE.base_metabolism)
BASELINE_FATIGUE_RECOVERY = float(_BASELINE.fatigue_recovery)

COAT_LOCI = ("coat_base", "coat_accent")
NUMERIC_LOCI = ("metabolic_rate", "fatigue_recovery")
ALL_LOCI = COAT_LOCI + NUMERIC_LOCI
_CONSISTENCY_TOLERANCE = 1e-9


def _is_hex_color(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 7 or not value.startswith("#"):
        return False
    try:
        int(value[1:], 16)
    except ValueError:
        return False
    return True


def _clamp_factor(value: float) -> float:
    return max(FACTOR_MIN, min(FACTOR_MAX, value))


@dataclass(frozen=True)
class Allele:
    """One allele with explicit parental provenance (None for founders)."""
    value: Any
    origin_parent_id: Optional[str] = None
    origin_allele_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"value": self.value, "origin_parent_id": self.origin_parent_id,
                "origin_allele_index": self.origin_allele_index}


class Genome:
    """Diploid genome: exactly two alleles per locus, no mutation."""

    __slots__ = ("coat_base", "coat_accent", "metabolic_rate", "fatigue_recovery")

    def __init__(self, coat_base: Tuple[Allele, Allele], coat_accent: Tuple[Allele, Allele],
                 metabolic_rate: Tuple[Allele, Allele],
                 fatigue_recovery: Tuple[Allele, Allele]):
        self.coat_base = tuple(coat_base)
        self.coat_accent = tuple(coat_accent)
        self.metabolic_rate = tuple(metabolic_rate)
        self.fatigue_recovery = tuple(fatigue_recovery)

    def locus(self, name: str) -> Tuple[Allele, Allele]:
        if name not in ALL_LOCI:
            raise ValueError(f"Unknown locus {name!r}")
        return getattr(self, name)

    def expressed_factor(self, locus: str) -> float:
        """Numeric expression: bounded mean of the two alleles."""
        alleles = self.locus(locus)
        return _clamp_factor(
            (float(alleles[0].value) + float(alleles[1].value)) / 2.0)

    def expressed_coat(self, locus: str, rng: random.Random) -> str:
        """Categorical expression: one inherited allele, chosen deterministically."""
        alleles = self.locus(locus)
        return str(alleles[rng.randint(0, len(alleles) - 1)].value)

    def to_dict(self) -> Dict[str, List[Dict[str, Any]]]:
        return {name: [a.to_dict() for a in self.locus(name)] for name in ALL_LOCI}

    @classmethod
    def from_dict(cls, data: Any) -> "Genome":
        """Strict structural parse; cross-parent provenance is checked later."""
        if not isinstance(data, dict) or set(data) != set(ALL_LOCI):
            raise ValueError("Genome requires exactly the loci "
                             f"{sorted(ALL_LOCI)}")
        parsed: Dict[str, Tuple[Allele, ...]] = {}
        for name in ALL_LOCI:
            alleles = data[name]
            if not isinstance(alleles, list) or len(alleles) != ALLELES_PER_LOCUS:
                raise ValueError(f"Locus {name} must carry exactly two alleles")
            locus_alleles = []
            for allele in alleles:
                if not isinstance(allele, dict):
                    raise ValueError(f"Locus {name} alleles must be objects")
                value = allele.get("value")
                if name in COAT_LOCI:
                    if not _is_hex_color(value):
                        raise ValueError(f"Locus {name} allele value must be a hex color")
                else:
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError(f"Locus {name} allele value must be numeric")
                    value = float(value)
                    if not math.isfinite(value) or not FACTOR_MIN <= value <= FACTOR_MAX:
                        raise ValueError(
                            f"Locus {name} allele factor outside [{FACTOR_MIN}, {FACTOR_MAX}]")
                parent_id = allele.get("origin_parent_id")
                index = allele.get("origin_allele_index")
                if (parent_id is None) != (index is None):
                    raise ValueError(
                        f"Locus {name} allele provenance must be complete or absent")
                if parent_id is not None:
                    if not isinstance(parent_id, str) or not parent_id.strip():
                        raise ValueError(f"Locus {name} allele origin parent must be a string")
                    if not isinstance(index, int) or index not in (0, 1) or isinstance(index, bool):
                        raise ValueError(f"Locus {name} allele origin index must be 0 or 1")
                locus_alleles.append(Allele(value, parent_id, index))
            parsed[name] = tuple(locus_alleles)
        return cls(parsed["coat_base"], parsed["coat_accent"],
                   parsed["metabolic_rate"], parsed["fatigue_recovery"])

    @classmethod
    def founder_genome(cls, appearance: MochlingAppearance, *,
                       metabolic_rate: float = 1.0,
                       fatigue_recovery: float = 1.0) -> "Genome":
        """Homozygous genome derived from the ACTUAL rendered appearance.

        Arbitrary legacy appearances are preserved honestly: the alleles are
        the creature's real colors, never a curated palette the creature does
        not actually wear. Numeric factors are clamped to the narrow band.
        """
        mr = _clamp_factor(float(metabolic_rate))
        fr = _clamp_factor(float(fatigue_recovery))
        return cls(
            coat_base=(Allele(appearance.base_color), Allele(appearance.base_color)),
            coat_accent=(Allele(accent := appearance.accent_color), Allele(accent)),
            metabolic_rate=(Allele(mr), Allele(mr)),
            fatigue_recovery=(Allele(fr), Allele(fr)),
        )

    @classmethod
    def sample_child_genome(cls, genome_a: "Genome", genome_b: "Genome",
                            parent_id_a: str, parent_id_b: str,
                            rng: random.Random) -> "Genome":
        """Recombine one allele per locus from each parent; mutation is OFF."""
        sampled: Dict[str, Tuple[Allele, Allele]] = {}
        for name in ALL_LOCI:
            chosen = []
            for genome, parent_id in ((genome_a, parent_id_a), (genome_b, parent_id_b)):
                alleles = genome.locus(name)
                index = rng.randint(0, len(alleles) - 1)
                origin = alleles[index]
                chosen.append(Allele(origin.value, parent_id, index))
            sampled[name] = (chosen[0], chosen[1])
        return cls(sampled["coat_base"], sampled["coat_accent"],
                   sampled["metabolic_rate"], sampled["fatigue_recovery"])


def apply_expression(physiology: PhysiologyEngine, genome: Genome) -> None:
    """Apply numeric expression ONCE from baseline values (idempotent).

    Only base_metabolism and fatigue_recovery are modulated; every other
    engine parameter is left at the baseline so factor 1.0 exactly preserves
    the PhysiologyEngine defaults.
    """
    physiology.base_metabolism = BASELINE_BASE_METABOLISM * genome.expressed_factor("metabolic_rate")
    physiology.fatigue_recovery = BASELINE_FATIGUE_RECOVERY * genome.expressed_factor("fatigue_recovery")


def check_expressed_consistency(life: "LifeRecord", appearance: MochlingAppearance,
                                physiology_params: Optional[Dict[str, float]] = None) -> None:
    """Reject NEW family data whose genome disagrees with saved appearance/body.

    Legacy saves without family metadata are exempt by construction (they get
    neutral records derived from their actual appearance and keep their saved
    body parameters untouched).
    """
    if appearance.base_color not in {a.value for a in life.genome.locus("coat_base")}:
        raise ValueError(
            f"Saved coat base color {appearance.base_color!r} is not an inherited coat allele")
    if appearance.accent_color not in {a.value for a in life.genome.locus("coat_accent")}:
        raise ValueError(
            f"Saved coat accent color {appearance.accent_color!r} is not an inherited coat allele")
    # Legacy founders have neutral metadata, not newly authored physiology or
    # growth. Preserve their saved phenotype across stepping and re-saving.
    if life.legacy_phenotype:
        return
    expected_scale = JUVENILE_BODY_SCALE if life.stage == "juvenile" else ADULT_BODY_SCALE
    if abs(float(appearance.body_scale) - expected_scale) > _CONSISTENCY_TOLERANCE:
        raise ValueError(
            f"Saved body_scale {appearance.body_scale} disagrees with stage {life.stage}")
    if physiology_params is None:
        return
    for key, baseline, locus in (
            ("base_metabolism", BASELINE_BASE_METABOLISM, "metabolic_rate"),
            ("fatigue_recovery", BASELINE_FATIGUE_RECOVERY, "fatigue_recovery")):
        if key not in physiology_params:
            raise ValueError(f"Saved physiology lacks {key} for family consistency check")
        expected = baseline * life.genome.expressed_factor(locus)
        if abs(float(physiology_params[key]) - expected) > _CONSISTENCY_TOLERANCE:
            raise ValueError(
                f"Saved physiology {key} {physiology_params[key]} disagrees with the "
                f"expressed genome factor (expected {expected})")


@dataclass
class LifeRecord:
    """Small mutable per-actor life and genome record (lineage bookkeeping).

    Ages advance only inside the simulation; a paused session does not age.
    """
    genome: Genome
    parent_ids: Tuple[str, ...] = ()
    generation: int = 0
    age_seconds: float = FOUNDER_ADULT_AGE_SECONDS
    legacy_phenotype: bool = False

    @property
    def stage(self) -> str:
        return "juvenile" if self.age_seconds < JUVENILE_AGE_SECONDS else "adult"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "parent_ids": list(self.parent_ids),
            "generation": int(self.generation),
            "age_seconds": float(self.age_seconds),
            "genome": self.genome.to_dict(),
            "legacy_phenotype": self.legacy_phenotype,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "LifeRecord":
        if not isinstance(data, dict):
            raise ValueError("Life record must be an object")
        parent_ids = data.get("parent_ids")
        generation = data.get("generation")
        age = data.get("age_seconds")
        if not isinstance(parent_ids, list) or not all(
                isinstance(p, str) and p.strip() for p in parent_ids):
            raise ValueError("Life record parent_ids must be a list of nonempty strings")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise ValueError("Life record generation must be a non-negative integer")
        if isinstance(age, bool) or not isinstance(age, (int, float)) \
                or not math.isfinite(age) or age < 0:
            raise ValueError("Life record age_seconds must be finite and non-negative")
        genome = Genome.from_dict(data.get("genome"))
        legacy = data.get("legacy_phenotype", False)
        if not isinstance(legacy, bool):
            raise ValueError("legacy_phenotype must be boolean")
        if legacy and (generation != 0 or parent_ids or any(
                a.value != 1.0 for locus in NUMERIC_LOCI for a in genome.locus(locus))):
            raise ValueError("Legacy phenotype requires a neutral founder genome")
        return cls(genome=genome,
                   parent_ids=tuple(parent_ids), generation=generation,
                   age_seconds=float(age), legacy_phenotype=legacy)


def neutral_life(appearance: MochlingAppearance, *, legacy_phenotype: bool = False) -> LifeRecord:
    """Neutral founder record derived from the actual appearance."""
    return LifeRecord(genome=Genome.founder_genome(appearance), legacy_phenotype=legacy_phenotype)


def inherited_pattern_seed(parent_a: MochlingAppearance,
                           parent_b: MochlingAppearance) -> int:
    """Deterministic inherited visual pattern seed (never a new random draw)."""
    return (int(parent_a.pattern_seed) * 1000003
            + int(parent_b.pattern_seed)) & 0x7FFFFFFF
