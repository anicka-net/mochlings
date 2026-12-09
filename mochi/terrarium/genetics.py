"""Minimal explicit diploid genome and life records for the October demo.

Plan section 5 (docs/DEMO-IMPLEMENTATION-20261028.md): a small explicit genome
with two alleles per locus, one allele sampled from each parent with stored
provenance, controlled deterministic mutation, and narrow numeric factors
around the baseline. Neural weights are never averaged; inherited variation
acts only through body parameters that the unchanged controller observes.
This is an authored simulator mechanic, not a learned social model, and no
phenotype here is a new cognitive capability.

WS-1 (baby variety) extends the original four loci with optional morphology
(ears, tail, eyes, head proportions) and narrow heritable personality factors.
Older saves that predate the new loci load with safe homozygous defaults, and
`founder_genome(...)` without `rng` still reproduces the exact homozygous
legacy behaviour.
"""
from __future__ import annotations

import colorsys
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
BASELINE_CURIOSITY_NOVELTY_GAIN = float(_BASELINE.curiosity_novelty_gain)

COAT_LOCI = ("coat_base", "coat_accent")
NUMERIC_LOCI = ("metabolic_rate", "fatigue_recovery")

# --- WS-1: morphology and narrow heritable personality loci. ---------------
EAR_SHAPES = ("tuft", "round", "floppy")
TAIL_SHAPES = ("puff", "slim", "curled")
# Heritable coat-pattern locus. "starry" is recessive: it is expressed only
# when homozygous, so carriers can hide across generations.
PATTERN_TYPES = ("dappled", "striped", "saddle", "starry")
# Authored founder allele weights (rng-seeded founders only): "starry" is
# deliberately rarer so homozygous starry founders are an uncommon treat.
PATTERN_FOUNDER_WEIGHTS = (0.36, 0.30, 0.24, 0.10)
# Curated harmonious eye palette (dark, readable irises on pastel coats).
EYE_PALETTE = ("#2B2D42", "#3D5A80", "#2A9D8F", "#6D597A",
               "#8D5B4C", "#4A7C59", "#B56576")

MORPH_DISCRETE_LOCI = ("ear_shape", "tail_shape", "eye_color", "pattern_type")
MORPH_NUMERIC_LOCI = ("ear_size", "head_scale", "eye_scale")
PERSONALITY_LOCI = ("curiosity_drive", "boldness", "social_affinity")
MORPHOLOGY_LOCI = MORPH_DISCRETE_LOCI + MORPH_NUMERIC_LOCI

# Per-locus numeric ranges (min, max) and defaults. The original two numeric
# loci keep the historical FACTOR band exactly.
LOCUS_RANGES: Dict[str, Tuple[float, float]] = {
    "metabolic_rate": (FACTOR_MIN, FACTOR_MAX),
    "fatigue_recovery": (FACTOR_MIN, FACTOR_MAX),
    "ear_size": (0.78, 1.20),
    "head_scale": (1.12, 1.38),
    "eye_scale": (1.00, 1.30),
    "curiosity_drive": (0.85, 1.15),
    "boldness": (0.85, 1.15),
    "social_affinity": (0.85, 1.15),
}
LOCUS_DEFAULTS: Dict[str, Any] = {
    "ear_shape": "tuft",
    "tail_shape": "puff",
    "eye_color": "#2B2D42",
    "pattern_type": "dappled",
    "ear_size": 0.90,
    "head_scale": 1.25,
    "eye_scale": 1.15,
    "curiosity_drive": 1.0,
    "boldness": 1.0,
    "social_affinity": 1.0,
}
DISCRETE_DOMAINS: Dict[str, Tuple[str, ...]] = {
    "ear_shape": EAR_SHAPES,
    "tail_shape": TAIL_SHAPES,
    "eye_color": EYE_PALETTE,
    "pattern_type": PATTERN_TYPES,
}

# Loci every genome must carry; the rest are optional (older saves lack them).
REQUIRED_LOCI = COAT_LOCI + NUMERIC_LOCI
ALL_LOCI = REQUIRED_LOCI + MORPHOLOGY_LOCI + PERSONALITY_LOCI
_CONSISTENCY_TOLERANCE = 1e-9

# --- Controlled deterministic mutation (authored, world-owned rules). ------
# Coat colours: rare colour mutations pair a vivid base with a bold
# complementary accent. Anna's request: WILD but adorable, so the rare tier
# spans vivid pairs (galaxy lavender, starry turquoise, coral sunset,
# matcha mint, honey gold, sakura pink, sky blue, berry plum) plus the cozy
# pastel pairs; each mutation draws one pair and uses the locus-matching half.
RARE_COAT_MUTATIONS: Tuple[Tuple[str, str], ...] = (
    ("#9F86FF", "#FFD166"),  # galaxy lavender
    ("#2EC4B6", "#FF9F1C"),  # starry turquoise
    ("#FF6B6B", "#FFD93D"),  # coral sunset
    ("#7FB069", "#EF476F"),  # matcha mint
    ("#E9B44C", "#5C80BC"),  # honey gold
    ("#FFB7C5", "#6A4C93"),  # sakura pink
    ("#4CC9F0", "#FF9770"),  # sky blue
    ("#8E5AA8", "#F4A259"),  # berry plum
    ("#E6D7FF", "#C8B6FF"),  # cozy pastel lavender
    ("#D4F3E8", "#8FD9C6"),  # cozy pastel mint
    ("#D6ECFF", "#9DC3E6"),  # cozy pastel sky
    ("#FFE6C7", "#F5C28A"),  # cozy pastel apricot
    ("#FFF3C4", "#F7D774"),  # cozy pastel buttercream
    ("#F8D7E8", "#E8A3C4"),  # cozy pastel blossom
)
RARE_COLOR_CHANCE = 0.25         # rare vivid/pastel coat colour mutation
COAT_JITTER_CHANCE = 0.22       # gentle HSL jitter of the inherited colour
DISCRETE_MUTATION_CHANCE = 0.28  # discrete morphs hop to another valid choice
CONTINUOUS_MUTATION_CHANCE = 0.25  # small step within the clamped range
# Gentle jitter bounds (keep warm cozy harmony and readable contrast).
COAT_JITTER_HUE = 10.0
COAT_JITTER_SAT = 0.06
COAT_JITTER_LIGHT = 0.05
COAT_LIGHT_CLAMP = (0.45, 0.92)
COAT_SAT_CLAMP = (0.15, 0.95)
# Maximum single-generation step for each mutable continuous locus.
CONTINUOUS_MUTATION_STEPS: Dict[str, float] = {
    "metabolic_rate": 0.05,
    "fatigue_recovery": 0.05,
    "curiosity_drive": 0.06,
    "boldness": 0.06,
    "social_affinity": 0.06,
    "ear_size": 0.08,
    "head_scale": 0.06,
    "eye_scale": 0.06,
}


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


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _hex_to_hsl(color: str) -> Tuple[float, float, float]:
    digits = color.lstrip("#")
    r, g, b = (int(digits[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return h, s, l


def _hsl_to_hex(h: float, s: float, l: float) -> str:
    r, g, b = colorsys.hls_to_rgb(h % 1.0, _clamp(l, 0.0, 1.0), _clamp(s, 0.0, 1.0))
    return "#{:02X}{:02X}{:02X}".format(int(round(r * 255.0)),
                                        int(round(g * 255.0)),
                                        int(round(b * 255.0)))


def _apply_hsl_offsets(color: str, offsets: Tuple[float, float, float]) -> str:
    """Apply pre-drawn (hue, sat, light) offsets to a coat colour.

    Saturation and lightness stay inside the cozy readability band.
    """
    h, s, l = _hex_to_hsl(color)
    h += offsets[0]
    s = _clamp(s + offsets[1], *COAT_SAT_CLAMP)
    l = _clamp(l + offsets[2], *COAT_LIGHT_CLAMP)
    return _hsl_to_hex(h, s, l)


def plausible_mutation(locus: str, origin_value: Any, value: Any) -> bool:
    """Whether `value` is a possible controlled mutation of `origin_value`.

    Used by save validation: a mutated allele need not equal its parental
    origin allele, but it must be reachable from it by one authored mutation
    step, so tampered values are still rejected honestly. The small extra
    tolerances cover hex quantisation round-trips.
    """
    if locus in COAT_LOCI:
        if not _is_hex_color(value) or not _is_hex_color(origin_value):
            return False
        for base, accent in RARE_COAT_MUTATIONS:
            if value in (base, accent):
                return True
        oh, os_, ol = _hex_to_hsl(str(origin_value))
        vh, vs, vl = _hex_to_hsl(str(value))
        dh = abs(((vh - oh + 0.5) % 1.0) - 0.5) * 360.0
        return (dh <= COAT_JITTER_HUE + 2.0
                and abs(vs - os_) <= COAT_JITTER_SAT + 0.01
                and abs(vl - ol) <= COAT_JITTER_LIGHT + 0.01)
    if locus == "eye_color":
        return isinstance(value, str) and value in EYE_PALETTE
    if locus in DISCRETE_DOMAINS:
        return value in DISCRETE_DOMAINS[locus]
    if locus in CONTINUOUS_MUTATION_STEPS:
        try:
            delta = abs(float(value) - float(origin_value))
        except (TypeError, ValueError):
            return False
        lo, hi = LOCUS_RANGES[locus]
        return (delta <= CONTINUOUS_MUTATION_STEPS[locus] + 1e-9
                and math.isfinite(float(value)) and lo <= float(value) <= hi)
    return False


def _mutate_locus_alleles(locus: str,
                          alleles: Tuple["Allele", "Allele"],
                          rng: random.Random) -> Tuple["Allele", "Allele"]:
    """One controlled deterministic mutation draw for a whole locus.

    A single roll decides whether the locus mutates at all. The mutation
    parameters (palette pair, jitter offsets, morph choice or step size) are
    drawn BEFORE the carrier allele is picked, so the sibling that inherits
    the other allele keeps the exact parental value. A drawn morph choice
    equal to the origin value is an honest no-op (not marked mutated).
    """
    roll = rng.random()
    kind = None
    if locus in COAT_LOCI:
        if roll < RARE_COLOR_CHANCE:
            kind = "rare"
        elif roll < RARE_COLOR_CHANCE + COAT_JITTER_CHANCE:
            kind = "jitter"
    elif locus in DISCRETE_DOMAINS:
        if roll < DISCRETE_MUTATION_CHANCE:
            kind = "morph"
    elif locus in CONTINUOUS_MUTATION_STEPS:
        if roll < CONTINUOUS_MUTATION_CHANCE:
            kind = "step"
    if kind is None:
        return alleles
    value = None
    offsets = None
    offset = 0.0
    if kind == "rare":
        pair = RARE_COAT_MUTATIONS[rng.randint(0, len(RARE_COAT_MUTATIONS) - 1)]
        value = pair[0] if locus == "coat_base" else pair[1]
    elif kind == "jitter":
        offsets = (rng.uniform(-COAT_JITTER_HUE, COAT_JITTER_HUE) / 360.0,
                   rng.uniform(-COAT_JITTER_SAT, COAT_JITTER_SAT),
                   rng.uniform(-COAT_JITTER_LIGHT, COAT_JITTER_LIGHT))
    elif kind == "morph":
        domain = DISCRETE_DOMAINS[locus]
        value = domain[rng.randint(0, len(domain) - 1)]
    else:  # step
        step = CONTINUOUS_MUTATION_STEPS[locus]
        offset = rng.uniform(-step, step)
    which = rng.randint(0, 1)
    origin = alleles[which]
    if kind == "jitter":
        value = _apply_hsl_offsets(str(origin.value), offsets)
    elif kind == "step":
        lo, hi = LOCUS_RANGES[locus]
        value = _clamp(float(origin.value) + offset, lo, hi)
    pair_list = list(alleles)
    if value != origin.value:
        pair_list[which] = Allele(value, origin.origin_parent_id,
                                  origin.origin_allele_index, mutated=True)
    return (pair_list[0], pair_list[1])


@dataclass(frozen=True)
class Allele:
    """One allele with explicit parental provenance (None for founders)."""
    value: Any
    origin_parent_id: Optional[str] = None
    origin_allele_index: Optional[int] = None
    mutated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        record = {"value": self.value, "origin_parent_id": self.origin_parent_id,
                  "origin_allele_index": self.origin_allele_index}
        if self.mutated:
            record["mutated"] = True
        return record


class Genome:
    """Diploid genome: exactly two alleles per locus, controlled mutation."""

    __slots__ = ("coat_base", "coat_accent", "metabolic_rate", "fatigue_recovery",
                 "ear_shape", "tail_shape", "eye_color", "pattern_type",
                 "ear_size", "head_scale",
                 "eye_scale", "curiosity_drive", "boldness", "social_affinity")

    def __init__(self, coat_base: Tuple[Allele, Allele],
                 coat_accent: Tuple[Allele, Allele],
                 metabolic_rate: Tuple[Allele, Allele],
                 fatigue_recovery: Tuple[Allele, Allele], *,
                 ear_shape: Optional[Tuple[Allele, Allele]] = None,
                 tail_shape: Optional[Tuple[Allele, Allele]] = None,
                 eye_color: Optional[Tuple[Allele, Allele]] = None,
                 pattern_type: Optional[Tuple[Allele, Allele]] = None,
                 ear_size: Optional[Tuple[Allele, Allele]] = None,
                 head_scale: Optional[Tuple[Allele, Allele]] = None,
                 eye_scale: Optional[Tuple[Allele, Allele]] = None,
                 curiosity_drive: Optional[Tuple[Allele, Allele]] = None,
                 boldness: Optional[Tuple[Allele, Allele]] = None,
                 social_affinity: Optional[Tuple[Allele, Allele]] = None):
        self.coat_base = tuple(coat_base)
        self.coat_accent = tuple(coat_accent)
        self.metabolic_rate = tuple(metabolic_rate)
        self.fatigue_recovery = tuple(fatigue_recovery)
        for name, alleles in (("ear_shape", ear_shape), ("tail_shape", tail_shape),
                              ("eye_color", eye_color), ("pattern_type", pattern_type),
                              ("ear_size", ear_size),
                              ("head_scale", head_scale), ("eye_scale", eye_scale),
                              ("curiosity_drive", curiosity_drive),
                              ("boldness", boldness),
                              ("social_affinity", social_affinity)):
            if alleles is None:
                default = LOCUS_DEFAULTS[name]
                alleles = (Allele(default), Allele(default))
            setattr(self, name, tuple(alleles))

    def locus(self, name: str) -> Tuple[Allele, Allele]:
        if name not in ALL_LOCI:
            raise ValueError(f"Unknown locus {name!r}")
        return getattr(self, name)

    def expressed_factor(self, locus: str) -> float:
        """Numeric expression: bounded mean of the two alleles."""
        alleles = self.locus(locus)
        lo, hi = LOCUS_RANGES[locus]
        return _clamp((float(alleles[0].value) + float(alleles[1].value)) / 2.0,
                      lo, hi)

    def expressed_coat(self, locus: str, rng: random.Random) -> str:
        """Categorical expression: one inherited allele, chosen deterministically."""
        return self.expressed_discrete(locus, rng)

    def expressed_discrete(self, locus: str, rng: random.Random) -> str:
        """Discrete morphology expression, chosen deterministically.

        Most loci express one inherited allele, picked by the caller-owned
        rng stream. The coat-pattern locus has one recessive allele,
        "starry": homozygous "starry" expresses "starry", a single "starry"
        allele always loses to the other (non-"starry") allele, so carriers
        hide the trait and it can reappear in later generations.
        """
        alleles = self.locus(locus)
        values = [str(a.value) for a in alleles]
        if locus == "pattern_type":
            non_starry = [v for v in values if v != "starry"]
            if not non_starry:
                return "starry"
            if len(non_starry) == 1:
                return non_starry[0]
        return values[rng.randint(0, len(values) - 1)]

    def to_dict(self) -> Dict[str, List[Dict[str, Any]]]:
        return {name: [a.to_dict() for a in self.locus(name)]
                for name in ALL_LOCI}

    @classmethod
    def from_dict(cls, data: Any) -> "Genome":
        """Strict structural parse; cross-parent provenance is checked later.

        Older saves that predate the morphology/personality loci load with
        safe homozygous defaults for the missing loci.
        """
        if not isinstance(data, dict):
            raise ValueError("Genome must be an object")
        missing = [name for name in REQUIRED_LOCI if name not in data]
        if missing:
            raise ValueError("Genome requires at least the loci "
                             f"{sorted(REQUIRED_LOCI)}; missing {sorted(missing)}")
        unknown = [name for name in data if name not in ALL_LOCI]
        if unknown:
            raise ValueError(f"Genome carries unknown loci {sorted(unknown)}")
        parsed: Dict[str, Tuple[Allele, ...]] = {}
        for name in ALL_LOCI:
            if name not in data:
                default = LOCUS_DEFAULTS[name]
                parsed[name] = (Allele(default), Allele(default))
                continue
            alleles = data[name]
            if not isinstance(alleles, list) or len(alleles) != ALLELES_PER_LOCUS:
                raise ValueError(f"Locus {name} must carry exactly two alleles")
            locus_alleles = []
            for allele in alleles:
                if not isinstance(allele, dict):
                    raise ValueError(f"Locus {name} alleles must be objects")
                value = allele.get("value")
                if name in COAT_LOCI or name == "eye_color":
                    if not _is_hex_color(value):
                        raise ValueError(f"Locus {name} allele value must be a hex color")
                elif name in DISCRETE_DOMAINS:
                    if value not in DISCRETE_DOMAINS[name]:
                        raise ValueError(
                            f"Locus {name} allele value {value!r} is not one of "
                            f"{list(DISCRETE_DOMAINS[name])}")
                else:
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError(f"Locus {name} allele value must be numeric")
                    lo, hi = LOCUS_RANGES[name]
                    value = float(value)
                    if not math.isfinite(value) or not lo <= value <= hi:
                        raise ValueError(
                            f"Locus {name} allele factor outside [{lo}, {hi}]")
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
                mutated = allele.get("mutated", False)
                if not isinstance(mutated, bool):
                    raise ValueError(f"Locus {name} allele mutated flag must be boolean")
                locus_alleles.append(Allele(value, parent_id, index, mutated))
            parsed[name] = tuple(locus_alleles)
        return cls(parsed["coat_base"], parsed["coat_accent"],
                   parsed["metabolic_rate"], parsed["fatigue_recovery"],
                   ear_shape=parsed["ear_shape"], tail_shape=parsed["tail_shape"],
                   eye_color=parsed["eye_color"], pattern_type=parsed["pattern_type"],
                   ear_size=parsed["ear_size"],
                   head_scale=parsed["head_scale"], eye_scale=parsed["eye_scale"],
                   curiosity_drive=parsed["curiosity_drive"],
                   boldness=parsed["boldness"],
                   social_affinity=parsed["social_affinity"])

    @classmethod
    def founder_genome(cls, appearance: MochlingAppearance, *,
                       metabolic_rate: float = 1.0,
                       fatigue_recovery: float = 1.0,
                       rng: Optional[random.Random] = None,
                       sample_pattern_type: bool = True) -> "Genome":
        """Homozygous genome derived from the ACTUAL rendered appearance.

        Arbitrary legacy appearances are preserved honestly: the alleles are
        the creature's real colors and morphology, never a curated palette the
        creature does not actually wear. Numeric factors are clamped to the
        narrow band. With `rng=None` the genome is exactly the historical
        homozygous founder genome. With a caller-owned deterministic `rng`
        (seeded from the world seed and founder index by the population
        runtime), morphology and eye loci become heterozygous: one allele is
        still the creature's actual value and the second is a varied valid
        choice, so offspring can inherit either. Coat colours and physiology
        factors are never overridden by the rng; explicit appearance colours
        always win.

        The coat-pattern locus is the one deliberate exception: with an rng
        (and `sample_pattern_type=True`) both alleles are drawn from the
        authored weighted `PATTERN_TYPES` distribution, so recessive "starry"
        carriers occur naturally and homozygous "starry" founders are a rare
        hatch. `sample_pattern_type=False` keeps the exact historical
        homozygous founder behaviour (and rng stream) for the canonical
        seed-42 scenario.
        """
        mr = _clamp_factor(float(metabolic_rate))
        fr = _clamp_factor(float(fatigue_recovery))
        coat_base = (Allele(appearance.base_color), Allele(appearance.base_color))
        coat_accent = (Allele(accent := appearance.accent_color), Allele(accent))
        morphology: Dict[str, Tuple[Allele, Allele]] = {}
        for name in MORPHOLOGY_LOCI:
            if name == "pattern_type":
                continue  # sampled below, not from the rendered appearance
            actual = getattr(appearance, name)
            if name in MORPH_DISCRETE_LOCI:
                if name == "eye_color":
                    actual = actual if _is_hex_color(actual) else LOCUS_DEFAULTS[name]
                elif actual not in DISCRETE_DOMAINS[name]:
                    actual = LOCUS_DEFAULTS[name]
            else:
                lo, hi = LOCUS_RANGES[name]
                actual = _clamp(float(actual), lo, hi)
            second = actual
            if rng is not None:
                if name in MORPH_DISCRETE_LOCI:
                    choices = [c for c in DISCRETE_DOMAINS[name] if c != actual]
                    second = choices[rng.randint(0, len(choices) - 1)] if choices else actual
                else:
                    step = CONTINUOUS_MUTATION_STEPS[name]
                    lo, hi = LOCUS_RANGES[name]
                    second = _clamp(actual + rng.uniform(-step, step), lo, hi)
            morphology[name] = (Allele(actual), Allele(second))
        if rng is not None and sample_pattern_type:
            first, second = rng.choices(PATTERN_TYPES, weights=PATTERN_FOUNDER_WEIGHTS,
                                        k=ALLELES_PER_LOCUS)
        else:
            actual = appearance.pattern_type
            if actual not in PATTERN_TYPES:
                actual = LOCUS_DEFAULTS["pattern_type"]
            first = second = actual
        morphology["pattern_type"] = (Allele(first), Allele(second))
        personality = {name: (Allele(1.0), Allele(1.0)) for name in PERSONALITY_LOCI}
        return cls(coat_base, coat_accent,
                    (Allele(mr), Allele(mr)), (Allele(fr), Allele(fr)),
                    **{**morphology, **personality})

    @classmethod
    def sample_child_genome(cls, genome_a: "Genome", genome_b: "Genome",
                            parent_id_a: str, parent_id_b: str,
                            rng: random.Random,
                            *, allow_mutation: bool = False) -> "Genome":
        """Recombine one allele per locus from each parent.

        Defaults to `allow_mutation=False` for exact historical Mendelian
        recombination; live births in `PopulationRuntime` pass
        `allow_mutation=True` so each locus takes one authored mutation roll
        (rare vivid/pastel coat colour or gentle coat jitter, a discrete morph
        hop, or a narrow continuous step).
        """
        sampled: Dict[str, Tuple[Allele, Allele]] = {}
        for name in ALL_LOCI:
            chosen = []
            for genome, parent_id in ((genome_a, parent_id_a), (genome_b, parent_id_b)):
                alleles = genome.locus(name)
                index = rng.randint(0, len(alleles) - 1)
                origin = alleles[index]
                chosen.append(Allele(origin.value, parent_id, index))
            sampled[name] = (chosen[0], chosen[1])
        if allow_mutation:
            for name in ALL_LOCI:
                sampled[name] = _mutate_locus_alleles(name, sampled[name], rng)
        return cls(sampled["coat_base"], sampled["coat_accent"],
                   sampled["metabolic_rate"], sampled["fatigue_recovery"],
                   ear_shape=sampled["ear_shape"], tail_shape=sampled["tail_shape"],
                   eye_color=sampled["eye_color"], pattern_type=sampled["pattern_type"],
                   ear_size=sampled["ear_size"],
                   head_scale=sampled["head_scale"], eye_scale=sampled["eye_scale"],
                   curiosity_drive=sampled["curiosity_drive"],
                   boldness=sampled["boldness"],
                   social_affinity=sampled["social_affinity"])


def apply_expression(physiology: PhysiologyEngine, genome: Genome) -> None:
    """Apply numeric expression ONCE from baseline values (idempotent).

    Only base_metabolism, fatigue_recovery and the curiosity novelty gain are
    modulated; every other engine parameter is left at the baseline so factor
    1.0 exactly preserves the PhysiologyEngine defaults.
    """
    physiology.base_metabolism = BASELINE_BASE_METABOLISM * genome.expressed_factor("metabolic_rate")
    physiology.fatigue_recovery = BASELINE_FATIGUE_RECOVERY * genome.expressed_factor("fatigue_recovery")
    physiology.curiosity_novelty_gain = (BASELINE_CURIOSITY_NOVELTY_GAIN
                                         * genome.expressed_factor("curiosity_drive"))


def check_expressed_consistency(life: "LifeRecord", appearance: MochlingAppearance,
                                physiology_params: Optional[Dict[str, float]] = None) -> None:
    """Reject NEW family data whose genome disagrees with saved appearance/body.

    Legacy saves without family metadata are exempt by construction (they get
    neutral records derived from their actual appearance and keep their saved
    body parameters untouched). Morphology agreement is checked against the
    expressed genome; coat colours must be one of the inherited (possibly
    mutated) alleles.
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
    for locus in MORPH_DISCRETE_LOCI:
        if str(getattr(appearance, locus)) not in {
                a.value for a in life.genome.locus(locus)}:
            raise ValueError(
                f"Saved {locus} {getattr(appearance, locus)!r} is not an inherited "
                f"morphology allele")
    for locus in MORPH_NUMERIC_LOCI:
        expected = life.genome.expressed_factor(locus)
        if abs(float(getattr(appearance, locus)) - expected) > _CONSISTENCY_TOLERANCE:
            raise ValueError(
                f"Saved {locus} {getattr(appearance, locus)} disagrees with the "
                f"expressed genome factor (expected {expected})")
    if physiology_params is None:
        return
    checks: List[Tuple[str, float, str, bool]] = [
        ("base_metabolism", BASELINE_BASE_METABOLISM, "metabolic_rate", True),
        ("fatigue_recovery", BASELINE_FATIGUE_RECOVERY, "fatigue_recovery", True),
        ("curiosity_novelty_gain", BASELINE_CURIOSITY_NOVELTY_GAIN,
         "curiosity_drive", False),
    ]
    for key, baseline, locus, required in checks:
        if key not in physiology_params:
            # Older saved physiology dicts may predate the curiosity gain
            # modulation; only a non-neutral factor makes the key mandatory.
            if required or life.genome.expressed_factor(locus) != 1.0:
                raise ValueError(f"Saved physiology lacks {key} for family consistency check")
            continue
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
                a.value != 1.0 for locus in NUMERIC_LOCI + PERSONALITY_LOCI
                for a in genome.locus(locus))):
            raise ValueError("Legacy phenotype requires a neutral founder genome")
        return cls(genome=genome,
                   parent_ids=tuple(parent_ids), generation=generation,
                   age_seconds=float(age), legacy_phenotype=legacy)


def neutral_life(appearance: MochlingAppearance, *, legacy_phenotype: bool = False) -> LifeRecord:
    """Neutral founder record derived from the actual appearance."""
    return LifeRecord(genome=Genome.founder_genome(appearance), legacy_phenotype=legacy_phenotype)


def inherited_pattern_seed(parent_a: MochlingAppearance,
                           parent_b: MochlingAppearance,
                           birth_index: int = 0,
                           rng: Optional[random.Random] = None) -> int:
    """Deterministic inherited visual pattern seed (never a new random draw).

    The two-argument legacy call is preserved exactly. When a `birth_index`
    (or an explicit `rng`) is passed by the population runtime on birth, the
    index is mixed into the parental base seed so every sibling from the same
    two parents renders a genuinely distinct coat pattern.
    """
    base = (int(parent_a.pattern_seed) * 1000003
            + int(parent_b.pattern_seed)) & 0x7FFFFFFF
    if birth_index == 0 and rng is None:
        return base
    mixed = (base * 1000003 + int(birth_index) * 999983) & 0x7FFFFFFF
    if rng is not None:
        mixed = (mixed * 1000003 + int(rng.random() * 2147483647.0)) & 0x7FFFFFFF
    return mixed
