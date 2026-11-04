"""Identity audit: can a Mochling tell *this* plant from *that* plant?

Read-only. Nothing here changes the world, the brain or the protocol. It measures
what the existing neural input and the existing memory format can and cannot carry.

The claim under test (from `docs/GARDEN-20261031.md` §3) is narrow and mechanical:

  a) `EngramContent.target_id` is stored but is *not* part of `to_vector()`, so an
     engram's neural projection cannot distinguish two instances of the same species.
  b) The retrieval key (15 dims) is shape 4 + colour 4 + rel_x/15 + rel_y/15 +
     dist/15 + body 4. Two visually identical plants therefore look *identical* to
     the retrieval system when the creature stands at the same relative offset,
     which is possible at both plants.
  c) Consequently an engram written at plant A is retrievable from plant B if the
     relative geometry and body state match, and an engram written at plant A from a
     different angle is *less* retrievable from plant A itself.

Prediction stated before running (see PR body): (a) holds exactly; for (b)/(c) the
same-geometry cross-instance cosine is 1.0 to float precision, and the same-instance
different-view cosine is materially below 1.0. Falsifier: if the cross-instance
same-geometry similarity is below 1.0, some instance channel exists in the
observation and this audit's conclusion is wrong.

    PYTHONPATH=. python artifacts/garden-20261031/harness/identity_audit.py
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from mochi.actions.schema import Action, ActionVerb                     # noqa: E402
from mochi.core.geometry import Vec2D                                   # noqa: E402
from mochi.memory.bank import EngramMemoryBank                          # noqa: E402
from mochi.memory.engram import (                                       # noqa: E402
    Engram, EngramContent, EngramMetadata, build_retrieval_key,
)
from mochi.memory.experience import process_experience                  # noqa: E402
from mochi.terrarium.habitat import TerrariumHabitat                   # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "identity-audit.json"
PROFILE = TerrariumHabitat.PROFILE_LAYERED_HABITAT
#: Relative offset used for the "same viewpoint" condition. Both plants can host it.
SAME_OFFSET = Vec2D(-1.2, 0.4)
#: A deliberately different viewpoint (still within reach), so geometry cannot match.
OTHER_OFFSET = Vec2D(0.55, 0.75)


def _habitat(mode: str = "g2_hidden") -> TerrariumHabitat:
    habitat = TerrariumHabitat(seed=42, profile=PROFILE)
    habitat.enable_garden(observation_mode=mode)
    return habitat


def _place(habitat, plant_id: str, offset: Vec2D):
    habitat.primary_creature.position = Vec2D(
        habitat.entities[plant_id].position.x + offset.x,
        habitat.entities[plant_id].position.y + offset.y)
    return habitat.get_observation()


def _cos(a, b) -> float:
    ta, tb = torch.tensor(a, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)
    return float(torch.dot(ta, tb) / (torch.norm(ta) * torch.norm(tb)))


def audit_target_id_in_vector() -> dict:
    """Two engrams for two *different* plant instances, identical in every neural dim."""
    def content(target_id=None, rel=(-1.2, 0.4, 1.26)):
        return EngramContent(
            perceptual_features=[1.0, 0.0, 0.0, 0.0,   # circle
                                 0.0, 1.0, 0.0, 0.0,   # green
                                 rel[0] / 15.0, rel[1] / 15.0, rel[2] / 15.0],
            body_state_before={"energy": 0.55, "hunger": 0.75,
                               "fatigue": 0.15, "curiosity": 0.60},
            action_verb="eat",
            outcome_delta={"delta_energy": 0.4, "delta_hunger": -0.6,
                           "reward": 1.8, "status": "success"},
            target_id=target_id)

    a = content("bush_terrace").to_vector()
    b = content("bush_terrace_2").to_vector()
    return {
        "vectors_bit_identical": bool(torch.equal(a, b)),
        "max_abs_difference": float((a - b).abs().max()),
        "vector_dim": int(a.shape[0]),
        "target_id_is_a_field_of_content": True,
        "target_id_is_in_the_vector": False if torch.equal(a, b) else "NOT PROVEN",
        "conclusion": ("The engram remembers which entity it involved as bookkeeping only: "
                       "the 24-d neural projection is identical for two different plants."),
    }


def audit_retrieval_key() -> dict:
    """Cosine similarity of the real retrieval keys across four placements."""
    habitat = _habitat()
    ids = sorted(habitat.garden.plants)
    first, second = ids[0], ids[1]

    keys = {
        "first_same_offset": build_retrieval_key(_place(habitat, first, SAME_OFFSET)),
        "second_same_offset": build_retrieval_key(_place(habitat, second, SAME_OFFSET)),
        "first_other_view": build_retrieval_key(_place(habitat, first, OTHER_OFFSET)),
        "second_other_view": build_retrieval_key(_place(habitat, second, OTHER_OFFSET)),
    }
    matrix = {}
    for left, right in combinations(keys, 2):
        matrix[f"{left}|{right}"] = round(_cos(keys[left], keys[right]), 12)

    cross_same = matrix[f"first_same_offset|second_same_offset"]
    same_instance_diff_view = matrix[f"first_same_offset|first_other_view"]
    cross_diff_view = matrix[f"first_other_view|second_other_view"]
    return {
        "plant_ids": ids,
        "plant_separation_units": round(
            habitat.entities[first].position.distance_to(habitat.entities[second].position), 3),
        "cosine_matrix": matrix,
        "cross_instance_same_geometry_cosine": cross_same,
        "same_instance_different_view_cosine": same_instance_diff_view,
        "cross_instance_different_view_cosine": cross_diff_view,
        "instance_channel_exists": bool(cross_same < 0.999999),
        "viewpoint_sensitivity": round(1.0 - same_instance_diff_view, 6),
        "conclusion": (
            "Two distinct plants observed from the same relative offset produce the same "
            "retrieval key; the same plant observed from a different offset does not. The "
            "memory system's notion of 'which thing' is therefore geometric, not object-bound."
            if cross_same >= 0.999999 else
            "A cross-instance difference was measured: some instance channel exists in the "
            "observation, and the geometric-only conclusion above is falsified."),
    }


def audit_retrieval_follows_geometry() -> dict:
    """Write two real engrams, then query from both plants."""
    habitat = _habitat()
    ids = sorted(habitat.garden.plants)
    first, second = ids[0], ids[1]
    bank = EngramMemoryBank(capacity=50)

    written = {}
    for label, plant_id, offset in (("engram_at_first", first, SAME_OFFSET),
                                    ("engram_at_second", second, OTHER_OFFSET)):
        habitat.primary_creature.position = Vec2D(
            habitat.entities[plant_id].position.x + offset.x,
            habitat.entities[plant_id].position.y + offset.y)
        observation = habitat.get_observation()
        outcome, deltas = habitat.apply_cognitive_action(
            Action(ActionVerb.EAT, plant_id), creature=habitat.primary_creature)
        engram, salience, written_flag, reasons = process_experience(
            observation, Action(ActionVerb.EAT, plant_id),
            outcome.executed_action, outcome, deltas,
            habitat.primary_creature.body_state, bank,
            tick=habitat.tick)
        if written_flag:
            written[label] = {
                "target_id": engram.content.target_id,
                "timestamp": engram.metadata.timestamp,
                "salience": round(salience, 4),
                "reasons": reasons,
            }
        # Regrow so the second harvest is possible in the same world.
        habitat.garden.plants[plant_id].portions = 1
        habitat.garden.restore_appearance(habitat)

    def query(plant_id, offset):
        observation = _place(habitat, plant_id, offset)
        key = build_retrieval_key(observation)
        hits = bank.retrieve(key, top_k=len(bank.engrams))
        return [(h[0].content.target_id, round(h[1], 6)) for h in hits]

    return {
        "engrams_written": written,
        "query_from_first_same_offset": query(first, SAME_OFFSET),
        "query_from_second_same_offset": query(second, SAME_OFFSET),
        "query_from_first_other_view": query(first, OTHER_OFFSET),
        "query_from_second_other_view": query(second, OTHER_OFFSET),
        "note": ("Rank 1 at a plant is whichever engram best matches the current geometry, "
                 "not whichever engram was written at that plant."),
    }


def main() -> int:
    result = {
        "generated_by": "artifacts/garden-20261031/harness/identity_audit.py",
        "observation_mode": "g2_hidden",
        "same_offset": [SAME_OFFSET.x, SAME_OFFSET.y],
        "other_offset": [OTHER_OFFSET.x, OTHER_OFFSET.y],
        "target_id_in_vector": audit_target_id_in_vector(),
        "retrieval_key": audit_retrieval_key(),
        "retrieval_behaviour": audit_retrieval_follows_geometry(),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
