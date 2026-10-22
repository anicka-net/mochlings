"""Action validity masking and bounded exploratory action selection for Mochlings."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Collection, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from mochi.actions.schema import Action, ActionVerb
from mochi.actions.validator import DEFAULT_CONTACT_THRESHOLD, within_contact
from mochi.perception.observation import CaretakerGesture, Observation, PerceivedEntity


@dataclass
class SelectionTelemetry:
    """Detailed record of neural policy output and organism action-selection decisions."""

    raw_verb_probs: Dict[str, float]
    valid_verb_mask: Dict[str, bool]
    post_mask_verb_probs: Dict[str, float]
    target_probabilities: List[float]
    exploration_probability: float
    exploration_fired: bool
    selected_verb: str
    selected_target_id: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_verb_probs": self.raw_verb_probs,
            "valid_verb_mask": self.valid_verb_mask,
            "post_mask_verb_probs": self.post_mask_verb_probs,
            "target_probabilities": [round(p, 4) for p in self.target_probabilities],
            "exploration_probability": round(self.exploration_probability, 4),
            "exploration_fired": self.exploration_fired,
            "selected_verb": self.selected_verb,
            "selected_target_id": self.selected_target_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SelectionTelemetry:
        return cls(
            raw_verb_probs=dict(data.get("raw_verb_probs", {})),
            valid_verb_mask=dict(data.get("valid_verb_mask", {})),
            post_mask_verb_probs=dict(data.get("post_mask_verb_probs", {})),
            target_probabilities=list(data.get("target_probabilities", [])),
            exploration_probability=float(data.get("exploration_probability", 0.0)),
            exploration_fired=bool(data.get("exploration_fired", False)),
            selected_verb=str(data.get("selected_verb", "wait")),
            selected_target_id=data.get("selected_target_id"),
        )


def preferred_visible_target_id(target_logits: torch.Tensor, slots: List[Optional[str]]) -> Optional[str]:
    """Resolve the LOOK pointer with its null slot excluded, without consuming RNG."""
    count = min(len(slots), target_logits.numel() - 1)
    if count <= 0:
        return None
    return slots[int(target_logits[1:1 + count].argmax().item())]


def compute_valid_action_mask(
    observation: Observation,
    verb_list: List[ActionVerb],
    contact_threshold: float = DEFAULT_CONTACT_THRESHOLD,
    reach_distance: float = 1.0,
    is_known_harmful: bool = False,
    supported_verbs: Optional[Collection[ActionVerb]] = None,
    preferred_target_id: Optional[str] = None,
) -> torch.Tensor:
    """Compute boolean validity mask for action verbs.

    Rules:
    - WAIT: Unconditionally valid.
    - LOOK: Visible targets, with a one-tick cooldown on immediately repeating
      inspection of the neural-preferred reachable cue. This is an explicit
      action-selection policy; other verbs and targets remain neural choices.
    - APPROACH: Valid if at least one entity has distance > contact_threshold.
      When the organism is already at contact distance (<= contact_threshold) with an entity,
      The contact-exploration policy blocks APPROACH unless leaving a known
      harmful contact or responding to a caretaker pointing elsewhere. Target
      selection still masks redundant approaches to the current contact.
    - RETREAT: Valid if at least one entity is perceived.
    - EAT: Valid only if at least one entity has distance <= reach_distance.
    """
    entities = observation.perceived_entities
    has_entities = len(entities) > 0
    at_contact = any(within_contact(e.distance, contact_threshold) for e in entities)
    has_distant_candidate = any(not within_contact(e.distance, contact_threshold) for e in entities)

    if at_contact:
        caretaker = observation.caretaker
        pointed = None
        if caretaker is not None and caretaker.present and caretaker.gesture_type == CaretakerGesture.POINT:
            pointed = next((e for e in entities if e.id == caretaker.pointed_entity_id), None)
            if pointed is None and 0 <= caretaker.pointed_entity_slot < len(entities):
                pointed = sorted(entities, key=lambda e: e.distance)[caretaker.pointed_entity_slot]
        can_approach = has_distant_candidate and (is_known_harmful or (pointed is not None and not within_contact(pointed.distance, contact_threshold)))
    else:
        can_approach = has_distant_candidate

    has_reach_candidate = any(e.distance <= reach_distance for e in entities)
    working = observation.working_state
    preferred = next((e for e in entities if e.id == preferred_target_id), None)
    repeat_inspection = (
        preferred is not None and preferred.distance <= reach_distance
        and working.last_action == ActionVerb.LOOK and working.recently_inspected
        and working.ticks_since_action <= 1 and working.matches_target(preferred)
    )

    mask = torch.zeros(len(verb_list), dtype=torch.bool)
    for idx, verb in enumerate(verb_list):
        if supported_verbs is not None and verb not in supported_verbs:
            mask[idx] = False
            continue
        if verb == ActionVerb.WAIT:
            mask[idx] = True
        elif verb == ActionVerb.LOOK:
            mask[idx] = has_entities and not repeat_inspection
        elif verb == ActionVerb.APPROACH:
            mask[idx] = can_approach
        elif verb == ActionVerb.RETREAT:
            mask[idx] = has_entities
        elif verb == ActionVerb.EAT:
            mask[idx] = has_reach_candidate
        elif verb == ActionVerb.PUSH:
            mask[idx] = has_reach_candidate

    return mask


def apply_target_validity_mask(
    verb: ActionVerb,
    target_logits: torch.Tensor,
    observation: Observation,
    slot_to_entity_id: List[Optional[str]],
    contact_threshold: float = DEFAULT_CONTACT_THRESHOLD,
    reach_distance: float = 1.0,
) -> torch.Tensor:
    """Mask target-pointer slots exactly as the acting selector does.

    Deterministic and RNG-free: applies the verb-specific validity rules
    (APPROACH invalid at contact, EAT/PUSH invalid beyond reach) plus the
    None/unknown-slot masking. Verb choice and the null-slot rule stay with
    the caller so actual selection and counterfactual replay share one
    implementation of the physical constraints.
    """
    masked = target_logits.clone()
    for col in range(len(slot_to_entity_id) + 1, masked.size(0)):
        masked[col] = -1e9

    for s_idx, eid in enumerate(slot_to_entity_id):
        slot_col = s_idx + 1
        if slot_col >= masked.size(0):
            break
        if eid is None:
            masked[slot_col] = -1e9
            continue
        ent = next((e for e in observation.perceived_entities if e.id == eid), None)
        if ent is None:
            masked[slot_col] = -1e9
            continue
        if verb == ActionVerb.APPROACH and within_contact(ent.distance, contact_threshold):
            masked[slot_col] = -1e9
        elif verb in (ActionVerb.EAT, ActionVerb.PUSH) and ent.distance > reach_distance:
            masked[slot_col] = -1e9
    return masked


class OrganismActionSelector:
    """Separates pure neural model policy from organism action-selection policy.

    Applies:
    1. Action validity masking (masks physically impossible or redundant actions);
    2. Bounded exploration (curiosity/hunger modulated sampling for novel/contact states);
    3. Seeded deterministic execution with complete audit telemetry.
    """

    def __init__(
        self,
        verb_list: List[ActionVerb],
        contact_threshold: float = DEFAULT_CONTACT_THRESHOLD,
        reach_distance: float = 1.0,
        p_base: float = 0.05,
        w_curiosity: float = 0.35,
        w_hunger: float = 0.25,
        w_harmful: float = 0.80,
        p_max: float = 0.40,
        seed: Optional[int] = None,
    ) -> None:
        self.verb_list = verb_list
        self.contact_threshold = contact_threshold
        self.reach_distance = reach_distance
        self.p_base = p_base
        self.w_curiosity = w_curiosity
        self.w_hunger = w_hunger
        self.w_harmful = w_harmful
        self.p_max = p_max
        self.rng = random.Random(seed)

    def set_seed(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def select_action(
        self,
        verb_logits: torch.Tensor,
        target_logits: torch.Tensor,
        observation: Observation,
        slot_to_entity_id: List[Optional[str]],
        is_known_harmful: bool = False,
        supported_verbs: Optional[Collection[ActionVerb]] = None,
    ) -> Tuple[Action, SelectionTelemetry]:
        """Select action via post-mask probability calculation and bounded exploration."""
        bsz = verb_logits.size(0)
        v_logits = verb_logits[0].detach().cpu()
        t_logits = target_logits[0].detach().cpu()

        raw_verb_probs_t = F.softmax(v_logits, dim=-1)
        raw_verb_probs = {
            self.verb_list[i].value: round(raw_verb_probs_t[i].item(), 4)
            for i in range(len(self.verb_list))
        }

        # 1. Action Validity Mask
        verb_mask = compute_valid_action_mask(
            observation,
            self.verb_list,
            contact_threshold=self.contact_threshold,
            reach_distance=self.reach_distance,
            is_known_harmful=is_known_harmful,
            supported_verbs=supported_verbs,
            preferred_target_id=preferred_visible_target_id(t_logits, slot_to_entity_id),
        )
        valid_verb_mask_dict = {
            self.verb_list[i].value: bool(verb_mask[i].item())
            for i in range(len(self.verb_list))
        }

        masked_v_logits = v_logits.clone()
        masked_v_logits[~verb_mask] = -1e9
        post_mask_verb_probs_t = F.softmax(masked_v_logits, dim=-1)
        post_mask_verb_probs = {
            self.verb_list[i].value: round(post_mask_verb_probs_t[i].item(), 4)
            for i in range(len(self.verb_list))
        }

        # 2. Bounded Exploration Calculation
        body = observation.body_state
        curiosity = getattr(body, "curiosity", 0.0)
        hunger = getattr(body, "hunger", 0.0)

        # Check if at contact with an unknown or inspectable entity
        at_contact = any(within_contact(e.distance, self.contact_threshold) for e in observation.perceived_entities)
        has_entities = len(observation.perceived_entities) > 0

        p_explore = 0.0
        if has_entities and at_contact and (curiosity >= 0.30 or hunger >= 0.35):
            raw_p = (
                self.p_base
                + self.w_curiosity * curiosity
                + self.w_hunger * hunger
                - (self.w_harmful if is_known_harmful else 0.0)
            )
            p_explore = max(0.0, min(self.p_max, raw_p))

        exploration_fired = False
        if p_explore > 0.0 and self.rng.random() < p_explore:
            exploration_fired = True
            # Sample from valid verbs with modest temperature (tau=0.7) using selector's deterministic RNG
            tau_logits = masked_v_logits / 0.7
            sample_probs = F.softmax(tau_logits, dim=-1).tolist()
            verb_idx = self.rng.choices(range(len(self.verb_list)), weights=sample_probs, k=1)[0]
        else:
            # Deterministic greedy argmax over post-mask probabilities
            verb_idx = int(torch.argmax(masked_v_logits).item())

        selected_verb = self.verb_list[verb_idx]

        # 3. Target Selection (pointer head conditioned on chosen verb)
        # Mask target slots based on chosen verb constraints
        target_probs_raw = F.softmax(t_logits, dim=-1).tolist()

        if selected_verb == ActionVerb.WAIT:
            # Null target (Slot 0)
            target_idx = 0
            selected_target_id = None
        else:
            masked_t_logits = apply_target_validity_mask(
                selected_verb, t_logits, observation, slot_to_entity_id,
                self.contact_threshold, self.reach_distance,
            )

            # Null slot 0 is invalid if an active motor action was chosen and entities exist
            if has_entities:
                masked_t_logits[0] = -1e9

            target_idx = int(torch.argmax(masked_t_logits).item())
            selected_target_id = None
            if 0 < target_idx <= len(slot_to_entity_id):
                selected_target_id = slot_to_entity_id[target_idx - 1]
            elif selected_target_id is None and observation.perceived_entities:
                # Fallback to closest valid entity for the verb
                valid_ents = [
                    e for e in observation.perceived_entities
                    if (selected_verb != ActionVerb.APPROACH or not within_contact(e.distance, self.contact_threshold))
                    and (selected_verb not in (ActionVerb.EAT, ActionVerb.PUSH) or e.distance <= self.reach_distance)
                ]
                if valid_ents:
                    selected_target_id = min(valid_ents, key=lambda e: e.distance).id

        telemetry = SelectionTelemetry(
            raw_verb_probs=raw_verb_probs,
            valid_verb_mask=valid_verb_mask_dict,
            post_mask_verb_probs=post_mask_verb_probs,
            target_probabilities=target_probs_raw,
            exploration_probability=p_explore,
            exploration_fired=exploration_fired,
            selected_verb=selected_verb.value,
            selected_target_id=selected_target_id,
        )

        return Action(verb=selected_verb, target_id=selected_target_id), telemetry
