"""Generic experiment-data helpers for contrastive episodes and balanced index sampling."""

import copy

REQUIRED_PHRASE_KEYS = ("greeting", "thanks", "state", "need", "hungry", "sleepy", "why")
INTENT_KEYS = ("state", "need", "hungry", "sleepy")


def intent_contrasts(seed, snapshot, phrases, answers, reasons, variants=2):
    """Generate 4*variants five-turn counterfactual episodes across intents."""
    if isinstance(variants, bool) or not isinstance(variants, int) or variants <= 0:
        raise ValueError("variants must be a positive integer (reject bool)")

    if not isinstance(snapshot, dict) or "observation" not in snapshot or "memories" not in snapshot:
        raise ValueError("snapshot must be a dict containing 'observation' and 'memories'")

    if not isinstance(phrases, dict):
        raise ValueError("phrases must be a dictionary")
    for key in REQUIRED_PHRASE_KEYS:
        if key not in phrases or not isinstance(phrases[key], (list, tuple)) or len(phrases[key]) == 0:
            raise ValueError(f"phrases must contain non-empty sequence for required key: {key!r}")
        for q in phrases[key]:
            if not isinstance(q, str) or not q:
                raise ValueError(f"phrases[{key!r}] contains empty or non-string question")

    if not isinstance(answers, dict):
        raise ValueError("answers must be a dictionary")
    for intent in INTENT_KEYS:
        if intent not in answers or not isinstance(answers[intent], str) or not answers[intent]:
            raise ValueError(f"answers must contain non-empty target string for: {intent!r}")

    if not isinstance(reasons, dict):
        raise ValueError("reasons must be a dictionary")
    for intent in INTENT_KEYS:
        if intent not in reasons or not isinstance(reasons[intent], str) or not reasons[intent]:
            raise ValueError(f"reasons must contain non-empty explanation string for: {intent!r}")

    episodes = []
    for variant in range(variants):
        var_idx = seed + variant
        q_greeting = phrases["greeting"][var_idx % len(phrases["greeting"])]
        q_thanks = phrases["thanks"][var_idx % len(phrases["thanks"])]
        q_why = phrases["why"][var_idx % len(phrases["why"])]

        for intent in INTENT_KEYS:
            q_intent = phrases[intent][var_idx % len(phrases[intent])]
            target_ans = answers[intent]
            target_reason = reasons[intent]

            specs = [(q_greeting, "Hi!", "greeting"),
                     (q_thanks, "You are welcome.", "thanks"),
                     (q_greeting, "Hi!", "greeting"),
                     (q_intent, target_ans, intent), (q_why, target_reason, "why")]
            turns = [{"question": q, "target": target, "kind": kind,
                      "observation": copy.deepcopy(snapshot["observation"]),
                      "memories": copy.deepcopy(snapshot["memories"])}
                     for q, target, kind in specs]

            episode = {
                "seed": seed,
                "family": "intent_contrast",
                "pair_id": f"{seed}:{variant}",
                "intent": intent,
                "variant": variant,
                "physical_intervention": None,
                "cue_variant": 0,
                "turns": turns,
            }
            episodes.append(episode)

    return episodes


def balanced_indices(rng, groups, count):
    """Draw count indices with replacement, uniformly over groups and group elements."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer (reject bool)")
    if count == 0:
        return []

    if not isinstance(groups, dict) or not groups:
        raise ValueError("groups must be a non-empty mapping when count > 0")

    for k, v in groups.items():
        if not v:
            raise ValueError(f"group {k!r} must be non-empty when count > 0")

    kinds = list(groups)
    selected = []
    for _ in range(count):
        k = rng.choice(kinds)
        selected.append(rng.choice(groups[k]))
    return selected
