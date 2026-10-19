"""Generic replay helpers drafted by Gemini; reviewed locally by Codex."""
import hashlib
import json
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple, Union


def identity(x: Any) -> Any:
    """Default pass-through decode function."""
    return x


def default_matcher(generated: str, target: str) -> bool:
    """Deterministic string equality matcher after whitespace normalization."""
    return generated.strip().lower() == target.strip().lower()


def strip_first_line(text: str) -> str:
    """Preserve dialogue first-line stripping convention with '...' fallback."""
    if not text:
        return "..."
    first_line = text.split("\n", 1)[0].strip()
    return first_line if first_line else "..."


class ReplayResult(NamedTuple):
    generated: str
    input_token_ids: List[int]
    seconds: float
    current_question: str
    previous_question: Optional[str]
    digest: str

    @property
    def sha256(self) -> str:
        return self.digest


def validate_inputs(
    episodes: Sequence[Dict[str, Any]],
    archive: Sequence[Dict[str, Any]],
    expected_seeds: Sequence[int],
) -> None:
    """Validate episodes and archived results against expected seed specifications.

    Enforces exact distinct seed sets, matching seed/family, matching question/target/kind
    at every turn, and exactly five turns per episode.
    """
    exp_seeds_set: Set[int] = set(expected_seeds)
    if len(exp_seeds_set) != len(expected_seeds):
        raise ValueError("expected_seeds must not contain duplicate seeds")

    ep_seeds = [e["seed"] for e in episodes]
    if len(ep_seeds) != len(set(ep_seeds)):
        raise ValueError("episodes contains duplicate seeds")
    if set(ep_seeds) != exp_seeds_set:
        raise ValueError(f"episodes seeds do not match expected seeds: {set(ep_seeds)} vs {exp_seeds_set}")

    ar_seeds = [a["seed"] for a in archive]
    if len(ar_seeds) != len(set(ar_seeds)):
        raise ValueError("archive contains duplicate seeds")
    if set(ar_seeds) != exp_seeds_set:
        raise ValueError(f"archive seeds do not match expected seeds: {set(ar_seeds)} vs {exp_seeds_set}")

    ep_map = {e["seed"]: e for e in episodes}
    ar_map = {a["seed"]: a for a in archive}

    for seed in exp_seeds_set:
        ep = ep_map[seed]
        ar = ar_map[seed]

        if ep.get("family") != ar.get("family"):
            raise ValueError(f"Seed {seed} family mismatch: {ep.get('family')} vs {ar.get('family')}")

        ep_turns = ep.get("turns", [])
        ar_turns = ar.get("turns", [])

        if len(ep_turns) != 5:
            raise ValueError(f"Seed {seed} in episodes must have exactly 5 turns, found {len(ep_turns)}")
        if len(ar_turns) != 5:
            raise ValueError(f"Seed {seed} in archive must have exactly 5 turns, found {len(ar_turns)}")

        for t_idx in range(5):
            t_ep = ep_turns[t_idx]
            t_ar = ar_turns[t_idx]
            for field in ("question", "target", "kind"):
                if t_ep.get(field) != t_ar.get(field):
                    raise ValueError(
                        f"Seed {seed} turn {t_idx} field '{field}' mismatch: "
                        f"{t_ep.get(field)!r} vs {t_ar.get(field)!r}"
                    )
            if "generated" not in t_ar or "correct" not in t_ar:
                raise ValueError(f"Archive seed {seed} turn {t_idx} missing 'generated' or 'correct'")


def replay_turn(
    brain: Any,
    episode: Dict[str, Any],
    index: int,
    prior_replies: Sequence[str],
    question: Optional[str] = None,
    observation_decode: Callable[[Any], Any] = identity,
    memory_decode: Callable[[Any], Any] = identity,
) -> ReplayResult:
    """Replay a deterministic dialogue turn.

    Temporarily isolates the memory bank, resets the brain to seed, and appends
    turns as separate segments. Captures input token IDs before generation,
    applies first-line stripping, and returns execution metrics with a SHA256 digest.
    """
    if len(prior_replies) != index:
        raise ValueError(f"Expected exactly {index} prior replies, got {len(prior_replies)}")

    turns = episode.get("turns", [])
    if index < 0 or index >= len(turns):
        raise IndexError(f"Turn index {index} out of bounds for episode with {len(turns)} turns")

    target_turn = turns[index]
    current_question = question if question is not None else target_turn["question"]
    previous_question = turns[index - 1]["question"] if index > 0 else ""

    stored_obs = target_turn.get("observation", {})
    stored_mems = target_turn.get("memories", [])

    decoded_obs = observation_decode(stored_obs)
    decoded_mems = [memory_decode(m) for m in stored_mems]

    old_memory_bank = brain.memory_bank
    brain.memory_bank = None
    try:
        brain.reset(seed=episode["seed"])
        brain.context.clear()

        for t in range(index):
            orig_q = turns[t]["question"]
            reply = prior_replies[t]
            brain.context.append_text(f"Caretaker: {orig_q}\nMochi:", brain.tokenizer)
            brain.context.append_text(f" {reply}\n", brain.tokenizer)

        brain.context.append_text(f"Caretaker: {current_question}\nMochi:", brain.tokenizer)

        input_token_ids = list(brain.context.token_ids)

        t0 = time.perf_counter()
        raw_generated = brain.generate_grounded_speech(
            decoded_obs,
            explicit_memories=decoded_mems,
            temperature=0,
            max_new_tokens=16,
            current_question=current_question,
            previous_question=previous_question,
        )
        seconds = time.perf_counter() - t0

        cleaned_generated = strip_first_line(raw_generated)

        digest_payload = {
            "observation": stored_obs,
            "memories": stored_mems,
            "input_token_ids": input_token_ids,
            "current_question": current_question,
            "previous_question": previous_question,
        }
        canonical_json = json.dumps(digest_payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

        return ReplayResult(
            generated=cleaned_generated,
            input_token_ids=input_token_ids,
            seconds=seconds,
            current_question=current_question,
            previous_question=previous_question,
            digest=digest,
        )
    finally:
        brain.memory_bank = old_memory_bank


def compare_rows(
    rows: Sequence[Dict[str, Any]],
    baseline: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare experimental rows against baseline rows.

    Requires exact unique (seed, index) coverage and identical kind. Produces count,
    total, by_kind counts, and rescued/harmed/unchanged metrics along with an error table.
    """
    def extract_key(r: Dict[str, Any]) -> Tuple[int, int]:
        idx = r.get("turn_index") if "turn_index" in r else r.get("index")
        if idx is None:
            raise ValueError("Row missing turn index key ('turn_index' or 'index')")
        return (r["seed"], int(idx))

    rows_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for r in rows:
        key = extract_key(r)
        if key in rows_map:
            raise ValueError(f"Duplicate row for (seed, index): {key}")
        rows_map[key] = r

    base_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for b in baseline:
        key = extract_key(b)
        if key in base_map:
            raise ValueError(f"Duplicate baseline row for (seed, index): {key}")
        base_map[key] = b

    if set(rows_map.keys()) != set(base_map.keys()):
        raise ValueError("Rows and baseline must have exact identical (seed, index) coverage")

    total = len(rows_map)
    count = 0
    baseline_count = 0
    rescued = 0
    harmed = 0
    unchanged = 0

    by_kind: Dict[str, Dict[str, int]] = {}
    errors: List[Dict[str, Any]] = []

    for key in sorted(rows_map.keys()):
        r = rows_map[key]
        b = base_map[key]

        r_kind = r.get("kind")
        b_kind = b.get("kind")
        if r_kind != b_kind:
            raise ValueError(f"Kind mismatch at {key}: {r_kind!r} vs {b_kind!r}")

        kind = str(r_kind)
        if kind not in by_kind:
            by_kind[kind] = {
                "total": 0,
                "count": 0,
                "baseline_count": 0,
                "rescued": 0,
                "harmed": 0,
                "unchanged": 0,
            }

        by_kind[kind]["total"] += 1

        r_corr = bool(r.get("correct"))
        b_corr = bool(b.get("correct"))

        if r_corr:
            count += 1
            by_kind[kind]["count"] += 1
        if b_corr:
            baseline_count += 1
            by_kind[kind]["baseline_count"] += 1

        if not b_corr and r_corr:
            rescued += 1
            by_kind[kind]["rescued"] += 1
        elif b_corr and not r_corr:
            harmed += 1
            by_kind[kind]["harmed"] += 1
        else:
            unchanged += 1
            by_kind[kind]["unchanged"] += 1

        if not b_corr:
            errors.append({
                "seed": key[0],
                "turn_index": key[1],
                "kind": kind,
                "baseline_generated": b.get("generated"),
                "baseline_correct": b.get("correct"),
                "generated": r.get("generated"),
                "correct": r.get("correct"),
            })

    return {
        "total": total,
        "count": count,
        "baseline_count": baseline_count,
        "rescued": rescued,
        "harmed": harmed,
        "unchanged": unchanged,
        "by_kind": by_kind,
        "errors": errors,
    }
