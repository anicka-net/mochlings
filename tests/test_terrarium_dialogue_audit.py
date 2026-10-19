import pytest
from mochi.experiments.terrarium_dialogue_audit import compare_rows, default_matcher, replay_turn, strip_first_line, validate_inputs


class FakeContext:
    def __init__(self):
        self.token_ids = []
        self.appended = []

    def append_text(self, text, tokenizer):
        self.appended.append(text)
        self.token_ids.extend(tokenizer.encode(text))

    def clear(self):
        self.token_ids.clear()
        self.appended.clear()


class FakeTokenizer:
    def encode(self, text):
        return [ord(c) % 256 for c in text]


class FakeBrain:
    def __init__(self, memory_bank="bank_active", speech_reply="Hello Caretaker!\nExtra line"):
        self.memory_bank = memory_bank
        self.tokenizer = FakeTokenizer()
        self.context = FakeContext()
        self.reset_seed = None
        self.last_call_kwargs = {}
        self.speech_reply = speech_reply
        self.raise_on_generate = False

    def reset(self, seed=None):
        self.reset_seed = seed

    def generate_grounded_speech(self, observation, explicit_memories=None, temperature=0, max_new_tokens=16, current_question=None, previous_question=None):
        if self.raise_on_generate:
            raise RuntimeError("Simulated generation hardware error")
        self.last_call_kwargs = {
            "observation": observation,
            "explicit_memories": explicit_memories,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "current_question": current_question,
            "previous_question": previous_question,
        }
        return self.speech_reply


def make_sample_episode(seed=42, family="alpha"):
    turns = []
    for i in range(5):
        turns.append({
            "question": f"Question {i}?",
            "target": f"Target {i}",
            "kind": "fact" if i % 2 == 0 else "opinion",
            "observation": {"step": i},
            "memories": [f"mem_{i}"],
        })
    return {"seed": seed, "family": family, "turns": turns}


def make_sample_archive(seed=42, family="alpha", all_correct=True):
    ep = make_sample_episode(seed, family)
    for t in ep["turns"]:
        t["generated"] = t["target"]
        t["correct"] = all_correct
    return ep


def test_validate_inputs_success():
    episodes = [make_sample_episode(1), make_sample_episode(2)]
    archive = [make_sample_archive(1), make_sample_archive(2)]
    validate_inputs(episodes, archive, expected_seeds=[1, 2])


def test_validate_inputs_rejects_missing_and_duplicate_seeds():
    episodes = [make_sample_episode(1)]
    archive = [make_sample_archive(1), make_sample_archive(2)]
    with pytest.raises(ValueError, match="seeds do not match"):
        validate_inputs(episodes, archive, expected_seeds=[1, 2])

    dup_episodes = [make_sample_episode(1), make_sample_episode(1)]
    with pytest.raises(ValueError, match="duplicate seeds"):
        validate_inputs(dup_episodes, [make_sample_archive(1)], expected_seeds=[1])


def test_validate_inputs_rejects_mismatched_target_and_non_five_turns():
    episodes = [make_sample_episode(1)]
    archive = [make_sample_archive(1)]
    archive[0]["turns"][2]["target"] = "Different Target"
    with pytest.raises(ValueError, match="target.*mismatch"):
        validate_inputs(episodes, archive, expected_seeds=[1])

    short_ep = [make_sample_episode(1)]
    short_ep[0]["turns"] = short_ep[0]["turns"][:4]
    with pytest.raises(ValueError, match="exactly 5 turns"):
        validate_inputs(short_ep, [make_sample_archive(1)], expected_seeds=[1])


def test_replay_uses_separate_appended_segments():
    brain = FakeBrain()
    episode = make_sample_episode(101)
    prior_replies = ["Reply 0", "Reply 1"]

    result = replay_turn(brain, episode, index=2, prior_replies=prior_replies)

    expected_segments = [
        "Caretaker: Question 0?\nMochi:",
        " Reply 0\n",
        "Caretaker: Question 1?\nMochi:",
        " Reply 1\n",
        "Caretaker: Question 2?\nMochi:",
    ]
    assert brain.context.appended == expected_segments
    assert result.generated == "Hello Caretaker!"
    assert result.current_question == "Question 2?"
    assert result.previous_question == "Question 1?"
    assert result.digest is not None


def test_replay_changed_current_question_and_original_previous_question():
    brain = FakeBrain()
    episode = make_sample_episode(101)
    prior_replies = ["Prior gold 0"]

    result = replay_turn(
        brain,
        episode,
        index=1,
        prior_replies=prior_replies,
        question="Substituted custom question?",
    )

    assert result.current_question == "Substituted custom question?"
    assert result.previous_question == "Question 0?"
    assert brain.last_call_kwargs["current_question"] == "Substituted custom question?"
    assert brain.last_call_kwargs["previous_question"] == "Question 0?"
    assert brain.context.appended[-1] == "Caretaker: Substituted custom question?\nMochi:"


def test_replay_empty_memories_and_decode_hooks():
    brain = FakeBrain()
    episode = make_sample_episode(101)
    episode["turns"][0]["memories"] = []

    obs_decoded = []
    mem_decoded = []

    def custom_obs_decode(obs):
        obs_decoded.append(obs)
        return {"decoded": True}

    def custom_mem_decode(mems):
        mem_decoded.append(mems)
        return []

    result = replay_turn(
        brain,
        episode,
        index=0,
        prior_replies=[],
        observation_decode=custom_obs_decode,
        memory_decode=custom_mem_decode,
    )

    assert obs_decoded == [{"step": 0}]
    assert mem_decoded == []
    assert brain.last_call_kwargs["explicit_memories"] == []
    assert result.previous_question == ""


def test_replay_restores_memory_bank_on_generation_error():
    brain = FakeBrain(memory_bank="secure_vault")
    brain.raise_on_generate = True
    episode = make_sample_episode(101)

    with pytest.raises(RuntimeError, match="Simulated generation hardware error"):
        replay_turn(brain, episode, index=0, prior_replies=[])

    assert brain.memory_bank == "secure_vault"


def test_first_line_stripping_and_fallback():
    assert strip_first_line("") == "..."
    assert strip_first_line("   \nNext line") == "..."
    assert strip_first_line("   Answer line   \nSecond line") == "Answer line"


def test_compare_rows_detects_rescue_harm_and_errors():
    baseline = [
        {"seed": 1, "turn_index": 0, "kind": "fact", "correct": False, "generated": "Wrong 0"},
        {"seed": 1, "turn_index": 1, "kind": "fact", "correct": True, "generated": "Right 1"},
        {"seed": 2, "turn_index": 0, "kind": "opinion", "correct": False, "generated": "Wrong 2"},
    ]
    rows = [
        {"seed": 1, "turn_index": 0, "kind": "fact", "correct": True, "generated": "Fixed 0"},
        {"seed": 1, "turn_index": 1, "kind": "fact", "correct": False, "generated": "Broke 1"},
        {"seed": 2, "turn_index": 0, "kind": "opinion", "correct": False, "generated": "Still Wrong"},
    ]

    res = compare_rows(rows, baseline)
    assert res["total"] == 3
    assert res["count"] == 1
    assert res["baseline_count"] == 1
    assert res["rescued"] == 1
    assert res["harmed"] == 1
    assert res["unchanged"] == 1
    assert len(res["errors"]) == 2

    fact_stats = res["by_kind"]["fact"]
    assert fact_stats["rescued"] == 1
    assert fact_stats["harmed"] == 1


def test_compare_rows_rejects_duplicates_and_coverage():
    base = [{"seed": 1, "index": 0, "kind": "fact", "correct": True}]
    dup_rows = [
        {"seed": 1, "index": 0, "kind": "fact", "correct": True},
        {"seed": 1, "index": 0, "kind": "fact", "correct": True},
    ]
    with pytest.raises(ValueError, match="Duplicate row"):
        compare_rows(dup_rows, base)

    mismatch_cov = [{"seed": 2, "index": 0, "kind": "fact", "correct": True}]
    with pytest.raises(ValueError, match="identical .* coverage"):
        compare_rows(mismatch_cov, base)


def test_replay_decodes_individual_memories_and_caps_context():
    from mochi.brain.causal import RollingInteractionContext
    brain = FakeBrain()
    brain.context = RollingInteractionContext(max_tokens=20)
    brain.tokenizer.encode = lambda text, add_special_tokens=False: [ord(c) for c in text]
    episode = make_sample_episode(101)
    decoded = []
    def decode(item):
        assert isinstance(item, str)
        decoded.append(item)
        return "decoded:" + item
    result = replay_turn(brain, episode, 1, ["gold response"], memory_decode=decode)
    assert decoded == ["mem_1"]
    assert brain.last_call_kwargs["explicit_memories"] == ["decoded:mem_1"]
    assert result.input_token_ids == [ord(c) for c in "Caretaker: Question 1?\nMochi:"][-20:]
    assert brain.memory_bank == "bank_active"
    changed = replay_turn(brain, episode, 1, ["other"], question="Q?")
    assert changed.digest != result.digest


def test_matcher_controls_and_plan_hash_rejection(tmp_path):
    import hashlib
    import json
    from mochi.experiments.terrarium_dialogue import equivalent
    from mochi.experiments.terrarium_dialogue_diagnosis import run
    assert equivalent("Hello", "Hi!")
    assert not equivalent("I am hungry.", "I am sleepy.")
    assert not equivalent("I want to rest.", "I am sleepy.")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"synthetic")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"checkpoint":str(checkpoint), "checkpoint_sha256":"wrong"}))
    with pytest.raises(ValueError, match="checkpoint SHA mismatch"):
        run(plan, tmp_path / "output")
    assert not (tmp_path / "output").exists()
