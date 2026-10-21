"""Regression cases reproduced on c85bb64, including real historical artifacts."""
import json
import random
from dataclasses import replace

import pytest
import torch
from transformers import GPT2Config

from mochi.actions import ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.checkpoints import CHECKPOINT_CATALOG, resolve_checkpoint, sha256_file
from mochi.grounding.caretaker_curriculum import CaretakerCurriculumGenerator
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.persistence import TerrariumSaveManager
from mochi.terrarium.session import TerrariumSession


@pytest.fixture(scope='module')
def brains():
    return [TerrariumSession(checkpoint_path=CHECKPOINT_CATALOG[cid].local_path) for cid in ("mvp-0.7b", "mvp-0.10", "mvp-0.11")]


def test_cross_checkpoint_save_rejected_without_mutation(brains, tmp_path):
    a, b = brains[:2]
    a.reset_world(); b.reset_world(seed=99)
    a.habitat.tick = 17
    path = tmp_path / 'save.json'
    a.dispatch_command(dict(command='save_world', filepath=str(path)))
    tick_before = b.habitat.tick
    position_before = b.habitat.creature_pos
    seq_before = b.last_applied_player_seq
    with pytest.raises(ValueError, match='identity'):
        b.dispatch_command(dict(command='load_world', filepath=str(path), player_seq=999))
    assert b.habitat.tick == tick_before
    assert b.habitat.creature_pos == position_before
    assert b.last_applied_player_seq == seq_before


@pytest.mark.parametrize('field', ['model_name', 'ancestor_hash', 'ancestor_revision'])
def test_save_ancestor_identity_checked(brains, field):
    a = brains[0]
    data = TerrariumSaveManager.save_to_dict(a.habitat, a.memory_bank, a.appearance, str(a.checkpoint_path), brain=a.brain)
    data['brain'][field] = 'wrong'
    with pytest.raises(ValueError, match='identity'):
        TerrariumSaveManager.restore_from_dict(data, habitat=a.habitat, brain=a.brain)


@pytest.mark.parametrize('version', ['999', '1.0', '1.1', None])
def test_unsupported_save_schema_rejected(brains, version):
    a=brains[0]
    data = TerrariumSaveManager.save_to_dict(a.habitat, a.memory_bank, a.appearance, str(a.checkpoint_path), brain=a.brain)
    data['format_version'] = version
    data['tick'] = 999
    tick = a.habitat.tick
    with pytest.raises(ValueError, match='version'):
        TerrariumSaveManager.restore_from_dict(data, habitat=a.habitat, brain=a.brain)
    assert a.habitat.tick == tick


def test_stale_release_does_not_cancel_newer_grab():
    h = TerrariumHabitat()
    assert h.begin_grab('red_berry', seq=12)
    pos = h.entities['red_berry'].position
    assert not h.end_grab('red_berry', 1, 1, seq=11)
    assert h.held_entity_id == 'red_berry'
    assert h.entities['red_berry'].position == pos
    assert h.end_grab('red_berry', 2, 2, seq=13)
    assert not h.move_grabbed('red_berry', 3, 3, seq=12)
    assert h.held_entity_id is None
    assert h.entities['red_berry'].position.x == 2


@pytest.mark.parametrize('speed', [1, 3, 5, 8])
@pytest.mark.parametrize('route', ['step', 'physics', 'paused_step'])
def test_all_timing_routes_use_fixed_microsteps(brains, monkeypatch, speed, route):
    s=brains[1]; s.reset_world(); s.set_speed(speed)
    durations=[]; cognition_times=[]
    original=s.habitat.step_physics
    monkeypatch.setattr(s.habitat, 'step_physics', lambda dt: (durations.append(dt), original(dt))[1])
    monkeypatch.setattr(s, 'step_cognition', lambda: cognition_times.append(s.simulation_time))
    s.set_paused(route == 'paused_step')
    if route == 'physics':
        for _ in range(8): s.step_physics(.05)
    else: s.step(force_step=True)
    assert max(durations) <= .05
    assert sum(durations) == pytest.approx(.4 * speed)
    assert len(cognition_times) == speed
    assert cognition_times == pytest.approx([.4*i for i in range(1,speed+1)])
    assert abs(s.time_since_last_cognition) < 1e-9
    s.set_paused(False)


def test_partial_flat_checkpoint_rejected(tmp_path):
    b=MochiCausalBrain(config=GPT2Config(vocab_size=100,n_positions=64,n_embd=32,n_layer=1,n_head=2))
    state={'body_projector.'+k:v for k,v in b.body_projector.state_dict().items()}
    state.update(action_query_embed=b.action_query_embed, null_target_logit=b.null_target_logit)
    p=tmp_path/'partial.pt';torch.save(state,p)
    with pytest.raises(ValueError, match='Incomplete'):
        b.load_bridge_checkpoint(p)


def test_holding_teacher_uses_observable_geometry():
    gen=CaretakerCurriculumGenerator(seed=41)
    obs=gen.generate_holding_sample(0).observation
    corrupted=replace(obs, caretaker=replace(obs.caretaker, held_entity_id='floor_toy'))
    assert gen.teacher.decide(obs,[])[0] == gen.teacher.decide(corrupted,[])[0]


def test_real_historical_rows_and_resave_capabilities(brains, tmp_path):
    s=brains[0];s.reset_world()
    state=torch.load(s.checkpoint_path,map_location='cpu',weights_only=True)
    assert sha256_file(s.checkpoint_path) == CHECKPOINT_CATALOG['mvp-0.7b'].expected_sha256
    assert torch.equal(s.brain.verb_head.weight[5], state['verb_head']['weight'][4])
    old=state['memory_projector']['proj.weight'];new=s.brain.memory_projector.proj.weight
    assert torch.equal(old[:,:19],new[:,:19])
    assert torch.equal(old[:,19:],new[:,20:])
    assert new[:,19].abs().sum() == 0
    p=tmp_path/'resaved.pt';s.brain.save_bridge_checkpoint(p)
    s.brain.load_bridge_checkpoint(p)
    assert ActionVerb.PUSH not in s.brain.supported_verbs


def test_missing_ancestor_identity_rejected(brains, tmp_path):
    b=brains[1].brain
    state=torch.load(brains[1].checkpoint_path,map_location='cpu',weights_only=True)
    del state['ancestor_hash'];p=tmp_path/'no_identity.pt';torch.save(state,p)
    with pytest.raises(ValueError, match='identity'):
        b.load_bridge_checkpoint(p)


def test_real_artifact_substitution_local_and_remote(brains, tmp_path):
    a,b=brains[:2]
    target=tmp_path/CHECKPOINT_CATALOG['mvp-0.10'].local_path
    target.parent.mkdir(parents=True)
    target.write_bytes(a.checkpoint_path.read_bytes())
    for kwargs in (dict(checkpoint_id='mvp-0.10'),dict(explicit_path=target)):
        with pytest.raises(ValueError,match='expected SHA-256'):
            resolve_checkpoint(repo_root=tmp_path,allow_download=False,**kwargs)
    target.unlink()
    with pytest.raises(ValueError,match='failed SHA-256'):
        resolve_checkpoint(repo_root=tmp_path,download_fn=lambda **_:str(a.checkpoint_path))
    assert not target.exists()


def test_real_artifact_revision_and_late_dimension_mismatch_are_atomic(brains,tmp_path,monkeypatch):
    b=brains[1].brain
    with monkeypatch.context() as patch:
        patch.setattr(b,'ancestor_revision','different-revision')
        with pytest.raises(ValueError,match='revision mismatch'):
            b.load_bridge_checkpoint(brains[1].checkpoint_path)
    state=torch.load(brains[1].checkpoint_path,map_location='cpu',weights_only=True)
    state['ancestor_revision']=b.ancestor_revision
    # A late invalid target head must not apply an earlier, otherwise valid body projector.
    original=b.body_projector.proj.weight.detach().clone()
    state['body_projector']['proj.weight']=state['body_projector']['proj.weight']+1
    state['target_entity_proj']['weight']=state['target_entity_proj']['weight'][:1]
    path=tmp_path/'bad-dimensions.pt';torch.save(state,path)
    with pytest.raises(ValueError,match='Incompatible bridge tensor'):
        b.load_bridge_checkpoint(path)
    assert torch.equal(b.body_projector.proj.weight,original)


def test_legacy_push_is_masked_for_greedy_and_forced_exploration(brains,monkeypatch):
    from mochi.actions.schema import Action
    from mochi.core.geometry import Vec2D
    s=brains[0];s.reset_world()
    s.habitat.creature_pos=Vec2D(10.5,6.4)
    obs=s.habitat.get_observation()
    # Even an artificially dominant PUSH logit cannot defeat capabilities.
    def logits(*args,**kwargs):
        v=torch.zeros(1,6);v[0,4]=1e6
        targets=torch.zeros(1,9)
        return v,targets,None
    monkeypatch.setattr(s.brain,'forward_prefix_and_text',logits)
    for exploration in (0.,1.):
        with monkeypatch.context() as patch:
            patch.setattr(s.brain.action_selector,'p_base',exploration)
            patch.setattr(s.brain.action_selector,'p_max',exploration)
            patch.setattr(s.brain.action_selector,'w_curiosity',0.)
            patch.setattr(s.brain.action_selector,'w_hunger',0.)
            for _ in range(40):
                assert s.brain.decide(obs).verb != ActionVerb.PUSH
                assert not s.brain.get_last_selection_telemetry()['valid_verb_mask']['push']


def test_invalid_save_has_no_partial_world_rng_or_context_mutations(brains):
    s=brains[1];s.reset_world()
    saved=TerrariumSaveManager.save_to_dict(s.habitat,s.memory_bank,s.appearance,str(s.checkpoint_path),brain=s.brain)
    saved['tick']=666
    saved['entities']['red_berry']['kind']='invalid'
    before=random.getstate(),torch.get_rng_state().clone(),s.habitat.rng.getstate(),list(s.brain.context.token_ids)
    with pytest.raises(ValueError):
        TerrariumSaveManager.restore_from_dict(saved,s.habitat,s.memory_bank,s.brain)
    assert s.habitat.tick==0
    assert random.getstate()==before[0] and torch.equal(torch.get_rng_state(),before[1])
    assert s.habitat.rng.getstate()==before[2] and s.brain.context.token_ids==before[3]


def test_stale_structural_mutation_is_rejected(brains):
    s=brains[1];s.reset_world()
    s.dispatch_command(dict(command='begin_grab',entity_id='red_berry',player_seq=12))
    position=s.habitat.entities['red_berry'].position
    result=s.dispatch_command(dict(command='move_object',entity_id='red_berry',x=1,y=1,player_seq=11))
    assert result['status']=='stale' and s.habitat.entities['red_berry'].position==position


def test_live_nest_recovery_is_three_times(brains,monkeypatch):
    from mochi.actions.schema import Action
    from mochi.core.geometry import Vec2D
    from mochi.core.physiology import BodyState
    s=brains[1]
    monkeypatch.setattr(s.brain,'decide',lambda obs:Action(ActionVerb.WAIT))
    recoveries=[]
    for position in (Vec2D(8,8),s.habitat.nest_pos):
        s.reset_world();s.habitat.creature_pos=position
        s.habitat.body_state=BodyState(fatigue=.8)
        s.step_cognition();recoveries.append(.8-s.habitat.body_state.fatigue)
    assert recoveries[1]==pytest.approx(3*recoveries[0])


def test_audit_record_replays_actual_neural_inputs_and_selection(brains,tmp_path):
    from mochi.perception.observation import Observation
    from mochi.memory.engram import Engram
    from mochi.memory.bank import EngramMemoryBank
    s=brains[1];s.reset_world()
    s.log_file=tmp_path/'audit.jsonl'
    try:
        for _ in range(8):s.step()
    finally:s.log_file=None
    records=[json.loads(line) for line in (tmp_path/'audit.jsonl').read_text().splitlines()]
    assert any(r['model_inputs']['memories_retrieved'] for r in records)
    for record in records:
        data=record['world_state'];inputs=record['model_inputs']
        obs=Observation.from_dict(record['observation'])
        encoded=s.brain.encoder.encode([obs])
        for key,value in vars(encoded).items():
            assert (value.tolist() if isinstance(value,torch.Tensor) else value)==inputs['encoded_sensory_batch'][key]
        bank=EngramMemoryBank()
        for eng in data['memory_bank']['engrams']:bank.insert(Engram.from_dict(eng))
        s.brain.attach_memory_bank(bank)
        s.brain.context.token_ids=inputs['dialogue_context_tokens']
        rng=inputs['selector_rng_before']
        s.brain.action_selector.rng.setstate((rng[0],tuple(rng[1]),rng[2]))
        actual=s.brain.decide(obs)
        assert (actual.verb.value,actual.target_id)==(record['proposed_action']['verb'],record['proposed_action']['target_id'])
    s.brain.attach_memory_bank(s.memory_bank)


def test_saved_hand_and_environment_configuration_restored(brains):
    from mochi.core.geometry import Vec2D
    s=brains[1];s.reset_world()
    s.habitat.begin_grab('red_berry',x=6,y=7,seq=12)
    original_speed=s.habitat.walk_speed
    s.habitat.walk_speed=1.1
    data=TerrariumSaveManager.save_to_dict(s.habitat,s.memory_bank,s.appearance,str(s.checkpoint_path),brain=s.brain)
    s.reset_world();s.habitat.walk_speed=original_speed
    s.memory_bank.capacity=7
    TerrariumSaveManager.restore_from_dict(data,s.habitat,s.memory_bank,s.brain)
    assert s.habitat.caretaker_pos==Vec2D(6,7)
    assert s.habitat.walk_speed==1.1 and s.memory_bank.capacity==data['memory_bank']['capacity']
    s.habitat.walk_speed=original_speed


def test_dialogue_ablation_error_preserves_context(brains,monkeypatch):
    s=brains[1];s.reset_world()
    monkeypatch.setattr(s.brain,'generate_grounded_speech',lambda *a,**kw:'prefix output')
    seen=[]
    def fail_second(*a,**kw):
        seen.append(list(s.brain.context.token_ids))
        if len(seen)==2:raise ValueError('injected measurement failure')
        return {'verb_probabilities':{v.value:.1 for v in ActionVerb}}
    monkeypatch.setattr(s.brain,'get_action_probabilities',fail_second)
    s.handle_say('red')
    assert len(seen)==2 and seen[1]==[]
    assert s.brain.context.token_ids==seen[0]


def test_checkpoint_identity_matches_deserialized_snapshot(tmp_path,monkeypatch):
    import mochi.checkpoints as checkpoints
    b=MochiCausalBrain(config=GPT2Config(vocab_size=100,n_positions=64,n_embd=32,n_layer=1,n_head=2))
    path=tmp_path/'bridge.pt';replacement=tmp_path/'other.pt'
    b.save_bridge_checkpoint(path)
    original_weight=b.body_projector.proj.weight.detach().clone()
    with torch.no_grad():b.body_projector.proj.weight.add_(1)
    b.save_bridge_checkpoint(replacement)
    identify=checkpoints.checkpoint_identity
    def replace_after_identifying(filepath,**kwargs):
        result=identify(filepath,**kwargs)
        path.write_bytes(replacement.read_bytes())
        return result
    monkeypatch.setattr(checkpoints,'checkpoint_identity',replace_after_identifying)
    b.load_bridge_checkpoint(path)
    assert torch.equal(b.body_projector.proj.weight,original_weight)


def test_existing_mvp010_training_initializes_push_before_supervision(tmp_path,monkeypatch):
    import mochi.grounding.social_curriculum as curriculum
    captured=[]
    class StopBeforeTraining:
        def __init__(self,brain,**kwargs):
            captured.append((brain.supported_verbs,brain.verb_head.bias[4].item()))
            raise RuntimeError('stop before any training')
    monkeypatch.setattr(curriculum,'SensorimotorTrainer',StopBeforeTraining)
    with pytest.raises(RuntimeError,match='stop before any training'):
        curriculum.train_mvp010_bridge(output_checkpoint_path=tmp_path/'unused.pt')
    assert ActionVerb.PUSH in captured[0][0]
    assert abs(captured[0][1])<1
    assert not (tmp_path/'unused.pt').exists()


def test_canonical_filename_identity_does_not_depend_on_working_directory(brains,tmp_path,monkeypatch):
    path=tmp_path/CHECKPOINT_CATALOG['mvp-0.10'].filename
    path.write_bytes(brains[0].checkpoint_path.read_bytes())
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError,match='expected SHA-256'):
        resolve_checkpoint(explicit_path=path,allow_download=False)
    with pytest.raises(ValueError,match='expected SHA-256'):
        brains[1].brain.load_bridge_checkpoint(path)
