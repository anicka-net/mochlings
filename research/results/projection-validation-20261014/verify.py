"""Ordinary checkpoint replay and immutable-state audit, without fitting."""
import json
from pathlib import Path
import torch
from mochi.experiments import terrarium_projection_validation as ex
from mochi.experiments.terrarium_dialogue import evaluate
from mochi.experiments.terrarium_repair import language_loss,write_json
from mochi.experiments import terrarium_speech_adapter as validation
p=json.loads(ex.PLAN.read_text());ex.retention.check(p);torch.set_num_threads(2)
a=ex.retention.LOADER(p);b=ex.retention.LOADER({**p,'parent':p['projected_candidate']})
assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items() if k!='speech_utterance_conditioner.weight')
assert torch.equal(a.speech_utterance_conditioner.weight[:,512:],b.speech_utterance_conditioner.weight[:,512:])
assert language_loss(a)==language_loss(b)
fixture=json.loads((ex.ROOT/'development.json').read_text())[:3]
actual=evaluate(b,fixture);archived=json.loads((ex.ROOT/'projected/fresh-transcripts.json').read_text())[:3]
assert [t['generated'] for e in actual for t in e['turns']]==[t['generated'] for e in archived for t in e['turns']]
count=validation.check_payload(p['parent'],p['projected_candidate'],'readout')
write_json(Path(__file__).with_name('checkpoint-verification.json'),{'ordinary_loader_verified':True,'all_nonword_states_exact':True,'previous_word_half_exact':True,'raw28_losses_exact':True,'serialized_reply_replay_exact':15,'protected_payload_tensors':len(count)})
