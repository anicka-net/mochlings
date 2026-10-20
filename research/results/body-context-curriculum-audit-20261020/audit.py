"""Static inventory of consumed source rows for a proposed body/context curriculum.

No model load, generation, target rewrite, fitting or reserved-content inspection.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from mochi.core.physiology import BodyState
from mochi.experiments.terrarium_dialogue import body_replies, equivalent
from mochi.experiments.terrarium_language_coverage import question_span
from mochi.perception.encoder import SensoryEncoder
from mochi.perception.observation import Observation

PLAN = Path('research/tasks/body-context-curriculum-audit-20261020.json')
OUT = Path(__file__).parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def reason(body, kind):
    if kind == 'hungry':
        return 'Because I am hungry.' if body.hunger >= .35 else 'I am not hungry.'
    if kind == 'sleepy':
        return 'Because I am sleepy.' if body.fatigue >= .85 else 'I am not sleepy.'
    return ('Because I am sleepy.' if body.fatigue >= .85 else
            'Because I am hungry.' if body.hunger >= .35 else 'Because I am curious.')


def classify(row, tokenizer, lookup):
    """Proposed authored policy, using available body, words and explicit context.

    Unknown metadata is quarantined, not silently treated as a negative example.
    Existing rows/targets are never mutated by this classifier.
    """
    current = question_span(row, tokenizer)
    if current is None:
        return {'status': 'current_question_unavailable', 'proposed_target': None}
    result = {'history_tokens_actual': current[0],
              'history_tokens_metadata_matches': row['history_tokens'] == current[0],
              'history_depth': tokenizer.decode(row['text_ids'][:current[0]]).count('Caretaker:')}
    previous = row['previous_question']
    if not previous:
        status = 'missing_context' if current[0] == 0 else 'previous_metadata_missing'
        return result | {'status': status, 'proposed_target': 'Why what?' if current[0] == 0 else None}
    kinds = lookup.get(previous, set())
    if len(kinds) != 1:
        return result | {'status': 'previous_kind_ambiguous', 'proposed_target': None}
    kind = next(iter(kinds))
    result['previous_kind'] = kind
    prior = question_span(row, tokenizer, previous=True)
    if prior is None:
        return result | {'status': 'previous_context_truncated', 'proposed_target': 'Why what?'}
    end = prior[0] + prior[1]
    if end > current[0]:
        return result | {'status': 'previous_span_not_before_current', 'proposed_target': None}
    reply = tokenizer.decode(row['text_ids'][end:current[0]], clean_up_tokenization_spaces=False).strip()
    result['previous_reply'] = reply
    if 'Caretaker:' in reply:
        return result | {'status': 'intervening_question', 'proposed_target': None}
    if kind not in ('hungry', 'sleepy', 'state', 'need'):
        return result | {'status': 'non_body_antecedent', 'proposed_target': 'Why what?'}
    body = BodyState.from_dict(row['observation']['body_state'])
    options = {'hungry': ('Yes.', 'No.'), 'sleepy': ('Yes.', 'No.'),
               'state': ('I am hungry.', 'I am sleepy.', 'I am ready to play.'),
               'need': ('I want to eat.', 'I want to rest.', 'I want to play.')}
    if not any(equivalent(reply, target) for target in options[kind]):
        return result | {'status': 'unrecognized_body_reply', 'proposed_target': 'Why what?'}
    aligned = equivalent(reply, body_replies(body)[kind])
    return result | {'status': 'aligned' if aligned else 'conflicts_with_current_body',
                     'proposed_target': reason(body, kind) if aligned else 'Why what?'}


def input_key(row, encoder, encoded=False):
    if encoded:
        batch = encoder.encode([Observation.from_dict(row['observation'])])
        observation = {name: getattr(batch, name).tolist() for name in (
            'body_vector', 'shape_ids', 'color_ids', 'spatial_features', 'entity_mask',
            'working_vector', 'caretaker_vector', 'caretaker_mask')}
    else:
        observation = row['observation']
    value = {'observation': observation, 'memories': row['memories'],
             'text_ids': row['text_ids'], 'question': row['question'],
             'previous_question': row['previous_question']}
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def self_check(tokenizer):
    def row(reply=None):
        text = f'Caretaker: Are you hungry?\nMochi: {reply}\n' if reply is not None else ''
        prefix = tokenizer.encode(text, add_special_tokens=False)
        ids = prefix + tokenizer.encode('Caretaker: Why?\nMochi:', add_special_tokens=False)
        return {'question': 'Why?', 'previous_question': 'Are you hungry?' if reply is not None else '',
                'history_tokens': len(prefix), 'text_ids': ids,
                'observation': {'body_state': {'energy': .8, 'hunger': .65, 'fatigue': .1, 'curiosity': .5}}}
    lookup = {'Are you hungry?': {'hungry'}}
    assert classify(row('Yes.'), tokenizer, lookup)['proposed_target'] == 'Because I am hungry.'
    assert classify(row('No.'), tokenizer, lookup)['status'] == 'conflicts_with_current_body'
    assert classify(row('No.'), tokenizer, lookup)['proposed_target'] == 'Why what?'
    assert classify(row('Maybe.'), tokenizer, lookup)['status'] == 'unrecognized_body_reply'
    assert classify(row(), tokenizer, lookup)['status'] == 'missing_context'
    changed = row('Yes.'); changed['observation']['body_state']['hunger'] = .15
    assert classify(changed, tokenizer, lookup)['status'] == 'conflicts_with_current_body'
    changed = row('Yes.'); changed['previous_question'] = 'not present in tokens'
    assert classify(changed, tokenizer, lookup)['proposed_target'] is None
    # Distinct context tokens are actual inputs even with identical body metadata.
    sample = row('Yes.') | {'memories': []}
    altered = deepcopy(sample); altered['text_ids'] = row('No.')['text_ids']
    assert input_key(sample, None) != input_key(altered, None)
    altered = deepcopy(sample); altered['observation']['body_state']['energy'] = .4
    assert input_key(sample, None) != input_key(altered, None)
    return {'authored_policy_controls': 7, 'input_tamper_controls': 2}


def main():
    p = json.loads(PLAN.read_text())
    assert not (OUT/'inventory.json').exists() and not Path(p['raw_root']).exists(), 'Preserve previous audit outputs'
    reserved = p['protected_reserved']
    assert sha(reserved['path']) == reserved['sha256']
    for name, digest in p['input_sha256'].items():
        assert sha(name) == digest, name
    tokenizer = AutoTokenizer.from_pretrained(p['ancestor'], local_files_only=True)
    checks = self_check(tokenizer)
    datasets = {name: json.loads(Path(name).read_text()) for name in p['sources']}
    lookup = defaultdict(set)
    for data in datasets.values():
        for row in data:
            lookup[row['question']].add(row['kind'])
    raw, encoded = defaultdict(list), defaultdict(list)
    encoder = SensoryEncoder(max_entities=8)
    sources, detailed, joint = {}, [], defaultdict(lambda: defaultdict(set))
    rows_total = 0
    for name, data in datasets.items():
        count = Counter(); kinds = Counter(); labels = Counter(); mismatches = 0
        for index, row in enumerate(data):
            rows_total += 1; kinds[row['kind']] += 1
            ref = {'source': name, 'index': index, 'target': row['target']}
            raw[input_key(row, encoder)].append(ref)
            encoded[input_key(row, encoder, encoded=True)].append(ref)
            if row['kind'] != 'why':
                continue
            result = classify(row, tokenizer, lookup)
            count[result['status']] += 1; labels[row['target']] += 1
            mismatches += result.get('history_tokens_metadata_matches') is False
            body = row['observation']['body_state']
            record = ref | result | {'seed': row['seed'], 'question': row['question'],
                                     'previous_question': row['previous_question'], 'body': body}
            detailed.append(record)
            key = canonical([row['question'], row['previous_question'], row['target'],
                             body['hunger'] >= .35, body['fatigue'] >= .85, result['status']])
            joint[key]['energy_curiosity'].add((body['energy'], body['curiosity']))
            joint[key]['hunger_fatigue'].add((body['hunger'], body['fatigue']))
            joint[key]['history_depth'].add(result.get('history_depth', -1))
        sources[name] = {'rows': len(data), 'kinds': dict(sorted(kinds.items())),
                         'why_status': dict(sorted(count.items())), 'why_targets': dict(sorted(labels.items())),
                         'why_history_token_metadata_mismatches': mismatches}
    def duplicates(groups):
        conflicts = [{'input_sha256': digest, 'records': records} for digest, records in groups.items()
                     if len({r['target'] for r in records}) > 1]
        return {'rows': rows_total, 'unique_inputs': len(groups),
                'duplicate_occurrences': rows_total-len(groups), 'conflicting_groups': conflicts}
    changes = [r for r in detailed if r['proposed_target'] is not None and r['proposed_target'] != r['target']]
    eligible = [v for v in joint.values()]
    summary = {'scope': 'Static inventory of consumed source rows; proposed target policy, no relabeling or model calls.',
               'label_provenance': 'Existing authored targets; new policy and controls authored by the assistant, not human-reviewed.',
               'rows': rows_total, 'sources': sources, 'why_rows': len(detailed),
               'why_status': dict(sorted(Counter(r['status'] for r in detailed).items())),
               'proposed_target_differences': len(changes),
               'metadata_quarantine': sum(r['proposed_target'] is None for r in detailed),
               'why_history_token_metadata_mismatches': sum(r.get('history_tokens_metadata_matches') is False for r in detailed),
               'question_kind_ambiguities': {k: sorted(v) for k,v in lookup.items() if len(v)>1},
               'joint_groups': len(eligible),
               'joint_groups_with_single_ec_pair': sum(len(v['energy_curiosity'])==1 for v in eligible),
               'joint_groups_with_single_hf_pair': sum(len(v['hunger_fatigue'])==1 for v in eligible),
               'joint_groups_with_single_history_depth': sum(len(v['history_depth'])==1 for v in eligible),
               'raw_input_audit': duplicates(raw), 'encoder_input_audit': duplicates(encoded),
               'controls': checks, 'input_sha256': p['input_sha256'], 'protocol_sha256': sha(PLAN)}
    (OUT/'inventory.json').write_text(json.dumps(summary, indent=2)+'\n')
    # Per-row findings are local, so every counted difference is inspectable without mutating old data.
    root = Path(p['raw_root']); root.mkdir(exist_ok=False)
    (root/'why-records.json').write_text(json.dumps(detailed, indent=2)+'\n')
    (root/'target-differences.json').write_text(json.dumps(changes, indent=2)+'\n')
    for name, digest in p['input_sha256'].items():
        assert sha(name) == digest, name
    assert sha(reserved['path']) == reserved['sha256']
    (OUT/'validation.json').write_text(json.dumps({'protocol_sha256':sha(PLAN),
        'inventory_sha256':sha(OUT/'inventory.json'),
        'why_records_sha256':sha(root/'why-records.json'),
        'target_differences_sha256':sha(root/'target-differences.json'),
        'controls':checks, 'source_hashes_match':True, 'model_calls':0, 'training_steps':0}, indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('input_sha256','sources','raw_input_audit','encoder_input_audit')},indent=2))
    print('Raw duplicate groups:',len(summary['raw_input_audit']['conflicting_groups']))
    print('Encoder duplicate groups:',len(summary['encoder_input_audit']['conflicting_groups']))


if __name__ == '__main__':
    main()
