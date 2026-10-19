"""Local active-constraint curvature audit; no fitting or candidate export."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_decision_retention as core
from mochi.experiments.terrarium_exact_retention import exact_penalty

PLAN = Path('research/tasks/retention-curvature-20261017.json')
p = json.loads(PLAN.read_text())
for name, digest in p['input_sha256'].items():
    assert sha256_file(Path(name)) == digest, name
torch.set_num_threads(2)
original = json.loads(Path(p['training_plan']).read_text())
v, n = core.arrays(original)
mask = torch.load(p['constraints'], map_location='cpu', weights_only=True)['protected']
outside = torch.load(p['outside_max'], map_location='cpu', weights_only=True)
head = torch.load(p['head'], map_location='cpu', weights_only=True)
theta = torch.cat([head['weight'].flatten(), head['bias']]).requires_grad_(True)

def losses(point):
    corr = F.linear(v['z'], point[:-49].reshape(49, 192), point[-49:])
    base = core.study.cal.compressed_loss(v['bank'], v['outside'], corr,
                                         v['labels'], v['weights'], original['logit_penalty'])
    penalty = p['penalty_weight'] * exact_penalty(v['bank'][:n], corr[:n],
                  v['labels'][:n], mask, outside, original['decision_margin'])
    return base, penalty

with torch.no_grad():
    scores = v['bank'][:n] + F.linear(v['z'][:n], head['weight'], head['bias'])
    gold = scores.gather(1, v['labels'][:n, None]).squeeze(1)
    rivals = scores.scatter(1, v['labels'][:n, None], -torch.inf)
    rivals = torch.cat([rivals, outside[:, None]], 1)
    rival_value, rival_id = rivals.max(1)
    slack = gold - rival_value - original['decision_margin']
    active = (mask & (slack < 0)).nonzero().flatten()
    assert len(active) > 0
    a = torch.zeros(len(active), len(theta), dtype=torch.float64)
    for j, i in enumerate(active.tolist()):
        target, rival = int(v['labels'][i]), int(rival_id[i])
        a[j, target*192:(target+1)*192] = v['z'][i]
        a[j, 49*192+target] = 1
        if rival < 49:
            a[j, rival*192:(rival+1)*192] -= v['z'][i]
            a[j, 49*192+rival] -= 1
    eigenvalues, eigenvectors = torch.linalg.eigh(a @ a.T)
    assert eigenvalues.min() > 1e-12 * eigenvalues.max()
    stiff = a.T @ eigenvectors[:, -1] / eigenvalues[-1].sqrt()

base, penalty = losses(theta)
gb = torch.autograd.grad(base, theta, create_graph=True)[0]
gp = torch.autograd.grad(penalty, theta, create_graph=True)[0]
gradient = gb + gp
analytic_gp = 2*p['penalty_weight']*(a.T @ slack[active])
torch.testing.assert_close(gp, analytic_gp, atol=1e-10, rtol=1e-9)
tangent = -(gb.detach() - a.T @ torch.linalg.solve(a @ a.T, a @ gb.detach()))
tangent /= tangent.norm()
directions = {'stiff': stiff, 'negative_total_gradient': -gradient.detach()/gradient.detach().norm(),
              'negative_base_tangent': tangent}
measurements = {}
for name, direction in directions.items():
    hb = torch.autograd.grad(gb @ direction, theta, retain_graph=True)[0]
    hp = torch.autograd.grad(gp @ direction, theta, retain_graph=True)[0]
    expected_hp = 2*p['penalty_weight']*(a.T @ (a @ direction))
    torch.testing.assert_close(hp, expected_hp, atol=1e-8, rtol=1e-9)
    probes = []
    with torch.no_grad():
        for step in p['steps']:
            for sign in [-1, 1]:
                b, q = losses(theta + sign*step*direction)
                probes.append({'step': sign*step, 'base': float(b), 'weighted_penalty': float(q),
                               'total': float(b+q)})
    measurements[name] = {'base_curvature': float((direction @ hb).detach()),
        'penalty_curvature': float((direction @ hp).detach()),
        'base_slope': float((gb @ direction).detach()),
        'total_slope': float((gradient @ direction).detach()),
        'maximum_active_margin_derivative': float((a @ direction).abs().max()), 'probes': probes}

result = {'protocol_sha256': sha256_file(PLAN), 'base': float(base.detach()),
          'weighted_penalty': float(penalty.detach()), 'active_old_token_indices': active.tolist(),
          'active_margin_slack': slack[active].tolist(),
          'active_rival_ids': rival_id[active].tolist(),
          'penalty_nonzero_eigenvalues': (2*p['penalty_weight']*eigenvalues).tolist(),
          'minimum_inactive_protected_slack': float(slack[mask & (slack >= 0)].min()),
          'base_gradient_norm': float(gb.detach().norm()),
          'penalty_gradient_norm': float(gp.detach().norm()),
          'total_gradient_norm': float(gradient.detach().norm()),
          'directions': measurements, 'analytic_gradient_and_hvp_checks_passed': True,
          'no_fit_generation_or_candidate_written': True, 'scope': p['scope']}
Path(__file__).with_name('result.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2), flush=True)
