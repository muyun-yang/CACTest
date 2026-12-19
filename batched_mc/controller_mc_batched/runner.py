"""Average independent action outcomes within state, then gradients across states."""
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import random
import sys

import torch

from rl_controller import runtime as base
from rl_controller.backends import execute
from rl_controller.contracts import Outcome, append_jsonl, digest, integer, read_jsonl, write_json
from rl_controller.objective import log_probs
from rl_controller.policy import build_policy, restore_trainable, trainable_state
from . import support as original
from .objective import full_action_loss
from .reward import REWARD_VERSION, reward_components
from . import ALGORITHM

ACTIONS = ['continue', 'restart', 'branch', 'stop']


def validate_config(value):
    value = json.loads(json.dumps(value))
    if value.get('algorithm') != ALGORITHM:
        raise ValueError('wrong batched MC algorithm')
    repeats = value['training'].pop('rollouts_per_action', 2)
    integer(repeats, 'rollouts_per_action', 1)
    value['training'].setdefault('states_per_batch', 8)
    value = original.validate_config(value)
    value['algorithm'] = ALGORITHM
    value['training']['rollouts_per_action'] = repeats
    return value


def source_fingerprint():
    return digest({'batched': {p.name: p.read_text() for p in sorted(Path(__file__).parent.glob('*.py'))},
                   'original_mc': original.source_fingerprint()})


def sample_states(splits, masks, count):
    by_problem = {}
    for i, (state, mask) in enumerate(zip(splits['train'], masks['train'])):
        if all(mask):
            by_problem.setdefault(state.problem_id, []).append(i)
    if len(by_problem) < count:
        raise ValueError('batch requires enough different eligible problems')
    problems = random.sample(sorted(by_problem), count)
    indices = [random.choice(by_problem[p]) for p in problems]
    return [splits['train'][i] for i in indices], [masks['train'][i] for i in indices]


def collect(backend, scorer, states, masks, config, run_id, step, log_path,
            replay=None, on_partial=None):
    t, rows, rewards = config['training'], [], []
    k = t['rollouts_per_action']
    if len(states) != len(masks) or not states:
        raise ValueError('empty or mismatched state batch')
    if any(s.remaining < t['minimum_remaining_tokens'] for s in states) or any(m != [True]*4 for m in masks):
        raise ValueError('state budget or four-action coverage is invalid')
    replay = replay or {}
    try:
        for i, state in enumerate(states):
            values = []
            group_id = digest([run_id, 'train', step, i, state.state_id])[:24]
            for action_index, action in enumerate(ACTIONS):
                samples = []
                for repeat in range(k):
                    seed = int(digest([t['seed'], group_id, action, repeat])[:8], 16)
                    rollout_id = digest([group_id, action, repeat])[:24]
                    cached = replay.get(rollout_id)
                    append_jsonl(log_path, {'event':'requested', 'algorithm':ALGORITHM, 'run_id':run_id,
                        'group_id':group_id, 'rollout_id':rollout_id, 'state_id':state.state_id,
                        'action':action, 'repeat':repeat, 'seed':seed, 'policy_step':step,
                        'replayed_after_fault':cached is not None})
                    if cached:
                        if (cached['run_id'], cached['policy_step'], cached['group_id'], cached['repeat']) != (run_id, step, group_id, repeat):
                            raise ValueError('partial replay identity mismatch')
                        outcome = Outcome(**cached['outcome'])
                        outcome.validate(state, action, seed, rollout_id, backend.protocol_id)
                    else:
                        outcome = execute(backend, state, action, seed, rollout_id)
                    grade = scorer.score(state.problem_id, outcome)
                    grade.validate()
                    breakdown = reward_components(grade, outcome, state, t['remaining_budget_weight'])
                    if cached and (grade.success != cached['grade']['success'] or breakdown['total'] != cached['reward']):
                        raise ValueError('cached outcome no longer scores identically')
                    row = {'event':'completed', 'algorithm':ALGORITHM, 'run_id':run_id,
                        'group_id':group_id, 'action_index':action_index, 'repeat':repeat,
                        'state_index':i, 'policy_step':step, 'problem_id':state.problem_id,
                        'action_mask':masks[i], 'outcome':asdict(outcome), 'grade':asdict(grade),
                        'reward':breakdown['total'], 'reward_components':breakdown,
                        'replayed_after_fault':cached is not None}
                    if not cached:
                        append_jsonl(log_path, row)
                    rows.append(row)
                    samples.append(breakdown['total'])
                    print(json.dumps({'rollout_complete':{'run_id':run_id,'policy_step':step,
                        'state_index':i,'action':action,'repeat':repeat,'completed_rollouts':len(rows),
                        'total_rollouts':len(states)*4*k,'success':grade.success,
                        'charged_tokens':outcome.delta_charged_tokens,'replayed_after_fault':cached is not None}}),flush=True)
                values.append(sum(samples)/k)
            rewards.append(values)
            print(json.dumps({'batch_state_complete': {'run_id':run_id, 'policy_step':step,
                'state_index':i, 'completed_states':i+1, 'batch_states':len(states),
                'completed_rollouts':len(rows), 'rollouts_per_action':k}}), flush=True)
            if on_partial:
                on_partial(step, run_id, i+1, len(rows))
    except BaseException as exc:
        append_jsonl(log_path, {'event':'batch_aborted','algorithm':ALGORITHM,'run_id':run_id,
            'policy_step':step,'error_type':type(exc).__name__,'error':str(exc),'updated':False})
        raise
    return torch.tensor(rewards, dtype=torch.float32), rows


def train(config, output, resume=None, replay_path=None, on_checkpoint=None, on_partial=None):
    config = validate_config(config)
    t = config['training']
    base.seed_all(t['seed'])
    backend, scorer = base.components(config)
    splits, masks, report = original.preflight(config, backend, scorer)
    report.update(algorithm=ALGORITHM, rollouts_per_state=4*t['rollouts_per_action'])
    # Check distinct-problem coverage before constructing a real policy.
    if len({s.problem_id for s,m in zip(splits['train'],masks['train']) if all(m)}) < t['states_per_batch']:
        raise ValueError('not enough different training problems')
    output = Path(output)
    if output.exists():
        raise ValueError('output must be a new directory')
    policy = build_policy(config['policy'], ACTIONS).to(t['device']).eval()
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],
                                 lr=t['learning_rate'], weight_decay=t['weight_decay'])
    packages = {}
    for name in ('torch','transformers','peft','math-verify'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    identity = {'algorithm':ALGORITHM, 'source':source_fingerprint(), 'base_source':base.source_fingerprint(),
        'reward_version':REWARD_VERSION, 'data':digest({k:[s.to_dict() for s in v] for k,v in splits.items()}),
        'metadata':digest(list(read_jsonl(config['data']['metadata']))) if config['data'].get('metadata') else None,
        'masks':digest(masks), 'backend':backend.describe(), 'scorer':scorer.describe(),
        'policy':policy.describe(), 'packages':packages}
    settings = {**config,'training':{k:v for k,v in t.items() if k != 'steps'}}
    start, run_id = 0, digest([settings, identity])[:24]
    reference, parameters = {}, trainable_state(policy)
    if resume:
        saved = base.load_checkpoint(resume)
        previous = json.loads(json.dumps(saved['config']))
        previous['training']['steps'] = t['steps']
        if previous != config or saved['identity'] != identity or saved['identity'].get('algorithm') != ALGORITHM:
            raise ValueError('resume algorithm/config/data/protocol/source changed')
        restore_trainable(policy, saved['policy'])
        optimizer.load_state_dict(saved['optimizer'])
        reference, parameters = saved['reference'], saved['reference_parameters']
        start, run_id = saved['step'], saved['run_id']
        base.restore_rng(saved['rng'])
        if start >= t['steps']:
            raise ValueError('checkpoint already reached target')
    replay = {}
    if replay_path and Path(replay_path).exists():
        for row in read_jsonl(replay_path):
            if row.get('event')=='completed' and row.get('run_id')==run_id and row.get('policy_step')==start:
                key = row['outcome']['rollout_id']
                if key in replay and replay[key]['outcome'] != row['outcome']:
                    raise ValueError('contradictory replay outcomes')
                replay[key] = row
    output.mkdir(parents=True,exist_ok=False)
    # Preserve all already completed pending outcomes before publishing the
    # resume boundary, including ones not yet traversed by the replay loop.
    for row in replay.values():
        append_jsonl(output/'rollouts.jsonl',row)
    manifest = {'status':'running','algorithm':ALGORITHM,'run_id':run_id,'config':config,
        'identity':identity,'preflight':report,'completed_steps':start,
        'resume_from':str(resume) if resume else None,'runtime':{'python':sys.version}}
    write_json(output/'config.json',config)

    def checkpoint(step):
        manifest['completed_steps'] = step
        base.save_checkpoint(output/'latest.pt',policy,optimizer,step,config,identity,reference,run_id,parameters)
        write_json(output/'manifest.json',manifest)
        if on_checkpoint:
            on_checkpoint(output, step, run_id, config)

    checkpoint(start)
    try:
        for step in range(start,t['steps']):
            states, batch_masks = sample_states(splits,masks,t['states_per_batch'])
            ref = original.initial_reference(policy,states,batch_masks,reference,parameters,t['device'])
            rewards,rows = collect(backend,scorer,states,batch_masks,config,run_id,step,
                output/'rollouts.jsonl',replay if step==start else None,on_partial)
            optimizer.zero_grad(set_to_none=True)
            metrics,probabilities,weighted_success = [],[],[]
            k = t['rollouts_per_action']
            for i,state in enumerate(states):
                mask = torch.tensor([batch_masks[i]],device=t['device'])
                current = log_probs(policy(policy.prepare([state])),mask)
                loss,metric = full_action_loss(current,rewards[i:i+1],ref[i:i+1],mask,t['beta'])
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite loss')
                (loss/len(states)).backward()
                metrics.append(metric)
                probs = current.detach().exp()[0].cpu()
                probabilities.append(probs)
                correct = torch.tensor([float(r['grade']['success']) for r in rows[i*4*k:(i+1)*4*k]]).reshape(4,k).mean(1)
                weighted_success.append(float((probs*correct).sum()))
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(),t['max_grad_norm'],error_if_nonfinite=True)
            optimizer.step()
            info = {'algorithm':ALGORITHM,'run_id':run_id,'step':step+1,'states':len(states),
                'distinct_problems':len({s.problem_id for s in states}),'rollouts':len(rows),'rollouts_per_action':k,
                'optimizer_updates':1,'grad_norm':float(norm),'all_action_mean_reward':rewards.mean().item(),
                'all_action_success_rate':sum(float(r['grade']['success']) for r in rows)/len(rows),
                'policy_weighted_success':sum(weighted_success)/len(states),
                'mean_delta_tokens_per_rollout':sum(r['outcome']['delta_charged_tokens'] for r in rows)/len(rows),
                'charged_tokens_this_update':sum(r['outcome']['delta_charged_tokens'] for r in rows),
                'action_counts':{a:len(states)*k for a in ACTIONS},
                'policy_probabilities_before_update':dict(zip(ACTIONS,torch.stack(probabilities).mean(0).tolist())),
                **{key:sum(m[key] for m in metrics)/len(metrics) for key in metrics[0]}}
            append_jsonl(output/'metrics.jsonl',info)
            print(json.dumps(info),flush=True)
            checkpoint(step+1)
        manifest['status'] = 'complete'
    except BaseException as exc:
        manifest.update(status='failed',error_type=type(exc).__name__,error=str(exc))
        raise
    finally:
        write_json(output/'manifest.json',manifest)
    return output/'latest.pt'
