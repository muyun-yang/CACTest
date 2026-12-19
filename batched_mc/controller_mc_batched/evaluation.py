"""A fixed held-out plan and one greedy controller decision per question."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import random

import torch

from rl_controller.backends import action_mask, execute
from rl_controller.contracts import State, append_jsonl, digest, load_states, write_json
from rl_controller.objective import log_probs
from .reward import reward_components


def make_plan(data, output, count=32, seed=20261209):
    splits = {k: load_states(v) for k, v in data.items() if k in ('train', 'validation', 'test')}
    candidates = {}
    for state in splits['validation']:
        high = math.floor(.5 * state.total_budget)
        if state.spent_tokens == len(state.prefix_ids) and len(state.prefix_ids) >= high:
            previous = candidates.get(state.problem_id)
            if previous is None or state.spent_tokens < previous.spent_tokens:
                candidates[state.problem_id] = state
    if len(candidates) < count:
        raise ValueError('not enough held-out questions with original tokens through the entire cut range')
    rng = random.Random(seed)
    problems = rng.sample(sorted(candidates), count)
    items, provenance = [], {}
    for problem in problems:
        source = candidates[problem]
        cut = rng.randint(math.ceil(.2 * source.total_budget), math.floor(.5 * source.total_budget))
        sid = 'heldout-' + digest([seed, source.state_id, cut])[:32]
        state = State(sid, problem, source.prompt_ids, source.prefix_ids[:cut], source.total_budget, cut)
        # This is an earlier historical state, not a refund after executing an action.
        items.append(state.to_dict())
        provenance[sid] = {'source_state_id': source.state_id, 'source_spent_tokens': source.spent_tokens,
                           'original_token_slice': [0, cut], 'cut_fraction': cut / source.total_budget}
    selected = set(problems)
    if any(selected & {s.problem_id for s in splits[k]} for k in ('train', 'test') if k in splits):
        raise ValueError('held-out question overlaps train or test')
    plan = {'version': 'shared-random-cut-validation-v1', 'seed': seed, 'count': count,
            'controller_selection': 'greedy', 'cut_rule': 'uniform integer [ceil(.2*B), floor(.5*B)]',
            'eligible_validation_problems': len(candidates),
            'all_validation_problems': len({s.problem_id for s in splits['validation']}),
            'cohort_note': 'Uses validation questions with preserved original prefixes covering the full 20%-50% interval.',
            'states': items, 'provenance': provenance}
    plan['plan_id'] = digest(plan)
    if Path(output).exists():
        raise ValueError('evaluation plan already exists; never silently resample it')
    write_json(output, plan)
    return plan


def summary(rows, planned):
    n = len(rows)
    return {'completed_questions': n, 'planned_questions': planned,
            'correct': sum(r['grade']['success'] for r in rows),
            'accuracy': sum(r['grade']['success'] for r in rows) / n if n else None,
            'mean_reward': sum(r['reward'] for r in rows) / n if n else None,
            'mean_new_tokens': sum(r['outcome']['delta_charged_tokens'] for r in rows) / n if n else None,
            'action_counts': {a: sum(r['action'] == a for r in rows)
                              for a in ('continue', 'restart', 'branch', 'stop')}}


def evaluate(policy, backend, scorer, config, plan, output, persistent, checkpoint_step):
    output, persistent = Path(output), Path(persistent)
    output.mkdir(parents=True, exist_ok=True)
    persistent.mkdir(parents=True, exist_ok=True)
    manifest = {'plan_id': plan['plan_id'], 'checkpoint_step': checkpoint_step, 'status': 'running',
                'planned_questions': plan['count'], 'controller_selection': 'greedy', 'parameter_updates': 0}
    if (output / 'manifest.json').exists():
        old = json.loads((output / 'manifest.json').read_text())
        if (old['plan_id'], old['checkpoint_step']) != (plan['plan_id'], checkpoint_step):
            raise ValueError('evaluation checkpoint or fixed plan changed')
    result_path = output / 'results.jsonl'
    rows = [json.loads(x) for x in result_path.read_text().splitlines() if x.strip()] if result_path.exists() else []
    done = {r['state_id'] for r in rows}
    device = next(policy.parameters()).device
    write_json(output / 'manifest.json', manifest)
    write_json(persistent / 'manifest.json', manifest)
    for payload in plan['states']:
        state = State.from_dict(payload)
        if state.state_id in done:
            continue
        mask = action_mask(backend, state, config['actions'])
        with torch.no_grad():
            lp = log_probs(policy(policy.prepare([state])), torch.tensor([mask], device=device))
            index = int(lp.argmax(-1).item())
        action = config['actions'][index]
        # Identical question/action gets identical solver seed across all models.
        seed = int(digest([plan['plan_id'], state.state_id, action, 'solver'])[:8], 16)
        rollout_id = digest([plan['plan_id'], str(output), checkpoint_step, state.state_id])[:24]
        append_jsonl(output / 'requests.jsonl', {'state_id': state.state_id, 'action': action,
                                              'seed': seed, 'rollout_id': rollout_id})
        outcome = execute(backend, state, action, seed, rollout_id)
        grade = scorer.score(state.problem_id, outcome)
        grade.validate()
        reward = reward_components(grade, outcome, state, config['training']['remaining_budget_weight'])
        row = {'state_id': state.state_id, 'problem_id': state.problem_id, 'cut_tokens': state.spent_tokens,
               'action': action, 'probabilities': dict(zip(config['actions'], lp[0].exp().tolist())),
               'outcome': asdict(outcome), 'grade': asdict(grade), 'reward': reward['total'],
               'reward_components': reward, 'checkpoint_step': checkpoint_step, 'plan_id': plan['plan_id']}
        append_jsonl(result_path, row)
        append_jsonl(persistent / 'results.jsonl', row)
        rows.append(row)
        info = summary(rows, plan['count'])
        write_json(output / 'summary.json', info)
        write_json(persistent / 'summary.json', info)
        print(json.dumps({'evaluation_progress': info}), flush=True)
    manifest['status'] = 'complete'
    write_json(output / 'manifest.json', manifest)
    write_json(persistent / 'manifest.json', manifest)
    return summary(rows, plan['count'])
