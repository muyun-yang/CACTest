"""Synthetic CPU-only demonstration. No model downloads or inference calls."""
import json
from pathlib import Path
from .runner import ALGORITHM, ACTIONS, train


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    states = [{'state_id': f'synthetic-s{i}', 'problem_id': f'synthetic-p{i}',
               'prompt_ids': [20, 21], 'prefix_ids': [5, 6],
               'total_budget': 4096, 'spent_tokens': 1024} for i in range(10)]
    def rows(name, values):
        path = output / name
        path.write_text(''.join(json.dumps(row) + '\n' for row in values))
        return str(path)
    config = {
        'algorithm': ALGORITHM, 'actions': ACTIONS,
        'policy': {'kind': 'tiny_test_only'},
        'backend': {'factory': 'rl_controller.backends:toy_backend', 'config': {}},
        'scorer': {'factory': 'rl_controller.scoring:label_scorer', 'config': {
            'labels': rows('synthetic-labels.jsonl', [{'problem_id': s['problem_id'], 'answer': '1'} for s in states]),
            'mode': 'exact_test_only'}},
        'data': {'train': rows('synthetic-states.jsonl', states)},
        'training': {'device': 'cpu', 'steps': 1, 'states_per_batch': 8, 'rollouts_per_action': 2}}
    checkpoint = train(config, output / 'training')
    result = {'mode': 'SYNTHETIC_CPU_ONLY', 'real_model_calls': 0,
              'synthetic_terminal_outcomes': 64, 'tiny_fixture_optimizer_updates': 1,
              'checkpoint': str(checkpoint)}
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
