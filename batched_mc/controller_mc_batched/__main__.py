"""Portable training, exact checkpoint evaluation and synthetic demo entrypoints."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    train = sub.add_parser('train')
    train.add_argument('--config', required=True)
    train.add_argument('--output', required=True, type=Path)
    train.add_argument('--resume', type=Path)
    train.add_argument('--replay', type=Path)
    train.add_argument('--backup', type=Path)
    train.add_argument('--milestone-every', type=int, default=50)
    evaluate = sub.add_parser('evaluate')
    evaluate.add_argument('--checkpoint', required=True, type=Path)
    evaluate.add_argument('--plan', required=True, type=Path)
    evaluate.add_argument('--output', required=True, type=Path)
    evaluate.add_argument('--persistent', type=Path)
    evaluate.add_argument('--fixed-action', choices=['continue', 'restart', 'branch', 'stop'])
    plan = sub.add_parser('make-plan')
    plan.add_argument('--config', required=True, type=Path)
    plan.add_argument('--output', required=True, type=Path)
    plan.add_argument('--count', type=int, default=32)
    plan.add_argument('--seed', type=int, default=20261209)
    prepare = sub.add_parser('prepare')
    prepare.add_argument('--states', nargs='+', required=True, type=Path)
    prepare.add_argument('--labels', nargs='+', required=True, type=Path)
    prepare.add_argument('--output', required=True, type=Path)
    demo = sub.add_parser('synthetic-demo')
    demo.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        from rl_controller.data import prepare
        print(json.dumps(prepare(args.states, args.output, 'train', args.labels), indent=2))
    elif args.command == 'make-plan':
        from .evaluation import make_plan
        make_plan(json.loads(args.config.read_text())['data'], args.output, args.count, args.seed)
    elif args.command == 'synthetic-demo':
        from .synthetic import run
        print(json.dumps(run(args.output), indent=2))
    elif args.command == 'train':
        from .runner import train, validate_config
        from rl_controller.contracts import write_json
        config = validate_config(json.loads(Path(args.config).read_text()))
        if args.milestone_every < 1:
            parser.error('--milestone-every must be positive')
        if args.backup and args.backup.resolve() == args.output.resolve():
            parser.error('--backup must differ from --output')

        def publish(output, step, run_id, _config):
            if step and step % args.milestone_every == 0:
                shutil.copy2(output / 'latest.pt', output / f'step-{step:04d}.pt')
            if args.backup:
                args.backup.mkdir(parents=True, exist_ok=True)
                # Publish the checkpoint last: it commits this complete boundary.
                for name in ('config.json', 'metrics.jsonl', 'rollouts.jsonl', 'manifest.json', 'latest.pt'):
                    source = output / name
                    if source.exists():
                        temp = args.backup / (name + '.tmp')
                        shutil.copy2(source, temp)
                        temp.replace(args.backup / name)
                write_json(args.backup / 'checkpoint-status.json', {'step': step, 'run_id': run_id})

        def partial(step, run_id, states, rollouts):
            if args.backup:
                publish(args.output, step, run_id, config)
                write_json(args.backup / 'pending.json', {'step': step, 'states': states, 'rollouts': rollouts})

        train(config, args.output, args.resume, args.replay, publish, partial)
    elif args.command == 'evaluate':
        import torch
        from rl_controller import runtime
        from rl_controller.policy import build_policy, restore_trainable
        from . import ALGORITHM
        from .evaluation import evaluate
        before = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        saved = runtime.load_checkpoint(args.checkpoint)
        config = saved['config']
        if config['algorithm'] != ALGORITHM:
            raise ValueError('checkpoint is not batched MC')
        if args.fixed_action:
            class FixedPolicy(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
                def prepare(self, states):
                    return states
                def forward(self, states):
                    logits = torch.full((len(states), 4), torch.finfo(torch.float32).min)
                    logits[:, config['actions'].index(args.fixed_action)] = 0
                    return logits
            policy = FixedPolicy()
        else:
            policy = build_policy(config['policy'], config['actions']).to(config['training']['device']).eval()
            restore_trainable(policy, saved['policy'])
        backend, scorer = runtime.components(config)
        persistent = args.persistent or args.output / 'persistent'
        summary = evaluate(policy, backend, scorer, config, json.loads(args.plan.read_text()),
                           args.output, persistent, saved['step'])
        if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != before:
            raise ValueError('evaluation changed the checkpoint')
        print(json.dumps({'checkpoint_sha256': before, 'parameter_updates': 0, 'summary': summary}, indent=2))


if __name__ == '__main__':
    main()
