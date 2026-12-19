"""Synthetic CPU checks: repeated MC, state pairing, one update, exact recovery."""
import contextlib
import copy
import io
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

class BatchedMCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from controller_mc_batched import runner
        cls.torch,cls.runner = torch,runner

    def fixture(self,root,steps=2):
        states=[]
        for i in range(10):
            states.append({'state_id':'s'+str(i),'problem_id':'p'+str(i),'prompt_ids':[20,21],
                           'prefix_ids':[5,6],'total_budget':4096,'spent_tokens':1024})
        (root/'train.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in states))
        (root/'labels.jsonl').write_text(''.join(json.dumps({'problem_id':s['problem_id'],'answer':'1'})+'\n' for s in states))
        return self.runner.validate_config({'algorithm':self.runner.ALGORITHM,'actions':self.runner.ACTIONS,
            'policy':{'kind':'tiny_test_only'},'backend':{'factory':'rl_controller.backends:toy_backend','config':{}},
            'scorer':{'factory':'rl_controller.scoring:label_scorer','config':{'labels':str(root/'labels.jsonl'),'mode':'exact_test_only'}},
            'data':{'train':str(root/'train.jsonl')},'training':{'states_per_batch':8,'rollouts_per_action':2,
                'learning_rate':.01,'steps':steps,'checkpoint_every':1}})

    def test_64_rollouts_average_repeats_and_keep_state_pairing(self):
        from rl_controller import runtime as base
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);c=self.fixture(root);backend,scorer=base.components(c)
            splits,masks,_=self.runner.original.preflight(c,backend,scorer)
            states,ms=self.runner.sample_states(splits,masks,8)
            run=backend.run;calls=[]
            def record(payload,action,**kwargs):
                calls.append((payload['state_id'],action,kwargs['seed']))
                return run(payload,action,**kwargs)
            with patch.object(backend,'run',side_effect=record):
                rewards,rows=self.runner.collect(backend,scorer,states,ms,c,'test-run',0,root/'rollouts')
            self.assertEqual(len(calls),64);self.assertEqual(len(set(calls)),64)
            self.assertEqual(len({s.problem_id for s in states}),8)
            self.assertEqual(tuple(rewards.shape),(8,4))
            for i in range(8):
                for a in range(4):
                    subset=[r for r in rows if r['state_index']==i and r['action_index']==a]
                    self.assertEqual(len(subset),2)
                    self.assertAlmostEqual(float(rewards[i,a]),sum(r['reward'] for r in subset)/2,places=6)

    def test_exact_resume_and_one_optimizer_update_per_64_runs(self):
        from rl_controller import runtime as base
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);c=self.fixture(root)
            full=base.load_checkpoint(self.runner.train(c,root/'full'))
            short=copy.deepcopy(c);short['training']['steps']=1
            first=self.runner.train(short,root/'first')
            resumed=base.load_checkpoint(self.runner.train(c,root/'resumed',first))
            self.assertEqual({int(v['step']) for v in full['optimizer']['state'].values()},{2})
            for key in full['policy']:self.assertTrue(self.torch.equal(full['policy'][key],resumed['policy'][key]),key)
            metrics=[json.loads(s) for s in (root/'full/metrics.jsonl').read_text().splitlines()]
            self.assertEqual([(r['states'],r['rollouts'],r['distinct_problems']) for r in metrics],[(8,64,8)]*2)
            self.assertEqual(full['rng']['python'],resumed['rng']['python'])
            bad=base.load_checkpoint(first);bad['identity']['algorithm']='full-action-mc-v1';self.torch.save(bad,root/'old.pt')
            with self.assertRaisesRegex(ValueError,'algorithm/config'):
                self.runner.train(c,root/'bad',root/'old.pt')

    def test_partial_fault_reuses_paid_outcomes_without_changing_update(self):
        from rl_controller import runtime as base
        from rl_controller.backends import ToyBackend
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);c=self.fixture(root,1)
            full=base.load_checkpoint(self.runner.train(c,root/'full'))
            def interrupt(step,run_id,states,rollouts):
                if states==2:raise RuntimeError('synthetic worker fault')
            with self.assertRaisesRegex(RuntimeError,'synthetic worker fault'):
                self.runner.train(c,root/'interrupted',on_partial=interrupt)
            self.assertEqual(base.load_checkpoint(root/'interrupted/latest.pt')['step'],0)
            count=[0];original=ToyBackend.run
            def record(instance,*args,**kwargs):
                count[0]+=1;return original(instance,*args,**kwargs)
            with patch.object(ToyBackend,'run',record):
                recovered=base.load_checkpoint(self.runner.train(c,root/'recovered',root/'interrupted/latest.pt',root/'interrupted/rollouts.jsonl'))
            self.assertEqual(count[0],48)
            for key in full['policy']:self.assertTrue(self.torch.equal(full['policy'][key],recovered['policy'][key]),key)
            completed=[json.loads(s) for s in (root/'recovered/rollouts.jsonl').read_text().splitlines() if json.loads(s)['event']=='completed']
            self.assertEqual(len(completed),64)


if __name__=='__main__':unittest.main()
