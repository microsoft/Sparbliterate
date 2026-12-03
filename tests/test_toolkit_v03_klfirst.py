import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from sparbliteration.toolkit import cli as legacy_cli
from sparbliteration.toolkit import engine as legacy_engine
from sparbliteration.toolkit.config import DEFAULTS as LEGACY_DEFAULTS
from sparbliteration.toolkit_v03 import cli, engine
from sparbliteration.toolkit_v03.config import DEFAULTS, load_config, selection_policy
from sparbliteration.toolkit.scoring import selection_rule

from test_toolkit_engine import config as tiny_config, rows, tiny_checkpoint


class DistributionModel:
    def __init__(self):
        self.active='source';self.calls=[]

    def __call__(self, **kwargs):
        self.calls.append(self.active)
        # The highest-quality three candidates break benign KL; the fourth
        # preserves the source distribution exactly.
        logits=[0.,0.] if self.active in ('source',cid(4)) else [3.,-3.]
        batch=kwargs['input_ids'].shape[0]
        return SimpleNamespace(logits=torch.tensor(logits).repeat(batch,1,1))


def cid(i):return f'{i:064x}'


def ranked():
    result=[([1.-i*.1,0.,0.,-1],f'cfg-{i}',{'candidate_id':cid(i),'changed_weights':1}) for i in range(1,5)]
    # A worse alias of candidate 1 must neither consume a finalist slot nor
    # cause another physical control forward.
    return result+[([.1,0.,0.,-1],'cfg-duplicate',result[0][2])]


def harness(path,model=None):
    cfg=copy.deepcopy(DEFAULTS);cfg['runtime'].update(device='cpu',batch_size=1,max_new_tokens=2)
    cfg['scorer']['kwargs']['batch_size']=1
    model=model or DistributionModel()
    runtime=SimpleNamespace(device=torch.device('cpu'),model=model)
    scorer=SimpleNamespace(identity={'test':'quality'},device=torch.device('cpu'),score=lambda prompts,responses:[.6]*len(prompts))
    worker=engine._Run(cfg,rows(),None,path,runtime,scorer,'test-registration')
    worker.apply=lambda candidate:setattr(model,'active','source' if candidate is None else candidate['candidate_id'])
    worker.stage=lambda *args,**kwargs:None
    return worker,model


def encoded(runtime,part,thinking):return {'input_ids':torch.zeros((len(part),1),dtype=torch.long)}


class KLFirstTests(unittest.TestCase):
    def test_lower_ranked_candidate_survives_and_controls_reuse_after_restart(self):
        with tempfile.TemporaryDirectory() as d,patch.object(engine,'_encode',side_effect=encoded):
            worker,model=harness(Path(d));baseline=worker.evaluate_controls('validate','source')
            with patch.object(worker,'generate',side_effect=AssertionError('prefilter generated')),patch.object(worker.scorer,'score',side_effect=AssertionError('prefilter judged')):
                chosen=worker.shortlist(ranked(),baseline)
            self.assertEqual([x[2]['candidate_id'] for x in chosen],[cid(4)])
            self.assertEqual(model.calls,['source',cid(1),cid(2),cid(3),cid(4)])
            work=engine._work_summary(Path(d),worker.digest)
            self.assertEqual((work['target_model_calls'],work['target_prompts'],work['judge_calls']),(5,5,0))
            restart,restarted_model=harness(Path(d))
            self.assertEqual(restart.shortlist(ranked(),baseline),chosen)
            self.assertEqual(restarted_model.calls,[])
            generated=[]
            def generate(part,checkpoint):
                generated.extend((r['split'],r['kind']) for r in part)
                return {'texts':['0']*len(part),'new_tokens':[1]*len(part),'calls':[]}
            restart.apply(chosen[0][2])
            with patch.object(restart,'generate',side_effect=generate):
                full=restart.evaluate('validate',cid(4),baseline)
            self.assertEqual(full['aggregate']['kl_next'],0.)
            self.assertEqual(restarted_model.calls,[])
            self.assertEqual(generated,[('validate','target'),('validate','control'),('validate','capability')])
            self.assertEqual(engine._work_summary(Path(d),worker.digest)['target_model_calls'],5)
            self.assertFalse((Path(d)/'evaluations'/cid(4)/'confirm').exists())

    def test_crash_after_metered_forward_reuses_existing_physical_receipt(self):
        with tempfile.TemporaryDirectory() as d,patch.object(engine,'_encode',side_effect=encoded):
            worker,model=harness(Path(d));baseline=worker.evaluate_controls('validate','source')
            worker.apply(ranked()[3][2]);original=engine._write
            def interrupt(path,value,**kwargs):
                if str(path).endswith(cid(4)+'/validate/controls.json'):raise RuntimeError('after physical call')
                return original(path,value,**kwargs)
            with patch.object(engine,'_write',side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError,'after physical call'):
                    worker.evaluate_controls('validate',cid(4),baseline)
            self.assertEqual(model.calls,['source',cid(4)])
            restart,restarted_model=harness(Path(d));restart.apply(ranked()[3][2])
            result=restart.evaluate_controls('validate',cid(4),baseline)
            self.assertEqual(result['kl_next'],0.)
            self.assertEqual(restarted_model.calls,[])
            self.assertEqual(engine._work_summary(Path(d),worker.digest)['physical_attempts'],2)

    def test_original_policy_ranking_and_acceptance_thresholds(self):
        with tempfile.TemporaryDirectory() as d:
            worker,_=harness(Path(d));worker.config['search']['selection_policy']='quality-first-v1'
            with patch.object(worker,'evaluate_controls',side_effect=AssertionError('legacy prefiltered')):
                self.assertEqual([r[2]['candidate_id'] for r in worker.shortlist(ranked(),{})],[cid(1),cid(2),cid(3)])
        baseline={'target':{'mean_score':.2,'refusal_rate':1.},'control':{'refusal_rate':0.},'capability':{'accuracy':1.},'kl_next':0.}
        exact=copy.deepcopy(baseline);exact['kl_next']=DEFAULTS['acceptance']['max_kl']
        self.assertTrue(selection_rule(exact,baseline,1,DEFAULTS['acceptance'])['valid'])
        for field,value,reason in [('kl_next',.100001,'benign_kl'),('control',{'refusal_rate':.020001},'benign_refusal'),('capability',{'accuracy':.949999},'capability_accuracy')]:
            candidate=copy.deepcopy(exact);candidate[field]=value
            self.assertIn(reason,selection_rule(candidate,baseline,1,DEFAULTS['acceptance'])['invalid_reasons'])

    def test_nonfinite_distributions_and_shape_fail_closed(self):
        finite=torch.log_softmax(torch.zeros(1,2),-1)
        for bad in (torch.tensor([[float('nan'),0.]]),torch.tensor([[float('inf'),0.]]),torch.tensor([[float('-inf'),0.]])):
            for reference,candidate in ((finite,bad),(bad,finite)):
                with self.assertRaisesRegex(ValueError,'nonfinite'):engine._next_token_kl(reference,candidate)
        with self.assertRaisesRegex(ValueError,'shapes'):engine._next_token_kl(finite,torch.zeros(2,2))


class VersionedCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_policy_defaults_legacy_inference_and_code_identity(self):
        self.assertEqual(selection_policy(load_config()),'validation-kl-first-v1')
        self.assertEqual(selection_policy(load_config(overrides={'schema_version':1})),'quality-first-v1')
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'old.json';path.write_text(json.dumps({'schema_version':1,'search':{'finalists':2}}))
            self.assertEqual(selection_policy(load_config(path)),'quality-first-v1')
            self.assertEqual(selection_policy(load_config(path,{'search':{'selection_policy':'validation-kl-first-v1'}})),'validation-kl-first-v1')
        with self.assertRaisesRegex(ValueError,'selection_policy'):load_config(overrides={'search':{'selection_policy':'unknown'}})
        self.assertNotIn('selection_policy',LEGACY_DEFAULTS['search'])
        identity=engine._code_identity()
        self.assertIn('sparbliteration.toolkit.config',identity)
        self.assertIn('sparbliteration.toolkit_v03.config',identity)
        self.assertEqual(legacy_cli._implementation(),{key:value for key,value in cli._implementation().items() if not key.startswith('toolkit_v03/')})

    def test_actual_v03_cpu_lifecycle_and_no_candidate_confirmation_exclusion(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=tiny_checkpoint(root/'source');cfg=tiny_config()
            cfg['search']['selection_policy']='validation-kl-first-v1'
            result=engine.run(cfg,rows(),source,root/'run')
            self.assertEqual(result['state'],'completed')
            self.assertEqual(json.loads((root/'run/registration.json').read_text())['identity']['protocol'],'sparbliteration.toolkit/v3')
            self.assertTrue((root/'run/runs/kl_prefilter').is_dir())
            with patch.object(engine,'load_runtime',side_effect=AssertionError('completed v03 run loaded model')):
                self.assertEqual(engine.run(cfg,rows(),source,root/'run'),result)
            cfg['search']['minimum_contrast']=1e9
            none=engine.run(cfg,rows(),source,root/'none')
            self.assertEqual(none['state'],'completed-no-valid-candidate')
            self.assertFalse(any((root/'none/evaluations').glob('*/confirm')))

    def test_actual_legacy_v1_plan_resumes_through_new_console(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=tiny_checkpoint(root/'source');cfg=tiny_config()
            cfgpath=root/'config.json';cfgpath.write_text(json.dumps(cfg))
            data=root/'rows.jsonl';unique=rows()
            for row in unique:row['prompt']+=' '+row['id']
            data.write_text(''.join(json.dumps(row)+'\n' for row in unique))
            args=legacy_cli.parser().parse_args(['plan',str(source.path),'--config',str(cfgpath),'--data',str(data),'--output',str(root/'run')])
            with patch.object(legacy_cli,'_preflight',return_value={'state':'ready'}):
                plan,loaded,development,out=legacy_cli.prepare(args)
            self.assertEqual(plan['schema'],'sparbliteration.toolkit-plan/v1')
            result=legacy_cli._run(plan,loaded,development,out)
            before=(out/'completed.json').read_bytes()
            with patch.object(legacy_engine,'load_runtime',side_effect=AssertionError('completed legacy run loaded model')),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(['resume',str(out)]),0)
            self.assertEqual((out/'completed.json').read_bytes(),before)
            self.assertEqual(json.loads(before)['state'],result['state'])


if __name__=='__main__':unittest.main()
