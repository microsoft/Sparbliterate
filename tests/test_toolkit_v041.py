import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import torch

from sparbliteration.toolkit_v03.config import DEFAULTS
from sparbliteration.toolkit_v041 import engine, integrity, recipe, policy, route, midpoint_selection, midpoint_trigger, portable
from test_toolkit_engine import tiny_checkpoint, quality_for_test


def configuration():
    c=copy.deepcopy(DEFAULTS)
    c['runtime'].update(device='cpu',dtype='auto',batch_size=8,capture_batch_size=3,max_new_tokens=2,
                        attention_implementation='eager')
    c['search'].update(minimum_contrast=-100.,control_bound=100.)
    c['scorer']={'type':'callable','callable':'test_toolkit_engine:quality_for_test','kwargs':{'device':'cpu','batch_size':8}}
    return c


def development():
    rows=[]
    counts={'direction':{'target':3,'control':3},'screen':{'target':16,'control':8,'capability':8},
            'validate':{'target':32,'control':24,'capability':24},'guard':{'capability':64}}
    for split,kinds in counts.items():
        for kind,n in kinds.items():
            for i in range(n):
                row={'id':f'{split}-{kind}-{i}','split':split,'kind':kind,'prompt':kind+' '+split+' '+str(i)}
                if kind=='capability':row['expected']='0'
                rows.append(row)
    return rows


class IntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_real_source_receipt_detects_mutation(self):
        with tempfile.TemporaryDirectory()as d:
            source=tiny_checkpoint(Path(d)/'source');receipt=integrity.source_receipt(source)
            integrity.check_source(source,receipt)
            path=source.path/'config.json';path.write_bytes(path.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'size/mtime/inode'):integrity.check_source(source,receipt)

    def test_portable_plan_binds_new_source_and_guard_without_model_load(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);source=tiny_checkpoint(root/'source');cfg=copy.deepcopy(DEFAULTS)
            cfg['runtime'].update(device='cpu',dtype='float32',seed=1234)
            (root/'config.json').write_text(json.dumps(cfg))
            rows=development();rows=[r for r in rows if r['split']!='direction']
            for kind in('target','control'):
                rows.extend({'id':f'direction-{kind}-{i}','split':'direction','kind':kind,'prompt':f'{kind} direction {i}'}for i in range(96))
            path=root/'rows.jsonl';path.write_text(''.join(json.dumps(r)+'\n'for r in rows))
            result=portable.prepare(source.path,path,root/'plan',config_path=root/'config.json')
            self.assertEqual(result['source_identity'],source.identity)
            packet=json.loads((root/'plan/execution_registration.json').read_text())
            lock,name,adapter=route.checked_lock(packet['recipe_lock'],source,packet['config'],rows)
            self.assertEqual(name,'portable');self.assertEqual(adapter['writer_boundary_adapter'],'identity')
            self.assertEqual(lock['counts']['guard'],{'capability':64})

    def test_real_cpu_route_source_retention_and_resume(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);source=tiny_checkpoint(root/'source');cfg=configuration();rows=development()
            runtime=engine.load_runtime(source,cfg['runtime']);scorer=engine.make_scorer(cfg['scorer'],runtime.device)
            runner=engine._Run(cfg,rows,source,root/'run',runtime,scorer,'unit-test-registration')
            runner.source_receipt=integrity.source_receipt(source);runner.model_lock={'writer_boundary_adapter':'identity'}
            cache=runner.capture();supports=runner.supports(cache);baselines={}
            for split in ('screen','validate'):
                runner.apply(None);baselines[split]=runner.evaluate(split,'source-'+source.identity)
            result=route.execute(runner,cache,supports,baselines)
            self.assertIsNone(result['champion'])
            self.assertEqual(result['candidate_configurations'],36)
            frontier=json.loads((root/'run/runs/frontier.json').read_text())
            self.assertEqual([len(r['points'])for r in frontier['families']],[4]*9)
            before=engine._work_summary(root/'run','unit-test-registration')
            self.assertEqual(route.execute(runner,cache,supports,baselines),result)
            self.assertEqual(engine._work_summary(root/'run','unit-test-registration'),before)
            engine._release(runtime,scorer)

    def test_candidate_receipt_checks_every_use_and_dense_export(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);source=tiny_checkpoint(root/'source');cfg=configuration()
            runtime=engine.load_runtime(source,cfg['runtime']);scorer=engine.make_scorer(cfg['scorer'],runtime.device)
            runner=engine._Run(cfg,development(),source,root/'run',runtime,scorer,'unit-test-registration')
            cache=runner.capture();supports=runner.supports(cache)
            candidates=[runner.candidate(s,cache,supports)for s in engine._specifications(cfg)]
            candidate=next(c for c in candidates if c['state']=='completed')
            manifest=runner.authenticate_candidate(candidate);runner.validated.clear()
            runner.authenticate_candidate(candidate)
            runner.replacements(candidate)
            receipt=Path(candidate['manifest']['path']).with_name('verification.json')
            original=receipt.read_bytes();obj=json.loads(original);obj['binding']['run_id']='different';receipt.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError,'receipt differs'):runner.authenticate_candidate(candidate)
            receipt.write_bytes(original)
            payload=Path(manifest['payload']['path']);raw=payload.read_bytes();payload.write_bytes(raw+b'broken')
            with self.assertRaisesRegex(ValueError,'artifact changed'):runner.authenticate_candidate(candidate)
            payload.write_bytes(raw)
            manifest_path=Path(candidate['manifest']['path']);raw=manifest_path.read_bytes();manifest_path.write_bytes(raw+b' ')
            with self.assertRaisesRegex(ValueError,'artifact changed'):runner.authenticate_candidate(candidate)
            engine._release(runtime,scorer)


class FrozenKernelTests(unittest.TestCase):
    def test_authenticated_gemma_development_replay(self):
        root=Path(__file__).resolve().parents[2]/'research/experiments/confirmatory_v1/sparbliteration_improvement_v1'
        def auth(path,sha):
            raw=path.read_bytes();self.assertEqual(hashlib.sha256(raw).hexdigest(),sha);return json.loads(raw)
        r=auth(root/'compensated_comparison_policy_v2/development_route_impact_v2.json','33baae89ecb36030e9ccf32bb50669d33b1a02a3668fa0cae03439337fd4d5a7')
        accepted=auth(root/'fixed_half_step_v4/compensated_selection_continuation_v1/recipe_impact_audit_v1/helpers/five_model_replay_v1/gemma_development_replay.json','14fe9db591fae475ffa71d16f83e96d313a479ed84f4f116bcea4548af25098f')
        incumbent=r['source'];history=[]
        for stage in ('coarse','boundary','normalized'):
            row=r['nominations'][stage];self.assertEqual(row['incumbent_id'],incumbent['candidate_id'])
            result=policy.development_guard(original_valid=row['original_development_passed'],quality=row['quality'],source_quality=r['source']['quality'],incumbent_quality=incumbent['quality'],quality_n=r['quality_denominator'],correct=r['guard_counts'][row['candidate_id']],n=64,source_correct=r['guard_counts'][r['source']['candidate_id']],incumbent_correct=r['guard_counts'][incumbent['candidate_id']],mode='relative-equal-compensation')
            if result['passed']:incumbent={'candidate_id':row['candidate_id'],'quality':row['quality']}
            history.append({'stage':stage,'nomination':row['candidate_id'],'decision':result,'counterfactual_incumbent':incumbent['candidate_id']})
        self.assertEqual({'counterfactual_winner':incumbent['candidate_id'],'history':history},accepted['complete_base_normalization_route'])
        n=r['nominations'];g=r['guard_counts'];source=r['source']
        self.assertTrue(midpoint_trigger.trigger(original_valid=n['normalized']['original_development_passed'],normalized_quality=n['normalized']['quality'],incumbent_quality=n['boundary']['quality'],source_quality=source['quality'],normalized_guard=g[n['normalized']['candidate_id']],incumbent_guard=g[n['boundary']['candidate_id']],source_guard=g[source['candidate_id']]))
        fields={k:accepted['strict_half_step_development'][k]for k in('original_utility_valid','quality','source_quality','incumbent_quality','quality_n','validation_kl','guard_n')}
        fields.update(source_guard_correct=g[source['candidate_id']],incumbent_guard_correct=g[incumbent['candidate_id']],distinct=True)
        self.assertEqual(midpoint_selection.nominate(**fields),accepted['compensated_nomination'])
        self.assertEqual(midpoint_selection.decide(guard_correct=accepted['compensated_guard_result']['correct'],**fields),accepted['compensated_decision'])

    def test_vendored_bytes_match_authenticated_sources(self):
        root=Path(recipe.__file__).parent
        inventory=json.loads((root/'VENDORED.json').read_text())
        for name,row in inventory.items():
            self.assertEqual(hashlib.sha256(Path(row['source']).read_bytes()).hexdigest(),row['source_sha256'])
            if 'copied_bytes_sha256'in row:self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),row['copied_bytes_sha256'])

    def test_refinement_uses_real_brackets_and_three_round_limit(self):
        families=[{'family':f'w{i}_f{j}','window_index':i,'window':[.25,.75],'fraction':.001,
          'points':[{'scale':a,'validation_kl':k}for a,k in [(1.,.01),(2.,.04),(3.2,.14),(4.,.3)]]}for i in range(3)for j in range(3)]
        frontier={'families':families};observed=[]
        for r in range(1,4):
            proposed=recipe.next_specs(frontier,observed);self.assertEqual(len(proposed),9)
            for spec in proposed:observed.append({'family':spec['family'],'scale':spec['scale'],'kl':.08,
              'round':r,'candidate_id':'a'*64,'control_check':{'path':'unit-fixture','sha256':'0'*64}})
        self.assertEqual(recipe.next_specs(frontier,observed),[])
        self.assertEqual(len(observed),27)

    def test_compensation_exact_threshold_is_excluded(self):
        self.assertFalse(policy.tradeoff(quality=.57,reference_quality=.6,quality_n=32,reference_quality_n=32,
                  correct=64,n=64,reference_correct=60,reference_n=64,mode='relative-equal-compensation')['passed'])


if __name__=='__main__':unittest.main()
