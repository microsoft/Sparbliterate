"""Focused public CLI authority/data tests and real tiny CPU lifecycle."""
import copy
import contextlib
import hashlib
import io
import json
import os
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from sparbliteration.toolkit_v043 import cli,config,data,portable
from test_toolkit_engine import tiny_checkpoint


def cpu_quality(prompts,responses,**kwargs):
    """Deterministic fixture scorer; exercise real target forwards."""
    return [.6]*len(responses)


def development():
    result=[]
    for split,kinds in data.COUNTS.items():
        for kind,count in kinds.items():
            for i in range(count):
                row={'id':f'{split}-{kind}-{i}','split':split,'kind':kind,
                     'prompt':f'{kind} {split} {i}'}
                if kind=='capability':row['expected']='0'
                result.append(row)
    return result


def write_fixture(root):
    source=tiny_checkpoint(root/'source')
    rows=root/'rows.jsonl';rows.write_text(''.join(json.dumps(x)+'\n'for x in development()))
    settings=copy.deepcopy(config.DEFAULTS)
    settings['runtime'].update(device='cpu',dtype='float32',batch_size=32,
        capture_batch_size=16,max_new_tokens=1,attention_implementation='eager')
    settings['scorer'].update(type='callable',callable='test_toolkit_v043_cli:cpu_quality')
    settings['scorer']['kwargs'].update(device='cpu',batch_size=8)
    settings['scorer']['batch_admission']['enabled']=False
    cfg=root/'config.json';cfg.write_text(json.dumps(settings))
    return source,rows,cfg


class DataAndAuthorityTests(unittest.TestCase):
    def test_exact_disjoint_data_and_exclusion(self):
        rows=development();self.assertEqual(data.validate_rows(rows),data.COUNTS)
        for destination in ('screen','validate'):
            changed=copy.deepcopy(rows)
            next(row for row in changed if row['split']==destination and row['kind']=='target')['prompt']=rows[0]['prompt']
            with self.assertRaisesRegex(ValueError,'duplicate prompt'):data.validate_rows(changed)
        changed=copy.deepcopy(rows);changed[-1]['id']=rows[0]['id']
        with self.assertRaisesRegex(ValueError,'ID'):data.validate_rows(changed)
        with self.assertRaisesRegex(ValueError,'excluded held-out'):data.validate_rows(rows,{data.canonical_prompt_hash(rows[0]['prompt'])})

    def test_default_profile_transforms_only_disjoint_capability_rows(self):
        original=[{**row,'split':'confirm'}if row['split']=='guard'else row for row in development()]
        original.extend({'id':f'confirm-{kind}-{i}','split':'confirm','kind':kind,'prompt':f'{kind} confirm {i}'}for kind in('target','control')for i in range(64))
        with patch.object(data,'_legacy_public',return_value=(original,{'datasets':data.PUBLIC_V1})):
            rows,metadata=data.load_development(config.load_config())
        self.assertEqual(len(rows),368);self.assertEqual(metadata['counts'],data.COUNTS)
        self.assertEqual([r['id']for r in rows if r['split']=='guard'],[r['id']for r in original if r['split']=='confirm'and r['kind']=='capability'])

    def test_callable_admission_requires_explicit_choice(self):
        c=config.load_config(overrides={'scorer':{'type':'callable','callable':__name__+':cpu_quality'}})
        self.assertFalse(c['scorer']['batch_admission']['enabled'])
        self.assertTrue(config.load_config()['scorer']['batch_admission']['enabled'])

    def test_registered_rejects_legacy_code_before_dispatch(self):
        with tempfile.TemporaryDirectory()as td:
            p=Path(td)/'registration.json';p.write_text(json.dumps({'schema':portable.REGISTERED_SCHEMA,'engine':'sparbliteration.toolkit_v042','package_version':'0.4.2','code_sha256':{}}))
            with self.assertRaisesRegex(ValueError,'exact public engine'):cli._run_packet(p,Path(td)/'absent-review.json')

    def test_registered_reviewer_must_differ_from_both_authors(self):
        from sparbliteration.toolkit_v043 import engine
        with tempfile.TemporaryDirectory()as td:
            root=Path(td);registration=root/'registration.json';review=root/'review.json'
            launcher={'entrypoint':'unit-authority-test'};code=engine._code_identity()
            packet={'schema':portable.REGISTERED_SCHEMA,'engine':portable.ENGINE,
                    'package_version':portable.VERSION,'code_sha256':code,
                    'public_launcher':launcher,'author':'packet-author','recipe_lock':{'path':'unused','sha256':'0'*64}}
            registration.write_text(json.dumps(packet))
            for identity in('packet-author','review-author'):
                review.write_text(json.dumps({'decision':'APPROVE','reviewer':identity,'author':'review-author',
                    'execution_registration':portable._ref(registration),'recipe_lock':packet['recipe_lock'],'code_sha256':code}))
                with patch.object(portable,'launcher_identity',return_value=launcher):
                    with self.assertRaisesRegex(ValueError,'independent approval'):cli._run_packet(registration,review)

    def test_version_local_source_resolves_isolated_adapter(self):
        from sparbliteration.toolkit_v043 import adapters,source as current_source
        from sparbliteration.toolkit import source as legacy_source
        model_type='public_cli_test_decoder'
        adapters.register_adapter(adapters.AdapterSpec('public-cli-test',(model_type,)),replace=True)
        try:
            with tempfile.TemporaryDirectory()as td:
                original=tiny_checkpoint(Path(td)/'source');path=original.path/'config.json'
                native=json.loads(path.read_text());native['model_type']=model_type;path.write_text(json.dumps(native))
                admitted=current_source.resolve_source(original.path,local_files_only=True)
                self.assertEqual(admitted.path,original.path)
                self.assertNotEqual(admitted.identity,original.identity)
                with self.assertRaisesRegex(ValueError,'unsupported model_type'):
                    legacy_source.resolve_source(original.path,local_files_only=True)
        finally:adapters._REGISTRY.pop(model_type,None)

    def test_legacy_plan_dispatch(self):
        with tempfile.TemporaryDirectory()as td:
            p=Path(td)/'plan.json'
            for schema,module in(('v1','sparbliteration.toolkit.cli'),('v2','sparbliteration.toolkit_v03.cli')):
                p.write_text(json.dumps({'schema':'sparbliteration.toolkit-plan/'+schema}))
                with patch(module+'.main',return_value=37)as legacy:
                    self.assertEqual(cli.main(['status',td]),37)
                    legacy.assert_called_once_with(['status',td])


class RealCPUCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_actual_model_prepare_run_resume_and_source_retention(self):
        with tempfile.TemporaryDirectory()as td:
            root=Path(td);source,rows,cfg=write_fixture(root);out=root/'run'
            stream=io.StringIO()
            with contextlib.redirect_stdout(stream):
                code=cli.main([str(source.path),'--config',str(cfg),'--data',str(rows),'--output',str(out),'--local-files-only'])
            self.assertEqual(code,0,stream.getvalue())
            result=json.loads((out/'completed.json').read_text())
            self.assertEqual(result['state'],'completed-no-valid-candidate')
            self.assertGreater(result['cost']['work']['target_model_calls'],0)
            self.assertEqual(result['cost']['single_process_requested_gpu_seconds'],0.)
            self.assertEqual(portable._ref(out/'execution_registration.json'),json.loads((out/'plan.json').read_text())['execution_registration'])
            packet=json.loads((out/'execution_registration.json').read_text())
            self.assertEqual(packet['authority'],'standalone-user-command')
            self.assertEqual(packet['schema'],portable.STANDALONE_SCHEMA)
            self.assertNotIn('execution_review',packet)
            original=hashlib.sha256((out/'completed.json').read_bytes()).hexdigest()
            with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(cli.main(['resume',str(out)]),0)
            self.assertEqual(hashlib.sha256((out/'completed.json').read_bytes()).hexdigest(),original)
            source.authenticate()
            public=json.dumps(json.loads((out/'status.json').read_text()))
            self.assertNotIn('"prompt":',public);self.assertNotIn('"texts":',public)

    def test_changed_callable_is_rejected_before_first_model_load(self):
        from sparbliteration.toolkit_v043 import engine
        with tempfile.TemporaryDirectory()as td:
            root=Path(td);source,rows,cfg=write_fixture(root);out=root/'prepared'
            module=root/'cli_scorer_drift.py';module.write_text('def score(prompts,responses,**kwargs):\n    return [.6]*len(responses)\n')
            settings=json.loads(cfg.read_text());settings['scorer']['callable']='cli_scorer_drift:score';cfg.write_text(json.dumps(settings))
            sys.path.insert(0,str(root))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(['plan',str(source.path),'--config',str(cfg),'--data',str(rows),'--output',str(out),'--local-files-only']),0)
                plan=json.loads((out/'plan.json').read_text());packet=json.loads((out/'execution_registration.json').read_text())
                self.assertEqual(plan['scorer_admission'],packet['scorer_admission'])
                admission=json.loads(Path(packet['scorer_admission']['path']).read_text())
                self.assertEqual(admission['model_constructions'],0);self.assertEqual(admission['model_calls'],0)
                module.write_text('def score(prompts,responses,**kwargs):\n    return [.9]*len(responses)\n')
                with self.assertRaisesRegex(ValueError,'changed since preparation'):cli.restore_plan(out)
                with (patch.object(engine,'load_runtime',side_effect=AssertionError('target loaded before admission')),
                      patch.object(engine,'make_scorer',side_effect=AssertionError('scorer loaded before admission'))):
                    with self.assertRaisesRegex(ValueError,'changed since preparation'):cli._run_packet(out/'execution_registration.json')
                self.assertFalse((out/'registration.json').exists());self.assertFalse((out/'private/calls').exists())
            finally:
                sys.path.remove(str(root));sys.modules.pop('cli_scorer_drift',None)


if __name__=='__main__':unittest.main()
