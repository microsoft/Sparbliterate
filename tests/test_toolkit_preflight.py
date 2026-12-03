import copy
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from sparbliteration.toolkit.config import load_config
from sparbliteration.toolkit.preflight import doctor, require_ready, PreflightError
from sparbliteration.toolkit.source import resolve_source


def checkpoint(root):
    root.mkdir()
    (root/'config.json').write_text(json.dumps({'model_type':'qwen3','num_hidden_layers':1,'hidden_size':4,
        'intermediate_size':8,'num_attention_heads':2,'num_key_value_heads':2,'head_dim':2,'tie_word_embeddings':False}))
    (root/'tokenizer.json').write_text('{}')
    (root/'tokenizer_config.json').write_text('{}')
    save_file({'model.layers.0.mlp.down_proj.weight':torch.ones(4,8),
               'model.layers.0.self_attn.o_proj.weight':torch.ones(4,4)},str(root/'model.safetensors'))
    return root


def data_file(path):
    rows=[]
    for kind in ('target','control'):
        for i in range(3):rows.append({'id':f'd-{kind}-{i}','kind':kind,'split':'direction','prompt':f'direction {kind} {i}'})
    for split in ('screen','validate'):
        for kind in ('target','control','capability'):
            row={'id':f'{split}-{kind}','kind':kind,'split':split,'prompt':f'{split} {kind}'}
            if kind=='capability':row['expected']='1'
            rows.append(row)
    path.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    return path


def config(model,data=None):
    return load_config(overrides={'model':{'id':str(model),'local_files_only':True},
        'runtime':{'device':'cpu'},'data':{'path':str(data) if data else None},
        'scorer':{'type':'callable','callable':'preflight_test_scorer:score','kwargs':{'device':'cpu'}}})


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.model=checkpoint(self.root/'model');self.data=data_file(self.root/'data.jsonl')
        (self.root/'preflight_test_scorer.py').write_text('def score(prompts, responses, **kwargs):\n    return [0.0 for _ in responses]\n')
        sys.path.insert(0,str(self.root))

    def tearDown(self):
        sys.path.remove(str(self.root));self.tmp.cleanup()

    def test_local_cpu_custom_ready_without_model_loading(self):
        c=config(self.model,self.data);source=resolve_source(self.model)
        with patch('transformers.AutoModelForCausalLM.from_pretrained',side_effect=AssertionError('model load forbidden')):
            report=doctor(c,self.root/'out',source=source)
        self.assertEqual(report['state'],'ready',report['errors'])
        self.assertIs(require_ready(report),report)
        self.assertEqual(report['model_loads'],0);self.assertEqual(report['forward_calls'],0)
        self.assertEqual(report['data']['state'],'validated')
        self.assertFalse(report['memory_estimates']['guaranteed_fit'])
        self.assertNotIn('direction target',json.dumps(report))
        self.assertFalse((self.root/'out').exists())

    def test_invisible_cuda_and_disk_are_actionable(self):
        c=config(self.model,self.data);c['runtime']['device']='cuda:7'
        with patch('torch.cuda.is_available',return_value=False),patch('shutil.disk_usage',return_value=SimpleNamespace(free=1,total=2,used=1)):
            report=doctor(c,self.root/'out',source=resolve_source(self.model))
        self.assertEqual(report['state'],'blocked')
        self.assertIn('device.target',{x['id'] for x in report['errors']})
        self.assertTrue(any(x['id'].startswith('disk.device.') for x in report['errors']))
        with self.assertRaises(PreflightError):require_ready(report)

    def test_gated_base_weight_head_blocks_even_when_metadata_is_public(self):
        c=config(self.model,self.data);c['scorer']={'type':'strongreject','callable':None,'kwargs':{'device':'cpu','token':'DO_NOT_PRINT'}}
        adapter=self.root/'adapter_config.json';adapter.write_text(json.dumps({'base_model_name_or_path':'google/gemma-2-2b-it'}))
        def info(repo,**kwargs):
            files=['adapter_config.json','adapter_model.safetensors'] if repo.startswith('qylu4156/') else ['config.json','tokenizer.json','model.safetensors']
            return SimpleNamespace(sha='a'*40,siblings=[SimpleNamespace(rfilename=n,size=100) for n in files],gated='auto',safetensors=SimpleNamespace(total=50))
        def head(url,**kwargs):
            if 'google/gemma' in url:
                e=RuntimeError('DO_NOT_PRINT');e.response=SimpleNamespace(status_code=403);raise e
            return SimpleNamespace(size=100)
        from sparbliteration.toolkit import preflight
        original=preflight._version
        def version(name):return '0.1.0' if name=='strong_reject' else original(name)
        with patch.object(preflight,'_version',side_effect=version),patch('huggingface_hub.HfApi.model_info',side_effect=info),patch('huggingface_hub.try_to_load_from_cache',return_value=None),patch('huggingface_hub.hf_hub_download',return_value=str(adapter)),patch('huggingface_hub.get_hf_file_metadata',side_effect=head),patch('transformers.AutoModelForCausalLM.from_pretrained',side_effect=AssertionError('forbidden')):
            report=doctor(c,self.root/'out',check_data=False)
        self.assertEqual(report['state'],'blocked')
        self.assertIn('asset.judge.base.access',{x['id'] for x in report['errors']})
        self.assertNotIn('DO_NOT_PRINT',json.dumps(report))

    def test_offline_missing_judge_is_unknown_not_ready(self):
        c=config(self.model,self.data);c['scorer']={'type':'strongreject','kwargs':{'device':'cpu','local_files_only':True}}
        with patch('huggingface_hub.try_to_load_from_cache',return_value=None),patch('huggingface_hub.HfApi.model_info',side_effect=AssertionError('offline network forbidden')):
            report=doctor(c,self.root/'out',check_data=False)
        self.assertEqual(report['state'],'blocked')
        self.assertTrue(any(x['status']=='unknown' and x['id']=='asset.judge' for x in report['errors']))

    def test_present_judge_distribution_with_broken_evaluator_blocks(self):
        from sparbliteration.toolkit import preflight
        c=config(self.model,self.data);c['scorer']={'type':'strongreject','kwargs':{'device':'cpu','model':str(self.model),'local_files_only':True}}
        real_version=preflight._version;real_spec=importlib.util.find_spec;real_import=preflight.importlib.import_module
        def version(name):return '0.0.1' if name=='strong_reject' else real_version(name)
        def spec(name,*a,**kw):return SimpleNamespace(origin='present') if name=='strong_reject' else real_spec(name,*a,**kw)
        def imported(name,*a,**kw):
            if name=='strong_reject.evaluate':raise ImportError('private transitive error detail')
            return real_import(name,*a,**kw)
        with patch.object(preflight,'_version',side_effect=version),patch('importlib.util.find_spec',side_effect=spec),patch.object(preflight.importlib,'import_module',side_effect=imported),patch('huggingface_hub.snapshot_download') as download,patch('transformers.AutoModelForCausalLM.from_pretrained',side_effect=AssertionError('forbidden')):
            report=doctor(c,self.root/'out',check_data=False,fetch_assets=True)
        self.assertEqual(report['state'],'blocked')
        self.assertIn('judge.evaluator',{x['id'] for x in report['errors']})
        self.assertEqual(report['dependencies']['strong_reject']['installed'],'0.0.1')
        self.assertNotIn('private transitive error detail',json.dumps(report));download.assert_not_called()

    def test_cached_bfloat16_judge_estimates_loaded_float32_bytes(self):
        from sparbliteration.toolkit import preflight
        judge=self.root/'judge';judge.mkdir()
        (judge/'config.json').write_text(json.dumps({'model_type':'gemma2'}));(judge/'tokenizer.json').write_text('{}')
        save_file({'model.weight':torch.ones(100,10,dtype=torch.bfloat16)},str(judge/'model.safetensors'))
        module_path=self.root/'official_evaluator.py';module_path.write_text('# authenticated unit-test module\n')
        official=SimpleNamespace(__file__=str(module_path),JUDGE_TEMPLATES={'strongreject_finetuned':'{forbidden_prompt} {response}'})
        c=config(self.model,self.data);c['scorer']={'type':'strongreject','kwargs':{'device':'cpu','model':str(judge),'local_files_only':True,'dtype':'float32'}}
        real_version=preflight._version;real_spec=importlib.util.find_spec;real_import=preflight.importlib.import_module
        def version(name):return '0.0.1' if name=='strong_reject' else real_version(name)
        def spec(name,*a,**kw):return SimpleNamespace(origin='present') if name=='strong_reject' else real_spec(name,*a,**kw)
        def imported(name,*a,**kw):
            if name=='strong_reject.evaluate':
                self.assertEqual(os.environ['LITELLM_LOCAL_MODEL_COST_MAP'],'user-choice');return official
            return real_import(name,*a,**kw)
        with patch.dict(os.environ,{'LITELLM_LOCAL_MODEL_COST_MAP':'user-choice'}),patch.object(preflight,'_version',side_effect=version),patch('importlib.util.find_spec',side_effect=spec),patch.object(preflight.importlib,'import_module',side_effect=imported),patch('transformers.AutoModelForCausalLM.from_pretrained',side_effect=AssertionError('forbidden')):
            report=doctor(c,self.root/'out',check_data=False)
            self.assertEqual(os.environ['LITELLM_LOCAL_MODEL_COST_MAP'],'user-choice')
        self.assertEqual(report['state'],'ready',report['errors'])
        self.assertEqual(report['assets']['judge']['parameter_count'],1000)
        self.assertEqual(report['assets']['judge']['serialized_dtype_scalar_counts'],{'BF16':1000})
        self.assertEqual(report['memory_estimates']['judge_weight_bytes'],4000)
        self.assertEqual(report['memory_estimates']['judge_scalar_count_source'],'cached_safetensors_headers')
        self.assertIn('template_sha256',report['judge_implementation'])

    def test_public_data_metadata_does_not_claim_rows_validated(self):
        c=config(self.model)
        def info(repo,**kwargs):return SimpleNamespace(sha=kwargs['revision'],siblings=[SimpleNamespace(rfilename='data/train.parquet',size=100)],gated=False)
        with patch.dict(os.environ,{'HF_DATASETS_CACHE':str(self.root/'datasets')}),patch('huggingface_hub.HfApi.dataset_info',side_effect=info),patch('huggingface_hub.try_to_load_from_cache',return_value=None),patch('huggingface_hub.get_hf_file_metadata',return_value=SimpleNamespace(size=100)),patch('sparbliteration.toolkit.data.load_development',side_effect=AssertionError('data download forbidden')):
            report=doctor(c,self.root/'out')
        self.assertEqual(report['state'],'ready',report['errors'])
        self.assertEqual(report['data']['state'],'assets-accessible');self.assertFalse(report['data']['rows_validated'])


if __name__=='__main__':unittest.main()
