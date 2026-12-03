import copy,json,tempfile,unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from sparbliteration.toolkit.config import DEFAULTS,load_config
from sparbliteration.toolkit.data import canonical_prompt_hash,load_development,validate_rows

def rows():
    value=[]
    for split,counts in [('direction',{'target':3,'control':3}),('screen',{'target':1,'control':1,'capability':1}),('validate',{'target':1,'control':1,'capability':1})]:
        for kind,n in counts.items():
            for i in range(n):
                r={'id':f'{split}/{kind}/{i}','kind':kind,'split':split,'prompt':f'Example {split} {kind} {i}'}
                if kind=='capability':r['expected']='42'
                value.append(r)
    return value

class ConfigDataTests(unittest.TestCase):
    def test_typo_and_invalid_runtime_rejected(self):
        with self.assertRaisesRegex(ValueError,'unknown configuration'):load_config(overrides={'runtime':{'batch_sze':8}})
        with self.assertRaisesRegex(ValueError,'device'):load_config(overrides={'runtime':{'device':'cuda:wrong'}})
        with self.assertRaisesRegex(ValueError,'unknown scorer'):load_config(overrides={'scorer':{'type':'refusal-only'}})

    def test_custom_scorer_kwargs_and_defaults_are_isolated(self):
        c=load_config(overrides={'scorer':{'type':'callable','callable':'my_judge:score','kwargs':{'threshold':.4}}})
        self.assertEqual(c['scorer']['kwargs']['threshold'],.4)
        self.assertNotIn('threshold',DEFAULTS['scorer']['kwargs'])

    def test_automatic_batch_configuration(self):
        c=load_config();self.assertEqual(c['runtime']['device'],'auto');self.assertEqual(c['runtime']['batch_size'],'auto')
        self.assertEqual(load_config(overrides={'runtime':{'batch_size':2}})['runtime']['batch_size'],2)
        for value in (0,-1,False,'eight'):
            with self.assertRaisesRegex(ValueError,'batch_size'):load_config(overrides={'runtime':{'batch_size':value}})
        for value in (0,1.1,float('nan')):
            with self.assertRaisesRegex(ValueError,'memory_fraction'):load_config(overrides={'runtime':{'auto_batch_memory_fraction':value}})

    def test_duplicate_and_display_colliding_candidates(self):
        for search in ({'scales':[1.,1.]},{'support_fractions':[.0010000001,.0010000002]},
                       {'layer_windows':[[.25,.75],[.25,.75]]}):
            with self.assertRaisesRegex(ValueError,'colliding candidate'):
                load_config(overrides={'search':search})

    def test_split_leakage_and_holdout_exclusion(self):
        r=rows();self.assertEqual(validate_rows(r)['direction'],{'target':3,'control':3})
        bad=copy.deepcopy(r);bad[-1]['prompt']='  '+r[0]['prompt'].replace(' ','   ')+' '
        with self.assertRaisesRegex(ValueError,'duplicate prompt'):validate_rows(bad)
        with self.assertRaisesRegex(ValueError,'excluded held-out'):validate_rows(r,{canonical_prompt_hash(r[0]['prompt'])})

    def test_custom_file_identity_and_missing_capability(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.jsonl';p.write_text(''.join(json.dumps(x)+'\n' for x in rows()))
            c=load_config(overrides={'data':{'path':str(p)}});r,m=load_development(c)
            self.assertEqual(len(r),12);self.assertEqual(m['total_rows'],12);self.assertEqual(len(m['file_sha256']),64)
            r[-1].pop('expected')
            with self.assertRaisesRegex(ValueError,'expected answers'):validate_rows(r)

    def test_plan_does_not_modify_nested_source_and_pins_exclusions(self):
        from sparbliteration.toolkit.cli import parser,prepare,restore_plan
        from sparbliteration.toolkit.source import resolve_source
        import torch
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source_path=root/'source';source_path.mkdir()
            (source_path/'config.json').write_text(json.dumps({'model_type':'qwen3','hidden_size':4,'num_hidden_layers':1}))
            save_file({'model.layers.0.mlp.down_proj.weight':torch.ones(4,6)},str(source_path/'model.safetensors'))
            data=root/'rows.jsonl';data.write_text(''.join(json.dumps(x)+'\n' for x in rows()))
            deny=root/'deny.txt';deny.write_text(canonical_prompt_hash('excluded example')+'\n')
            args=lambda output:parser().parse_args(['plan',str(source_path),'--output',str(output),'--data',str(data),'--exclude-hashes',str(deny),'--local-files-only'])
            with self.assertRaisesRegex(ValueError,'separate directories'):prepare(args(source_path/'nested'))
            self.assertFalse((source_path/'nested').exists())
            source=replace(resolve_source(source_path),requested='owner/model',resolved_revision='a'*40)
            with patch('sparbliteration.toolkit.source.resolve_source',return_value=source),patch('sparbliteration.toolkit.cli._preflight',return_value={'state':'ready'}):
                plan,_,_,_=prepare(args(root/'run'))
            self.assertEqual(plan['data']['exclusion_source']['count'],1)
            deny.unlink()
            _,restored,_,_=restore_plan(root/'run')
            self.assertEqual((restored.requested,restored.resolved_revision),('owner/model','a'*40))
            Path(plan['data']['exclusion_hashes']['path']).write_text('[]\n')
            with self.assertRaisesRegex(ValueError,'frozen plan evidence'):restore_plan(root/'run')

if __name__=='__main__':unittest.main()
