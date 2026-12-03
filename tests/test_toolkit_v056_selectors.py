"""Real-tensor conformance for the versioned selector-control interface."""
import copy,json,tempfile,unittest
from pathlib import Path
import torch
from sparbliteration.core import apply_column_edit
from sparbliteration.toolkit_v055 import engine as old_engine
from sparbliteration.toolkit_v056 import cli,config,data,engine,portable,selector_controls_v1 as selectors
from sparbliteration.toolkit_v056 import registered_specifications_v1 as finite
from test_toolkit_engine import tiny_checkpoint,rows

def fixture_quality(prompts,responses,**kwargs):return [.6]*len(prompts)


class SelectorConformance(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.source=tiny_checkpoint(self.root/'source')
        self.name='model.layers.0.mlp.down_proj.weight'
        self.reference={self.name:[1,4,7]};self.metadata={self.name:{'layer':0}}
        self.spec={'id':'point','window_index':0,'window':[.25,.75],'fraction':.01,'scale':1.}
    def tearDown(self):self.temp.cleanup()
    def write(self,name,value):
        p=self.root/name;p.write_text(json.dumps(value));return {'path':str(p),'sha256':__import__('hashlib').sha256(p.read_bytes()).hexdigest()}
    def test_random_is_deterministic_count_matched_and_seed_specific(self):
        picks=[]
        for seed in (0,1,2):
            spec={**self.spec,'selector':{'mode':'random-per-writer-v1','seed':seed}}
            a,receipt=selectors.choose(spec,self.reference,self.source,self.metadata)
            self.assertEqual((a,receipt),selectors.choose(spec,self.reference,self.source,self.metadata))
            self.assertEqual(len(a[self.name]),3);self.assertEqual(receipt['source_identity'],self.source.identity);picks.append(a[self.name])
        self.assertEqual(len({tuple(x)for x in picks}),3)
    def test_explicit_source_geometry_and_count_guards(self):
        origin=self.write('origin.json',{'method':'independent-selection'})
        body={'schema':'sparbliteration.selector-columns/v1','source_identity':self.source.identity,'columns':{self.name:[2,5,8]},'provenance':[origin]}
        ref=self.write('columns.json',body);spec={**self.spec,'selector':{'mode':'explicit-per-writer-v1','columns':ref}}
        self.assertEqual(selectors.choose(spec,self.reference,self.source,self.metadata)[0],body['columns'])
        for bad in ({**body,'source_identity':'wrong'},{**body,'columns':{self.name:[2,5]}},{**body,'columns':{self.name:[2,5,99]}},{**body,'columns':{self.name:[2,2,5]}}):
            spec['selector']['columns']=self.write('bad.json',bad)
            with self.assertRaises(ValueError):selectors.choose(spec,self.reference,self.source,self.metadata)
        (self.root/'origin.json').write_text('{}')
        with self.assertRaises(ValueError):selectors.descriptor({**self.spec,'selector':{'mode':'explicit-per-writer-v1','columns':ref}},self.source)
    def test_shared_construction_equals_old_default_and_exact_accounting(self):
        c=copy.deepcopy(config.DEFAULTS);c['runtime']['device']='cpu';cache={'stored_values':4800,'hidden_size':16,'directions':{self.name:torch.nn.functional.normalize(torch.arange(1,17,dtype=torch.float32),dim=0)},'metadata':self.metadata}
        support={'0':{'3':self.reference}}
        current=engine._Run(c,rows(),self.source,self.root/'new',None,None,'current')
        previous=old_engine._Run(c,rows(),self.source,self.root/'old',None,None,'previous')
        a=current.candidate(self.spec,cache,support);b=previous.candidate(self.spec,cache,support)
        self.assertEqual(a['candidate_id'],b['candidate_id'])
        spec={**self.spec,'id':'random0','selector':{'mode':'random-per-writer-v1','seed':0}}
        result=current.candidate(spec,cache,support)
        receipt=json.loads((self.root/'new/runs/selector_controls/random0.json').read_text())
        indices=receipt['writers'][0]['selected_columns'];direct=apply_column_edit(self.source.tensor(self.name),cache['directions'][self.name],indices,scale=1.)
        self.assertEqual(result['changed_weights'],direct.changed_values)
        self.assertAlmostEqual(receipt['stored_dtype_edit']['l2_delta'],direct.l2_delta)
        self.assertEqual(receipt['stored_dtype_edit']['selected_columns'],3)
        self.assertTrue(torch.equal(current.replacements(result)[self.name],direct.weight))
        self.source.authenticate()
    def test_finite_contract_allows_distinct_controls_not_duplicate_selector(self):
        c=copy.deepcopy(config.DEFAULTS);path=self.root/'development.jsonl';path.write_text(''.join(json.dumps(x)+'\n'for x in rows()));c['data'].update(profile='custom',path=str(path));c['search'].update(route=finite.ROUTE,specification_binding_path=str(self.root/'contract.json'))
        provenance=self.write('provenance.json',{'registered':True})
        specs=[self.spec,{**self.spec,'id':'random0','selector':{'mode':'random-per-writer-v1','seed':0}}]
        body={'schema':finite.SCHEMA,'source_identity':self.source.identity,'selection_policy':finite.SELECTION,'development_data':finite.ref(path),'development_profile':None,'numerical_runtime_settings':c['runtime'],'provenance':[provenance],'specifications':specs,'maximum_distinct_candidates':2}
        self.write('contract.json',body);self.assertEqual(len(finite.binding(c,self.source,rows())['specifications']),2)
        body['specifications'][1]['selector']={'mode':'sp'};self.write('contract.json',body)
        with self.assertRaisesRegex(ValueError,'duplicate registered specification'):finite.binding(c,self.source,rows())
    def test_control_source_preserving_export_and_independent_reload(self):
        c=copy.deepcopy(config.DEFAULTS);c['runtime']['device']='cpu'
        direction=torch.nn.functional.normalize(torch.arange(1,17,dtype=torch.float32),dim=0)
        cache={'stored_values':4800,'hidden_size':16,'directions':{self.name:direction},'metadata':self.metadata}
        run=engine._Run(c,rows(),self.source,self.root/'run',None,None,'export-test')
        candidate=run.candidate({**self.spec,'selector':{'mode':'random-per-writer-v1','seed':2}},cache,{'0':{'3':self.reference}})
        replacements=run.replacements(candidate)
        saved=engine._finish_export(self.source,self.root/'materialized',replacements,candidate)
        saved.authenticate();self.source.authenticate()
        for name in self.source.tensor_index:
            self.assertTrue(torch.equal(saved.tensor(name),replacements.get(name,self.source.tensor(name))))
        receipt=json.loads((self.root/'materialized/reload.json').read_text())
        self.assertEqual(receipt['state'],'reload-passed');self.assertEqual(receipt['target_forward_calls'],0)
    def test_export_authority_negatives_from_real_public_cpu_plan(self):
        import importlib.metadata
        if importlib.metadata.version('sparbliteration')!='0.5.6':self.skipTest('requires candidate056 installed console')
        development=[]
        for split,kinds in data.COUNTS.items():
            for kind,count in kinds.items():
                for i in range(count):
                    row={'id':f'{split}-{kind}-{i}','split':split,'kind':kind,'prompt':f'{kind} {split} {i}'}
                    if kind=='capability':row['expected']='0'
                    development.append(row)
        p=self.root/'dev.jsonl';p.write_text(''.join(json.dumps(x)+'\n'for x in development))
        c=config.load_config(overrides={'model':{'id':str(self.source.path),'local_files_only':True},'data':{'profile':'custom','path':str(p)},'runtime':{'device':'cpu','dtype':'float32','max_new_tokens':1,'attention_implementation':'eager'},'search':{'route':finite.ROUTE,'specification_binding_path':str(self.root/'contract.json')},'scorer':{'type':'callable','callable':__name__+':fixture_quality','batch_admission':{'enabled':False}}})
        provenance=self.write('prespecification.json',{'test':'registered-export-admission'})
        body={'schema':finite.SCHEMA,'source_identity':self.source.identity,'selection_policy':finite.SELECTION,'development_data':finite.ref(p),'development_profile':None,'numerical_runtime_settings':c['runtime'],'provenance':[provenance],'specifications':[self.spec],'maximum_distinct_candidates':1}
        self.write('contract.json',body);cfg=self.write('settings.json',c);plan=self.root/'plan'
        portable.prepare(str(self.source.path),str(p),plan,config_path=cfg['path'],registered=True)
        with self.assertRaisesRegex(ValueError,'spec was not predeclared'):engine.export_candidate(plan,'absent',self.root/'absent')
        out=plan/'run';out.mkdir();foreign={'identity':{'execution_registration':{'path':'foreign','sha256':'0'*64}}}
        reg=self.write('plan/run/registration.json',foreign)
        self.write('plan/run/completed.json',{'state':'completed-no-valid-candidate','registration_sha256':reg['sha256']})
        with self.assertRaisesRegex(ValueError,'different execution registration'):engine.export_candidate(plan,'point',self.root/'foreign')
        plan_path=plan/'plan.json';obj=json.loads(plan_path.read_text());obj['implementation_sha256']={'changed':'0'*64};plan_path.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError,'implementation changed'):engine.export_candidate(plan,'point',self.root/'changed')

if __name__=='__main__':unittest.main()
