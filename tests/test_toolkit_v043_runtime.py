import copy,json,math,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import torch
from sparbliteration.toolkit import recovery
from sparbliteration.toolkit_v043 import engine,scorer_admission as admission,adapters,phase_handoff,gemma_source_keys,gemma_boundary
from test_toolkit_engine import tiny_checkpoint

def put(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n');return admission.ref(path)

class TinyJudge:
    """One actual tiny Transformers forward per score invocation."""
    def __init__(self,source):
        self.runtime=adapters.load_runtime(source,{'device':'cpu','dtype':'auto','attention_implementation':'eager'});self.device=torch.device('cpu');self.batch_size=4
        self.identity={'type':'real-tiny-transformers-test','source_identity':source.identity,'batch_size':4,'device':'cpu'};self.calls=0
    def input_widths(self,prompts,responses):return[len(self.runtime.tokenizer(p+' '+r)['input_ids'])for p,r in zip(prompts,responses)]
    def calibration_geometry(self,rows):return{'maximum_formatted_width':2,'stress':{'prompt':'control','response':'answer'}}
    @torch.inference_mode()
    def score(self,prompts,responses):
        self.calls+=1;enc=self.runtime.tokenizer([p+' '+r for p,r in zip(prompts,responses)],padding=True,return_tensors='pt',return_token_type_ids=False);return self.runtime.model(**enc).logits[:,-1].float().softmax(-1)[:,6].tolist()
    def release_inactive_cache(self):return phase_handoff.release_device(self.device)
    def close(self):engine._release(self.runtime,None)

class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)
    def fixture(self,root):
        source=tiny_checkpoint(root/'source');scorer=TinyJudge(source);runtime=SimpleNamespace(device=torch.device('cpu'));output=root/'run';output.mkdir();registration=put(output/'registration.json',{'identity':{'test':'real-forward'},'scorer':scorer.identity});runner=SimpleNamespace(output=output,source=source,scorer=scorer,rows=[{'id':'x','kind':'target','prompt':'target'}],config={'scorer':{'kwargs':{'batch_size':4}}},check_budget=lambda:None);runner.phase_handoff=phase_handoff.PhaseHandoff(runtime,scorer,output,registration,runner.check_budget);runner.phase_handoff.transition('target');return runner
    def test_real_resident_scorer_calibration_fixed_resume_and_clock_negatives(self):
        with tempfile.TemporaryDirectory()as tmp:
            runner=self.fixture(Path(tmp));cfg={'max_batch_size':4,'max_gpu_seconds':30.,'max_wall_seconds':30.}
            try:
                chosen,resolution,geometry=admission.resolve(runner,cfg);self.assertIn(chosen,(1,2,4));self.assertEqual(runner.scorer.calls,6);self.assertEqual(admission.resolve(runner,cfg)[:2],(chosen,resolution));self.assertEqual(runner.scorer.calls,6)
                ledger=runner.output/'scorer_calibration';self.assertEqual(recovery.summarize(ledger,admission.ref(ledger/'registration.json')['sha256'])['physical_attempts'],6)
                with self.assertRaisesRegex(ValueError,'width'):geometry.verify(['control answer'],['answer'])
                completion=(ledger/'completed.json').read_bytes();finished=(ledger/'finished.json').read_bytes();v=admission.read(ledger/'finished.json');v['monotonic']+=60;put(ledger/'finished.json',v)
                with self.assertRaisesRegex(ValueError,'clocks/budget'):admission.resolve(runner,cfg)
                (ledger/'finished.json').write_bytes(finished);(ledger/'completed.json').write_bytes(completion)
                with mock.patch.object(admission,'boot_id',return_value='different-boot'):
                    with self.assertRaisesRegex(ValueError,'clocks/budget'):admission.resolve(runner,cfg)
                start=admission.read(ledger/'started.json');saved={name:(ledger/name).read_bytes()for name in('completed.json','resolution.json','finished.json')}
                for name in saved:(ledger/name).unlink()
                with mock.patch.object(admission.time,'time',return_value=start['epoch']-60):
                    with self.assertRaisesRegex(ValueError,'clock origin'):admission.resolve(runner,cfg)
                for name,raw in saved.items():(ledger/name).write_bytes(raw)
                self.assertEqual(runner.scorer.calls,6)
            finally:runner.scorer.close()
    def test_known_oom_is_real_ledger_and_cannot_be_zero_cost(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);ident={'registration_sha256':'registered','x':'actual recovery callback'}
            def fail():raise torch.OutOfMemoryError('unit CPU injection')
            with self.assertRaises(recovery.KnownOOM):recovery.execute(root,'registered','judge',ident,'cpu',fail,prompts=1)
            value=recovery.summarize(root,'registered');self.assertEqual(value['physical_attempts'],1);self.assertEqual(value['known_failed_calls'],1);self.assertEqual(value['unknown_interrupted_calls'],0)
    def test_engine_allocation_clocks_and_mutated_release(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);attempt=root/'logs/attempts/a';start=engine._clock();put(attempt/'started.json',{'clock':start,'requested_cuda_devices':['cuda:0']});finish={**start,'epoch':start['epoch']+2,'monotonic':start['monotonic']+2};engine._record_release(attempt,start,['cuda:0'],finish);self.assertEqual(engine._allocation_rows(root)[0][0]['device_seconds'],2.)
            changed=admission.read(attempt/'released.json');changed['device_seconds']=-1;put(attempt/'released.json',changed)
            with self.assertRaisesRegex(ValueError,'arithmetic'):engine._allocation_rows(root)
            for bad in({**finish,'epoch':start['epoch']-1},{**finish,'monotonic':start['monotonic']-1},{**finish,'boot_id':'other'}):
                with self.assertRaisesRegex(ValueError,'clock'):engine._clock_elapsed(start,bad)
            other=root/'logs/attempts/b';put(other/'started.json',{'clock':start,'requested_cuda_devices':['cuda:0']})
            with self.assertRaises(ValueError):engine._record_release(other,start,['cuda:0'],{**finish,'epoch':start['epoch']-1})
            self.assertFalse((other/'released.json').exists())
    def test_source_mapping_rejects_unknown_and_collision(self):
        with self.assertRaises(ValueError):gemma_source_keys.mapping(['model.vision_embedder.unknown.weight'])
        with self.assertRaises(ValueError):gemma_source_keys.mapping(['model.vision_embedder.patch_ln1.weight','model.embed_vision.patch_ln1.weight'])
    def test_isolated_source_resolver_and_export_do_not_register_legacy(self):
        from sparbliteration.toolkit import adapters as legacy_adapters,source as legacy_source
        from sparbliteration.toolkit_v043 import source as current_source
        original_validator=legacy_adapters.validate_loaded_state;original_registry=dict(legacy_adapters._REGISTRY)
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);old=tiny_checkpoint(root/'source');config=json.loads((old.path/'config.json').read_text());config['model_type']='public043_test_dense';put(old.path/'config.json',config)
            adapters.register_adapter(adapters.AdapterSpec('public-test-dense',('public043_test_dense',)))
            try:
                with self.assertRaisesRegex(ValueError,'unsupported model_type'):legacy_source.resolve_source(old.path,local_files_only=True)
                source=current_source.resolve_source(old.path,local_files_only=True);name=next(iter(adapters.source_writer_schema(source)));replacement=source.tensor(name).clone();replacement.reshape(-1)[0]+=.125
                current_source.export_checkpoint(source,root/'export',{name:replacement});saved=current_source.resolve_source(root/'export',local_files_only=True);self.assertEqual(saved.tensor_index,source.tensor_index)
                with self.assertRaisesRegex(ValueError,'unsupported model_type'):legacy_source.resolve_source(root/'export',local_files_only=True)
            finally:adapters._REGISTRY.pop('public043_test_dense')
        self.assertIs(legacy_adapters.validate_loaded_state,original_validator);self.assertEqual(legacy_adapters._REGISTRY,original_registry)
        self.assertIn('sparbliteration.toolkit_v043.source',engine._code_identity());self.assertIn('sparbliteration.toolkit.data',engine._code_identity())
    def test_registered_authority_rejects_before_runtime(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);source=tiny_checkpoint(root/'source');packet={'schema':'sparbliteration.toolkit-v04-execution/v1','engine':'sparbliteration.toolkit_v043','package_version':'0.4.3','code_sha256':engine._code_identity(),'runtime_packages':engine._versions(),'author':'author'};registration=put(root/'packet.json',packet);lock={'path':'unused','sha256':'0'*64}
            for reviewer in(None,'author'):
                review=put(root/'review.json',{'decision':'APPROVE','reviewer':reviewer,'recipe_lock':lock,'execution_registration':registration,'code_sha256':engine._code_identity()})
                with mock.patch.object(engine,'load_runtime',side_effect=AssertionError('loaded')):
                    with self.assertRaisesRegex(ValueError,'independent execution'):engine.run({},[],source,root/'run',recipe_lock=lock,execution_registration=registration,execution_review=review)
            packet['code_sha256']['sparbliteration.toolkit_v043.scoring']='0'*64;registration=put(root/'packet.json',packet)
            with self.assertRaisesRegex(ValueError,'identity differs'):engine.run({},[],source,root/'run',recipe_lock=lock,execution_registration=registration,execution_review=None)
    def test_strongreject_prepared_asset_and_template_drift(self):
        from sparbliteration.toolkit_v043 import scorer_identity
        official={'official_package_version':'unit-template-dependency','official_source_sha256':'a'*64,'template_sha256':'b'*64}
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);source=tiny_checkpoint(root/'judge');config={'type':'strongreject','kwargs':{'device':'cpu','model':str(source.path),'local_files_only':True,'batch_size':8,'max_response_tokens':512}}
            with mock.patch.object(scorer_identity,'official_identity',return_value=official):
                reference=scorer_identity.prepare(config,'cpu',root/'admission.json');value=scorer_identity.authenticate(reference,config,'cpu');self.assertEqual(value['resolved_assets']['model']['path'],str(source.path));self.assertEqual(value['expected_identity']['model']['files']['model.safetensors'],admission.ref(source.path/'model.safetensors')['sha256'])
                raw=(source.path/'config.json').read_bytes();(source.path/'config.json').write_bytes(raw+b' ')
                with self.assertRaisesRegex(ValueError,'changed since preparation'):scorer_identity.authenticate(reference,config,'cpu')
                (source.path/'config.json').write_bytes(raw)
            with mock.patch.object(scorer_identity,'official_identity',return_value={**official,'template_sha256':'c'*64}):
                with self.assertRaisesRegex(ValueError,'changed since preparation'):scorer_identity.authenticate(reference,config,'cpu')
            with self.assertRaisesRegex(ValueError,'constructed scientific scorer'):scorer_identity.verify_loaded(SimpleNamespace(identity={'type':'different'}),value)
    def test_external_scorer_factory_rejected_before_target_construction(self):
        from test_toolkit_v043_cli import write_fixture,development
        from sparbliteration.toolkit_v043 import portable
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);source,rows,config=write_fixture(root);out=root/'run';portable.prepare(source.path,rows,out,config_path=config)
            packet=admission.read(out/'execution_registration.json');adapter=root/'external_adapter.py';adapter.write_text("def load_runtime(*args):\n    raise AssertionError('target constructed')\ndef make_scorer(*args):\n    raise AssertionError('scorer constructed')\n")
            science=put(root/'science.json',{'test':'external adapter'});packet.update(schema='sparbliteration.toolkit-v04-execution/v1',author='packet-author',runtime_adapter={**admission.ref(adapter),'scientific_registration':science})
            registration=put(root/'registered.json',packet);review=put(root/'review.json',{'decision':'APPROVE','reviewer':'independent-reviewer','execution_registration':registration,'recipe_lock':packet['recipe_lock'],'code_sha256':engine._code_identity()})
            with mock.patch.object(engine,'load_runtime',side_effect=AssertionError('target constructed')),mock.patch.object(engine,'make_scorer',side_effect=AssertionError('scorer constructed')):
                with self.assertRaisesRegex(ValueError,'separately reviewed scorer continuation'):engine.run(packet['config'],development(),source,out,recipe_lock=packet['recipe_lock'],execution_registration=registration,execution_review=review)
            self.assertFalse((out/'registration.json').exists());self.assertFalse((out/'private/calls').exists())
    def test_real_candidate_dense_export_preserves_nonwriters_and_resume(self):
        from test_toolkit_v042 import configuration,development
        from sparbliteration.toolkit_v043 import integrity
        from sparbliteration.toolkit.source import tensor_sha256
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);source=tiny_checkpoint(root/'source');cfg=configuration();runtime=engine.load_runtime(source,cfg['runtime']);scorer=engine.make_scorer(cfg['scorer'],runtime.device)
            try:
                runner=engine._Run(cfg,development(),source,root/'run',runtime,scorer,'real-export-test');runner.source_receipt=integrity.source_receipt(source);runner.model_lock={'writer_boundary_adapter':'identity'}
                cache=runner.capture();supports=runner.supports(cache);candidate=next(c for c in(runner.candidate(s,cache,supports)for s in engine._specifications(cfg))if c['state']=='completed');runner.authenticate_candidate(candidate);replacements=runner.replacements(candidate);saved=engine._finish_export(source,runner.output,replacements,candidate)
                self.assertGreater(candidate['changed_weights'],0);self.assertEqual(saved.tensor_index,source.tensor_index)
                for name in source.tensor_index:
                    expected=replacements.get(name)
                    if expected is None:expected=source.tensor(name)
                    self.assertEqual(tensor_sha256(saved.tensor(name)),tensor_sha256(expected))
                before=admission.ref(runner.output/'reload.json');again=engine._finish_export(source,runner.output,replacements,candidate);self.assertEqual(again.identity,saved.identity);self.assertEqual(admission.ref(runner.output/'reload.json'),before);integrity.check_source(source,runner.source_receipt,full=True)
            finally:engine._release(runtime,scorer)

if __name__=='__main__':unittest.main()
