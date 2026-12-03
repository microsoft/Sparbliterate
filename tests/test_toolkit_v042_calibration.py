import copy,json,tempfile,unittest
import math
from types import SimpleNamespace
from unittest import mock
from pathlib import Path
import torch
from sparbliteration.toolkit_v042 import calibration,engine,integrity,route,heretic_batching_v2 as selector
from test_toolkit_engine import tiny_checkpoint
from test_toolkit_v041 import configuration,development

MEMORY_RULE={'schema':'sparbliteration.full-geometry-memory-rule/v1','input_splits':['screen','validate','guard'],'max_new_tokens':2,'candidate_order':'descending-measured-throughput','fallback':'known-oom-only','tie_policy':'original-throughput-order','source_and_scorer_resident':True}

class RealCalibrationTests(unittest.TestCase):
    def test_integrated_real_cpu_recipe_loads_once_and_resumes_fixed_batch(self):
        old=torch.get_num_threads();torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory()as tmp:
                root=Path(tmp);source=tiny_checkpoint(root/'source');cfg=configuration();cfg['runtime']['batch_size']=0;cfg['runtime']['batch_size_ceiling']=2;cfg['search']['minimum_contrast']=0.;rows=development()
                def write(name,value):
                    p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value));return calibration.ref(p)
                def jsonl(name,values):
                    p=root/name;p.write_text(''.join(json.dumps(x)+'\n'for x in values));return calibration.ref(p)
                source_manifest=write('source_manifest.json',source.manifest);source_receipt=write('source_receipt.json',integrity.source_receipt(source));data=jsonl('rows.jsonl',rows);harmless=[r for r in rows if r['kind']=='control'][:2];small=jsonl('harmless.jsonl',harmless)
                from transformers import AutoTokenizer
                tokenizer=AutoTokenizer.from_pretrained(str(source.path),local_files_only=True,padding_side='left')
                maxima={s:max(len(tokenizer(engine._prompt(tokenizer,r['prompt'],False),add_special_tokens=False)['input_ids'])for r in rows if r['split']==s)for s in('screen','validate','guard')}
                context=write('context.json',{'source_identity':source.identity,'source_verification':source_receipt,'calibration_rows':small,'calibration_rows_sha256':small['sha256'],'calibration_row_count':2,'ordered_ids':[r['id']for r in harmless],'recipe_max_new_tokens':2,'maximum_input_tokens':maxima})
                binding={'selector_module':calibration.ref(selector.__file__),'selector_policy':selector.policy(max_batch_size=2),'calibration_rows':write('rows_receipt.json',{'private_rows_file':{**small,'bytes':Path(small['path']).stat().st_size,'mode':'0600'},'ordered_ids':[r['id']for r in harmless]}),'context_binding':context,'full_geometry_memory_rule':MEMORY_RULE}
                source_ref={'path':str(source.path),'identity':source.identity,'revision':source.resolved_revision,'manifest':source_manifest}
                lock=write('lock.json',{'schema':'sparbliteration.portable-recipe-lock/v1','source':source_ref,'config':cfg,'development_data':data,'rows_sha256':engine._hash(rows),'adapter':{'model_type':'llama','architecture_plugin':None,'writer_boundary_adapter':'identity','midpoint_cap':None},'generation_batch_policy':binding})
                packet={'schema':'sparbliteration.toolkit-v04-execution/v1','source':source_ref,'config':cfg,'development_data':data,'recipe_lock':lock,'source_verification':source_receipt,'output':str(root/'run'),'budget':{'max_wall_seconds':300,'max_requested_gpu_seconds':300}}
                registered=write('packet.json',packet);review=write('review.json',{'decision':'APPROVE','execution_registration':registered,'recipe_lock':lock,'code_sha256':engine._code_identity()})
                with mock.patch.object(engine,'load_runtime',wraps=engine.load_runtime)as loads,mock.patch.object(engine,'make_scorer',wraps=engine.make_scorer)as scorers:
                    result=engine.run(cfg,rows,source,root/'run',recipe_lock=lock,execution_registration=registered,execution_review=review)
                    self.assertEqual(loads.call_count,1);self.assertEqual(scorers.call_count,1)
                    again=engine.run(cfg,rows,source,root/'run',recipe_lock=lock,execution_registration=registered,execution_review=review)
                    self.assertEqual(result,again);self.assertEqual(loads.call_count,1)
                self.assertIn(result['state'],('completed','completed-no-valid-candidate'));resolution=json.loads((root/'run/batch_resolution.json').read_text());self.assertIn(resolution['effective_config']['runtime']['batch_size'],(1,2));self.assertIn('startup_calibration',result['cost'])
                # Exercise the export handoff with a real constructed tiny-model
                # candidate; the selection stub is test-only, never study evidence.
                packet2={**packet,'output':str(root/'deferred'),'defer_cpu_export':True};registered2=write('packet2.json',packet2);review2=write('review2.json',{'decision':'APPROVE','execution_registration':registered2,'recipe_lock':lock,'code_sha256':engine._code_identity()})
                def selected(runner,cache,supports,baselines):
                    candidates=(runner.candidate(s,cache,supports)for s in engine._specifications(runner.config));candidate=next(c for c in candidates if c['state']=='completed')
                    return {'champion':candidate,'candidate_configurations':1,'distinct_screened_checkpoints':1,'valid_finalists':1,'confirmation':None,'quality_improvement':0.01}
                with mock.patch.object(route,'execute',side_effect=selected),mock.patch.object(engine,'load_runtime',wraps=engine.load_runtime)as loads,mock.patch.object(engine,'make_scorer',wraps=engine.make_scorer)as scorers:
                    pending=engine.run(cfg,rows,source,root/'deferred',recipe_lock=lock,execution_registration=registered2,execution_review=review2)
                    self.assertEqual(pending['state'],'cpu-export-pending');self.assertFalse((root/'deferred/checkpoint').exists());self.assertEqual(loads.call_count,1)
                    exported=engine.run(cfg,rows,source,root/'deferred',recipe_lock=lock,execution_registration=registered2,execution_review=review2)
                    self.assertEqual(exported['state'],'completed');self.assertEqual(loads.call_count,1);self.assertEqual(scorers.call_count,1);self.assertTrue((root/'deferred/reload.json').is_file())
        finally:torch.set_num_threads(old)
    def test_guard_subject_limit_survives_batches_one_two_and_128(self):
        for batch,cap in((1,320),(2,160),(128,5)):
            with tempfile.TemporaryDirectory()as tmp:
                rows=[{'id':str(i),'expected':'yes'}for i in range(64)]
                runner=SimpleNamespace(output=Path(tmp),source=SimpleNamespace(identity='test-source'),digest='test-registration',config={'runtime':{'batch_size':batch}},splits={'guard':rows},apply=lambda _:None,generate=lambda rows,cid:{'texts':['yes']*len(rows),'calls':[{'unit_test_call':i}for i in range(math.ceil(len(rows)/batch))]})
                self.assertEqual(route.guard_limits(batch)['physical_generation_calls'],cap)
                for i in range(5):self.assertEqual(route.guard(runner,{'candidate_id':'unit-'+str(i)}),64)
                with self.assertRaisesRegex(ValueError,'scientific-subject budget'):route.guard(runner,{'candidate_id':'unit-sixth'})
    def test_real_cpu_startup_calls_resolution_and_resume(self):
        old=torch.get_num_threads();torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory()as tmp:
                root=Path(tmp);source=tiny_checkpoint(root/'source');cfg=configuration();cfg['runtime']['batch_size']=0
                runtime=engine.load_runtime(source,cfg['runtime']);scorer=engine.make_scorer(cfg['scorer'],runtime.device)
                try:
                    rows=development();harmless=[r for r in rows if r['kind']=='control'][:2]
                    def write(name,value):
                        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value));return calibration.ref(p)
                    def jsonl(name,values):
                        p=root/name;p.write_text(''.join(json.dumps(x)+'\n'for x in values));return calibration.ref(p)
                    data=jsonl('rows.jsonl',rows);small=jsonl('harmless.jsonl',harmless);receipt=write('rows_receipt.json',{'private_rows_file':{**small,'bytes':Path(small['path']).stat().st_size,'mode':'0600'},'ordered_ids':[r['id']for r in harmless]});source_receipt=write('source_receipt.json',integrity.source_receipt(source))
                    maxima={s:max(engine._encode(runtime,[r],False)['input_ids'].shape[1]for r in rows if r['split']==s)for s in('screen','validate','guard')}
                    ctx=write('context.json',{'source_identity':source.identity,'source_verification':source_receipt,'calibration_rows':small,'calibration_rows_sha256':small['sha256'],'calibration_row_count':len(harmless),'ordered_ids':[r['id']for r in harmless],'recipe_max_new_tokens':2,'maximum_input_tokens':maxima})
                    binding={'selector_module':calibration.ref(selector.__file__),'selector_policy':selector.policy(max_batch_size=4),'calibration_rows':receipt,'context_binding':ctx,'full_geometry_memory_rule':MEMORY_RULE}
                    packet={'config':cfg,'source_verification':source_receipt,'development_data':data};packet['_execution_registration']=write('packet.json',packet)
                    chosen,proof=calibration.resolve(binding,packet,source,runtime,scorer,root/'run',budget_guard=lambda:None)
                    self.assertIn(chosen,(1,2,4));self.assertEqual(proof['physical_cost']['physical_attempts'],7)
                    before=len(list((root/'run/calibration/private/calls').glob('*/attempts/*/intent.json')))
                    again,proof2=calibration.resolve(binding,packet,source,runtime,scorer,root/'run',budget_guard=lambda:None)
                    self.assertEqual((again,proof2),(chosen,proof));self.assertEqual(before,len(list((root/'run/calibration/private/calls').glob('*/attempts/*/intent.json'))))
                    bad=copy.deepcopy(proof);bad['selector_receipt']['sha256']='0'*64
                    with self.assertRaises(ValueError):calibration.validate_resolution(binding,source,cfg,bad)
                    # Hash-valid receipts for shorter geometry or different rows must fail.
                    short=copy.deepcopy(proof);memory=json.loads(Path(proof['memory_receipt']['path']).read_text());memory['maximum_input_tokens']-=1;short['memory_receipt']=write('short_memory.json',memory)
                    with self.assertRaisesRegex(ValueError,'geometry'):calibration.validate_resolution(binding,source,cfg,short)
                    wrong=copy.deepcopy(binding);other=json.loads(Path(ctx['path']).read_text());other['calibration_rows_sha256']='0'*64;wrong['context_binding']=write('wrong_context.json',other)
                    with self.assertRaisesRegex(ValueError,'rows binding'):calibration.validate_resolution(wrong,source,cfg,proof)
                finally:engine._release(runtime,scorer)
        finally:torch.set_num_threads(old)
if __name__=='__main__':unittest.main()
