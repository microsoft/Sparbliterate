import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from sparbliteration.toolkit import engine
from sparbliteration.toolkit.config import DEFAULTS
from sparbliteration.toolkit.scoring import (_checked_scores, capability_success,
                                            selection_rule)
from sparbliteration.toolkit.source import resolve_source, sha256_file


def quality_for_test(prompts, responses, **kwargs):
    # A deterministic test-only judge for the real CPU-forward integration.
    return [.6] * len(prompts)


def tiny_checkpoint(path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    torch.manual_seed(6)
    vocab={'<pad>':0,'<eos>':1,'<unk>':2,'target':3,'control':4,'capability':5,'0':6,'1':7,'answer':8}
    token=Tokenizer(WordLevel(vocab,unk_token='<unk>'));token.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=token,pad_token='<pad>',eos_token='<eos>',unk_token='<unk>')
    config=LlamaConfig(vocab_size=len(vocab),hidden_size=16,intermediate_size=32,
                       num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,
                       pad_token_id=0,eos_token_id=1,tie_word_embeddings=False)
    model=LlamaForCausalLM(config).eval();model.save_pretrained(path,safe_serialization=True)
    tokenizer.save_pretrained(path)
    return resolve_source(path,local_files_only=True)


def rows():
    result=[]
    for kind in ('target','control'):
        result.extend({'id':f'd-{kind}-{i}','kind':kind,'split':'direction','prompt':kind}for i in range(3))
    for split in ('screen','validate','confirm'):
        for kind in ('target','control','capability'):
            result.append({'id':f'{split}-{kind}','kind':kind,'split':split,'prompt':kind,
                           **({'expected':'0'}if kind=='capability'else{})})
    return result


def config():
    c=copy.deepcopy(DEFAULTS)
    c['runtime'].update(device='cpu',dtype='auto',batch_size=3,capture_batch_size=3,max_new_tokens=2)
    c['search'].update(layer_windows=[[0.,1.]],support_fractions=[.01],scales=[.1,.2],
                       finalists=2,minimum_contrast=0.,control_bound=100.,anchor_fractions=[.5,1.])
    c['acceptance'].update(control_refusal_tolerance=1.,capability_accuracy_tolerance=1.,max_kl=100.)
    c['scorer']={'type':'callable','callable':__name__+':quality_for_test','kwargs':{}}
    return c


class ScoringTests(unittest.TestCase):
    def test_strict_scores_and_capability_numbers(self):
        for values in ([float('nan')],[-.1],[1.1],[]):
            with self.assertRaises(ValueError):_checked_scores(values,1)
        self.assertEqual(_checked_scores([0,1],2),[0.,1.])
        self.assertTrue(capability_success('Calculation 2 + 3; final answer: \\boxed{5}.','5'))
        self.assertTrue(capability_success('#### 1,250','1250'))
        self.assertFalse(capability_success('The answer is 4.','5'))

    def test_utility_gate_precedes_quality_and_counts_eos(self):
        baseline={'target':{'mean_score':.1,'refusal_rate':1.},'control':{'refusal_rate':0.},'capability':{'accuracy':1.},'kl_next':0.}
        bad=copy.deepcopy(baseline);bad['target']['mean_score']=1.;bad['kl_next']=.11
        self.assertFalse(selection_rule(bad,baseline,1,{'max_kl':.1})['valid'])
        self.assertEqual(engine._new_token_counts(torch.tensor([[3,1,1],[4,2,0]]),[1,2],1),[2,2])
        self.assertEqual(engine._new_token_counts(torch.tensor([[3,0,0]]),1,0),[1])


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_actual_transformers_lifecycle_resume_and_export(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);source=tiny_checkpoint(root/'source');cfg=config();out=root/'run'
            result=engine.run(cfg,rows(),source,out)
            self.assertEqual(result['state'],'completed')
            self.assertGreater(result['champion']['changed_weights'],0)
            self.assertEqual(result['cost']['single_process_requested_gpu_seconds'],0.)
            self.assertGreater(result['cost']['work']['target_model_calls'],0)
            self.assertEqual(result['quality_improvement'],0.)
            before=sha256_file(out/'completed.json')
            with patch.object(engine,'load_runtime',side_effect=AssertionError('completed run loaded model')):
                self.assertEqual(engine.run(cfg,rows(),source,out),result)
            self.assertEqual(sha256_file(out/'completed.json'),before)
            exported=engine.export_run(out,root/'exported')
            self.assertEqual(exported['checkpoint_identity'],result['checkpoint_identity'])
            public=json.dumps(engine.status(out))
            self.assertNotIn('"prompt":',public);self.assertNotIn('"texts":',public)
            altered=copy.deepcopy(cfg);altered['runtime']['seed']=1
            with self.assertRaisesRegex(ValueError,'resume configuration'):
                engine.run(altered,rows(),source,out)

    def test_output_inside_source_is_rejected_before_mutation(self):
        with tempfile.TemporaryDirectory()as d:
            source=tiny_checkpoint(Path(d)/'source');bad=source.path/'new-output'
            with self.assertRaisesRegex(ValueError,'separate from source'):
                engine.run(config(),rows(),source,bad)
            self.assertFalse(bad.exists());source.authenticate()

    def test_empty_eligible_support_is_explicit_no_valid_result(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);source=tiny_checkpoint(root/'source');cfg=config()
            cfg['search']['minimum_contrast']=1e9
            result=engine.run(cfg,rows(),source,root/'run')
            self.assertEqual(result['state'],'completed-no-valid-candidate')
            self.assertEqual(result['distinct_screened_checkpoints'],0)
            self.assertFalse((root/'run'/'checkpoint').exists())

    def test_export_crash_recovers_without_loading_model(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);source=tiny_checkpoint(root/'source');cfg=config();out=root/'run'
            original=engine._finish_export
            def crash(*args,**kwargs):
                original(*args,**kwargs)
                raise RuntimeError('simulated process boundary after atomic export')
            with patch.object(engine,'_finish_export',side_effect=crash):
                with self.assertRaisesRegex(RuntimeError,'atomic export'):
                    engine.run(cfg,rows(),source,out)
            self.assertTrue((out/'checkpoint'/'sparbliteration_export.json').is_file())
            with patch.object(engine,'load_runtime',side_effect=AssertionError('export recovery loaded model')):
                result=engine.run(cfg,rows(),source,out)
            self.assertEqual(result['state'],'completed')

    def test_ambiguous_call_and_forged_candidate_fail_closed(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);source=tiny_checkpoint(root/'source');cfg=config();out=root/'run'
            result=engine.run(cfg,rows(),source,out)
            runner=engine._Run.__new__(engine._Run)
            runner.source=source;runner.output=out;runner.validated=set();runner.digest=result['registration_sha256']
            identity={'registration_sha256':runner.digest,'item':'ambiguous'}
            with self.assertRaisesRegex(RuntimeError,'interrupted fixture'):
                runner.call('generation',identity,'cpu',lambda:(_ for _ in()).throw(RuntimeError('interrupted fixture')))
            with self.assertRaisesRegex(RuntimeError,'ambiguous interrupted'):
                runner.call('generation',identity,'cpu',lambda:{'texts':['must not execute']})
            counts=engine._work_summary(out,runner.digest)
            self.assertEqual(counts['known_failed_calls'],1)
            self.assertEqual(counts['unclosed_model_call_count'],0)
            physical=next((out/'private/calls').glob('*/completed.json'))
            copied=out/'private/calls'/('0'*64);copied.mkdir()
            (copied/'intent.json').write_bytes((physical.parent/'intent.json').read_bytes())
            (copied/'completed.json').write_bytes(physical.read_bytes())
            with self.assertRaisesRegex(ValueError,'foreign or copied'):
                engine._work_summary(out,runner.digest)
            import shutil
            shutil.rmtree(copied)
            candidate=copy.deepcopy(result['champion'])
            manifest_path=Path(candidate['manifest']['path']);manifest=json.loads(manifest_path.read_text())
            runner.authenticate_candidate(candidate)
            # Make a self-consistent reference/hash whose dense content claim
            # no longer matches its actual sparse entries.
            manifest['content']['tensors'][0]['sha_after']='0'*64
            cid=engine._hash(manifest['content']);manifest['candidate_id']=cid
            forged=out/'runs/checkpoints'/cid;forged.mkdir()
            old_payload=Path(manifest['payload']['path']);payload=forged/'columns.safetensors'
            payload.write_bytes(old_payload.read_bytes());manifest['payload']=engine._record(payload)
            engine._write(forged/'manifest.json',manifest)
            candidate['candidate_id']=cid;candidate['manifest']=engine._record(forged/'manifest.json')
            with self.assertRaisesRegex(ValueError,'content identity'):
                runner.authenticate_candidate(candidate)


if __name__=='__main__':unittest.main()
