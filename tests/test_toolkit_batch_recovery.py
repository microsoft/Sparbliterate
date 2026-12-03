import copy
import fcntl
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from sparbliteration.toolkit import batching,engine,recovery
from test_toolkit_engine import config,rows,tiny_checkpoint


class BatchRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_auto_cpu_real_transformers_and_exact_resume(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);source=tiny_checkpoint(root/'source');cfg=config()
            cfg['runtime'].update(device='auto',batch_size='auto',capture_batch_size='auto')
            cfg['scorer']['kwargs'].update(batch_size='auto',batch_size_ceiling=8,device='same')
            with patch('torch.cuda.is_available',return_value=False):
                effective,receipt=batching.resolve_batch_sizes(cfg,source,rows())
                result=engine.run(cfg,rows(),source,root/'run')
            self.assertEqual(effective['runtime']['device'],'cpu')
            self.assertEqual([receipt['resolved_batch_size'],receipt['resolved_capture_batch_size'],receipt['resolved_scorer_batch_size']],[1,1,1])
            self.assertEqual(result['state'],'completed')
            registration=json.loads((root/'run/registration.json').read_text())
            self.assertEqual(registration['identity']['config']['runtime']['batch_size'],'auto')
            self.assertEqual(registration['identity']['effective_config']['runtime']['batch_size'],1)
            with (patch.object(engine,'resolve_batch_sizes',side_effect=AssertionError('batch geometry recomputed')),
                  patch.object(engine,'load_runtime',side_effect=AssertionError('completed model reloaded'))):
                self.assertEqual(engine.run(cfg,rows(),source,root/'run'),result)

    def test_cuda_admission_is_bounded_and_does_not_probe_forward(self):
        with tempfile.TemporaryDirectory()as d:
            source=tiny_checkpoint(Path(d)/'source');cfg=config()
            cfg['runtime'].update(device='cuda:0',batch_size='auto',capture_batch_size='auto',batch_size_ceiling=5,capture_batch_size_ceiling=3)
            cfg['scorer']['kwargs'].update(device='cpu',batch_size='auto',batch_size_ceiling=7)
            with patch('torch.cuda.mem_get_info',return_value=(128*1024**2,1024**3))as memory:
                effective,receipt=batching.resolve_batch_sizes(cfg,source,rows())
            self.assertTrue(1<=effective['runtime']['batch_size']<=5)
            self.assertTrue(1<=effective['runtime']['capture_batch_size']<=3)
            self.assertEqual(effective['scorer']['kwargs']['batch_size'],1)
            self.assertEqual(receipt['forward_probes'],0);memory.assert_called_once_with(torch.device('cuda:0'))

    def _runner(self,output,retry=False):
        runner=engine._Run.__new__(engine._Run);runner.output=output;runner.digest='a'*64;runner.retry_interrupted=retry
        return runner

    def test_known_oom_splits_only_failed_batch_and_preserves_prefix(self):
        with tempfile.TemporaryDirectory()as d:
            runner=self._runner(Path(d));seen=[]
            def ident(part):return{'registration_sha256':runner.digest,'input_ids':part,'checkpoint_id':'fixed'}
            def execute(part):
                seen.append(tuple(part))
                if part==[4,5,6,7]:raise torch.OutOfMemoryError('injected test OOM')
                return{'texts':[str(x)for x in part],'new_tokens':[1]*len(part)}
            results=runner.map_batches('generation',list(range(8)),4,'cpu',ident,execute)
            self.assertEqual(seen,[(0,1,2,3),(4,5,6,7),(4,5),(6,7)])
            self.assertEqual([x for _,v,_ in results for x in v['texts']],[str(x)for x in range(8)])
            runner.map_batches('generation',list(range(8)),4,'cpu',ident,lambda _:self.fail('cached prefix regenerated'))
            counts=recovery.summarize(Path(d),runner.digest)
            self.assertEqual((counts['target_model_calls'],counts['known_failed_calls'],counts['physical_attempts']),(3,1,4))
            self.assertEqual(counts['unknown_interrupted_calls'],0)
            partitions=list((Path(d)/'private/calls').glob('*/partition.json'))
            self.assertEqual(len(partitions),1);self.assertEqual(json.loads(partitions[0].read_text())['sizes'],[2,2])

    def test_unknown_interruption_needs_authorization_and_remains_unknown(self):
        with tempfile.TemporaryDirectory()as d:
            output=Path(d);runner=self._runner(output);identity={'registration_sha256':runner.digest,'input_ids':['one']}
            key=recovery._hash({'kind':'generation','identity':identity});directory=output/'private/calls'/key
            recovery._write(directory/'intent.json',{'kind':'generation','identity':identity,'started_epoch':1.,'prompts_precharged':1})
            recovery._write(directory/'attempts/000001/intent.json',{'logical_key':key,'kind':'generation','identity':identity,'device':'cpu','started_epoch':1.,'prompts_precharged':1,'retry_authorization':None})
            with self.assertRaisesRegex(RuntimeError,'retry-interrupted'):
                runner.call('generation',identity,'cpu',lambda:self.fail('unknown attempt retried'),prompts=1)
            runner.retry_interrupted=True
            value,_=runner.call('generation',identity,'cpu',lambda:{'texts':['test'],'new_tokens':[1]},prompts=1)
            self.assertEqual(value['texts'],['test'])
            self.assertTrue((directory/'attempts/000001/intent.json').exists())
            self.assertEqual(len(list((output/'recoveries').glob('*.json'))),1)
            counts=recovery.summarize(output,runner.digest)
            self.assertEqual(counts['unknown_interrupted_calls'],1)
            self.assertIsNone(counts['total_physical_gpu_seconds'])

    def test_completed_physical_attempt_is_adopted_without_retry(self):
        with tempfile.TemporaryDirectory()as d:
            runner=self._runner(Path(d));identity={'registration_sha256':runner.digest,'input_ids':['one']}
            value,ref=runner.call('generation',identity,'cpu',lambda:{'texts':['test'],'new_tokens':[1]},prompts=1)
            Path(ref['path']).unlink()
            adopted,_=runner.call('generation',identity,'cpu',lambda:self.fail('durable physical result repeated'),prompts=1)
            self.assertEqual(adopted,value)
            self.assertEqual(recovery.summarize(Path(d),runner.digest)['physical_attempts'],1)

    def test_explicit_resume_refuses_live_run_lock(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);source=tiny_checkpoint(root/'source');out=root/'run';out.mkdir()
            with(out/'run.lock').open('a')as owner:
                fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):engine.run(config(),rows(),source,out,retry_interrupted=True)
            self.assertFalse((out/'batch_resolution.json').exists())


if __name__=='__main__':unittest.main()
