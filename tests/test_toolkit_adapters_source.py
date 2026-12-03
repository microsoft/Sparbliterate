import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from sparbliteration.toolkit.adapters import (AdapterSpec, bind_runtime, inspect_source,
    load_runtime, register_adapter, source_writer_schema, supported_adapters,
    validate_loaded_state)
from sparbliteration.toolkit.source import (resolve_source, sha256_file,
    changed_stored_values, source_manifest)


def write_json(p, v):
    p.write_text(json.dumps(v, sort_keys=True) + '\n')


def checkpoint(root, *, sharded=True, tied=False):
    root.mkdir()
    write_json(root/'config.json', {'model_type':'qwen3','architectures':['Qwen3ForCausalLM'],
        'num_hidden_layers':1,'hidden_size':4,'intermediate_size':6,'tie_word_embeddings':tied})
    (root/'tokenizer_config.json').write_text('{"tokenizer_class":"Qwen2Tokenizer"}\n')
    a=torch.arange(24,dtype=torch.float32).reshape(4,6)
    b=torch.arange(16,dtype=torch.float32).reshape(4,4)
    weights={'model.layers.0.mlp.down_proj.weight':a,'model.layers.0.self_attn.o_proj.weight':b,
             'model.embed_tokens.weight':torch.ones(8,4),'lm_head.weight':torch.ones(8,4)}
    if sharded:
        left={k:v for k,v in weights.items() if 'layers' in k}
        right={k:v for k,v in weights.items() if 'layers' not in k}
        save_file(left,str(root/'model-00001-of-00002.safetensors'),metadata={'format':'pt','custom':'preserve'})
        save_file(right,str(root/'model-00002-of-00002.safetensors'),metadata={'format':'pt'})
        write_json(root/'model.safetensors.index.json', {'metadata':{'total_size':sum(x.numel()*x.element_size() for x in weights.values())},'weight_map':{k:'model-00001-of-00002.safetensors' if k in left else 'model-00002-of-00002.safetensors' for k in weights}})
    else:save_file(weights,str(root/'model.safetensors'),metadata={'format':'pt'})
    # This simulates source-only auxiliary state, not a loaded runtime writer.
    save_file({'mtp.auxiliary.weight':torch.arange(3,dtype=torch.bfloat16)},str(root/'mtp.safetensors'))
    return weights


class SourceTests(unittest.TestCase):
    def test_export_preserves_full_sharded_source(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);weights=checkpoint(root/'source');s=resolve_source(root/'source')
            before_files={p.relative_to(s.path).as_posix():sha256_file(p) for p in s.path.iterdir() if p.is_file()}
            self.assertEqual(s.stored_values,sum(t.numel() for t in weights.values())+3)
            replacement=s.tensor('model.layers.0.mlp.down_proj.weight').clone();replacement[:,2]*=-1
            audit=s.export_checkpoint(root/'output',{'model.layers.0.mlp.down_proj.weight':replacement})
            self.assertEqual(audit['changed_values'],4)
            self.assertEqual(audit['changed_tensors'],1)
            after=resolve_source(root/'output')
            self.assertEqual(after.tensor_index,s.tensor_index)
            for name in s.tensor_index:
                expected=replacement if name=='model.layers.0.mlp.down_proj.weight' else s.tensor(name)
                self.assertEqual(changed_stored_values(expected,after.tensor(name)),0)
            for name,h in before_files.items():
                if name!='model-00001-of-00002.safetensors':self.assertEqual(sha256_file(root/'output'/name),h)
            self.assertEqual({p.relative_to(s.path).as_posix():sha256_file(p) for p in s.path.iterdir() if p.is_file()},before_files)
            self.assertTrue((root/'output'/'sparbliteration_export.json').exists())

    def test_index_mismatch_and_source_mutation_fail(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);checkpoint(root/'source');s=resolve_source(root/'source')
            (s.path/'new_asset.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'inventory changed'):s.authenticate()
            (s.path/'new_asset.json').unlink()
            p=s.path/'model.safetensors.index.json';x=json.loads(p.read_text());x['weight_map'].pop(next(iter(x['weight_map'])));write_json(p,x)
            with self.assertRaisesRegex(ValueError,'does not exactly'):source_manifest(s.path)

    def test_tied_aliases_and_destination_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);checkpoint(root/'source',sharded=False,tied=True);s=resolve_source(root/'source')
            x=s.tensor('model.embed_tokens.weight')*2
            with self.assertRaisesRegex(ValueError,'tied'):s.export_checkpoint(root/'bad',{'model.embed_tokens.weight':x})
            with self.assertRaisesRegex(ValueError,'separate'):s.export_checkpoint(s.path/'bad',{'model.embed_tokens.weight':x,'lm_head.weight':x})
            audit=s.export_checkpoint(root/'good',{'model.embed_tokens.weight':x,'lm_head.weight':x})
            self.assertEqual(audit['changed_values'],64)
            with self.assertRaises(FileExistsError):s.export_checkpoint(root/'good',{'model.embed_tokens.weight':x,'lm_head.weight':x})

    def test_known_source_provenance_is_not_stale(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);checkpoint(root/'source',sharded=False)
            files={p.name:{'bytes':p.stat().st_size,'sha256':sha256_file(p)} for p in (root/'source').iterdir() if p.is_file()}
            write_json(root/'source'/'MANIFEST.json',files);(root/'source'/'FROZEN').write_text('immutable original\n')
            s=resolve_source(root/'source');x=s.tensor('model.layers.0.self_attn.o_proj.weight')+1
            audit=s.export_checkpoint(root/'output',{'model.layers.0.self_attn.o_proj.weight':x})
            self.assertTrue(audit['source_control_records_archived'])
            m=json.loads((root/'output'/'MANIFEST.json').read_text())
            self.assertEqual(m['model.safetensors']['sha256'],sha256_file(root/'output'/'model.safetensors'))
            archived=root/'output'/'.sparbliteration'/'source_provenance'/(s.identity+'.MANIFEST.json')
            self.assertEqual(sha256_file(archived),sha256_file(root/'source'/'MANIFEST.json'))

    def test_changed_source_shard_is_reauthenticated(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);checkpoint(root/'source',sharded=False);s=resolve_source(root/'source')
            name='model.layers.0.self_attn.o_proj.weight';replacement=s.tensor(name)+1
            class MutatingReplacements(dict):
                def items(self):
                    values=load_file(str(s.path/'model.safetensors'))
                    values['model.embed_tokens.weight']=values['model.embed_tokens.weight']+1
                    save_file(values,str(s.path/'model.safetensors'),metadata={'format':'pt'})
                    return super().items()
            with self.assertRaisesRegex(ValueError,'source shard changed'):
                s.export_checkpoint(root/'output',MutatingReplacements({name:replacement}))
            self.assertFalse((root/'output').exists())


class AdapterTests(unittest.TestCase):
    def test_config_only_remote_inspection(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json';write_json(p,{'model_type':'qwen3','hidden_size':32,'num_hidden_layers':2})
            with patch('huggingface_hub.hf_hub_download',return_value=str(p)) as f:
                x=inspect_source('owner/model',revision='f'*40,local_files_only=True)
            self.assertEqual(x['hidden_size'],32);f.assert_called_once_with('owner/model','config.json',revision='f'*40,local_files_only=True,cache_dir=None)

    def test_unsupported_quantized_and_moe_configs(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json'
            for extra,word in [({'model_type':'unknown'},'unsupported'),({'quantization_config':{}},'quantized'),({'num_experts':8},'mixture')]:
                config={'model_type':'qwen3','hidden_size':32,'num_hidden_layers':2};config.update(extra);write_json(p,config)
                with self.assertRaisesRegex(ValueError,word):inspect_source(p)

    def test_unsupported_remote_is_rejected_before_weight_download(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json';write_json(p,{'model_type':'unknown','hidden_size':32,'num_hidden_layers':2})
            with patch('huggingface_hub.hf_hub_download',return_value=str(p)), patch('huggingface_hub.snapshot_download') as download:
                with self.assertRaisesRegex(ValueError,'unsupported'):resolve_source('owner/model')
            download.assert_not_called()

    def test_runtime_dtype_and_loading_integrity(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        with tempfile.TemporaryDirectory() as d:
            config=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                               num_attention_heads=2,num_key_value_heads=2,head_dim=8)
            model=Qwen3ForCausalLM(config).eval();model.save_pretrained(d,safe_serialization=True)
            s=resolve_source(d)
            self.assertEqual({x['dtype'] for x in source_writer_schema(s).values()},{'torch.float32'})
            with self.assertRaisesRegex(ValueError,'would change source'):
                load_runtime(s,{'device':'cpu','dtype':'bfloat16'})
            tok=SimpleNamespace(pad_token_id=0,eos_token_id=1)
            with patch('transformers.AutoTokenizer.from_pretrained',return_value=tok):
                runtime=load_runtime(s,{'device':'cpu','dtype':'auto'})
            self.assertEqual(runtime.load_audit['residual_writers_value_checked'],2)
            with self.assertRaisesRegex(ValueError,'missing or unexpected'):
                validate_loaded_state(model,s,loading_info={'missing_keys':['model.norm.weight']})
            with torch.no_grad():model.model.layers[0].mlp.down_proj.weight[0,0]+=1
            with self.assertRaisesRegex(ValueError,'values differ'):bind_runtime(model,None,s)
            # An intact runtime cannot silently supply a nonwriter omitted from source.
            weights=load_file(str(Path(d)/'model.safetensors'));weights.pop('model.norm.weight')
            save_file(weights,str(Path(d)/'model.safetensors'),metadata={'format':'pt'})
            missing=resolve_source(d)
            with self.assertRaisesRegex(ValueError,'no exact source'):bind_runtime(model,None,missing)

    def test_real_dense_transformers_layouts(self):
        from transformers import (LlamaConfig,LlamaForCausalLM,MistralConfig,MistralForCausalLM,
                                  Qwen2Config,Qwen2ForCausalLM,Qwen3Config,Qwen3ForCausalLM)
        families=[(LlamaConfig,LlamaForCausalLM),(MistralConfig,MistralForCausalLM),
                  (Qwen2Config,Qwen2ForCausalLM),(Qwen3Config,Qwen3ForCausalLM)]
        for conf,cls in families:
            with self.subTest(family=cls.__name__),tempfile.TemporaryDirectory() as d:
                config=conf(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
                            num_attention_heads=2,num_key_value_heads=2,head_dim=8)
                model=cls(config).eval();model.save_pretrained(d,safe_serialization=True)
                s=resolve_source(d);r=bind_runtime(model,None,s)
                self.assertEqual(len(r.writers),4);self.assertEqual(r.hidden_size,16)
                self.assertEqual({v['kind'] for v in r.metadata.values()},{'mlp','attention'})
                self.assertTrue(set(r.writers)<=set(s.tensor_index))
                with torch.no_grad():self.assertEqual(model(torch.tensor([[1,2]])).logits.shape,(1,2,32))


if __name__=='__main__':unittest.main()
