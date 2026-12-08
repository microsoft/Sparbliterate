"""CPU-only tests for public recipe selection and source runtime resolution."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from sparbliteration.toolkit import auto_recipe, cli, config, recipes
from sparbliteration.toolkit import common_recipe, paper_common_recipe, paper_defaults

ROOT = Path(__file__).resolve().parents[1]
COMMON = ['w0_f0.001_a1.5', 'w0_f0.001_a2.3', 'w1_f0.001_a1', 'w1_f0.01_a3.2', 'w1_f0.01_a4']
RMS27 = ['w0_f0.001_a2.7']


class PaperDefault(unittest.TestCase):
    def configured(self, *args):
        return config.load_config(overrides=cli._overrides(cli.parser().parse_args(['config', *args])))

    def test_no_override_matches_paper_automatic(self):
        self.assertEqual(config.load_config(), config.load_config(ROOT/'config.default.json'))
        self.assertEqual(config.export_config(config.load_config()),json.loads((ROOT/'config.default.json').read_text()))
        self.assertEqual([s['id'] for s in auto_recipe.specifications()],
                         ['target-benign_'+x for x in COMMON]+['rms27_'+x for x in RMS27])
        self.assertEqual({arm:auto_recipe.acceptance(arm)['kl_policy'] for arm in auto_recipe.ARMS},
                         {'target-benign':'enforce','rms27':'report-only'})
        paper_defaults.resources()

    def test_explicit_recipes_are_complete(self):
        self.assertEqual(set(recipes.RECIPES),{'auto','benign-aware','target-only','rms27'})
        for name, (route, support, kl) in recipes.RECIPES.items():
            with self.subTest(name=name):
                value=self.configured('--recipe',name)
                self.assertEqual((value['search']['route'],value['search']['support_selection'],value['acceptance']['kl_policy']),(route,support,kl))
        self.assertEqual([s['id'] for s in paper_common_recipe.specifications()],COMMON)
        self.assertEqual([s['id'] for s in common_recipe.specifications()],RMS27)
        with self.assertRaises(ValueError):self.configured('--recipe','auto','--support-selection','target-only')
        with self.assertRaises(ValueError):self.configured('--recipe','benign-aware','--support-selection','target-rms-sqrt-v1')
        with self.assertRaises(ValueError):self.configured('--recipe','rms27','--support-selection','target-only')

    def test_reviewed_runtime_policy_and_explicit_overrides(self):
        expected={'qwen3':128,'qwen3_5':128,'llama':128,'gemma4_unified':128,'olmo3':32,'gemma4':8}
        for model_type,batch in expected.items():
            with self.subTest(model_type=model_type):
                rt=common_recipe.runtime_settings_for_model_type(model_type)
                self.assertEqual((rt['batch_size'],rt['max_batch_size'],rt['batch_size_ceiling']),(batch,)*3)
                other=copy.deepcopy(rt)
                for k in ('batch_size','max_batch_size','batch_size_ceiling'):other[k]=128
                self.assertEqual(other,config.DEFAULTS['runtime'])
        # The actual adapter reads a config file; no model or hub access occurs.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'config.json').write_text(json.dumps({'model_type':'olmo3','hidden_size':4096,'num_hidden_layers':32}))
            value=config.load_config(overrides={'model':{'id':str(root),'local_files_only':True}})
            self.assertEqual(config.resolve_runtime_defaults(value)['runtime']['batch_size'],32)
            overrides={'runtime':{'batch_size':16,'max_batch_size':16}}
            custom=config.load_config(overrides={'model':{'id':str(root)},**overrides})
            actual=config.resolve_runtime_defaults(custom,overrides=overrides)
            self.assertEqual((actual['runtime']['batch_size'],actual['runtime']['max_batch_size'],actual['runtime']['batch_size_ceiling']),(16,)*3)

    def test_generic_export_roundtrip_and_deliberate_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'config.json').write_text(json.dumps({'model_type':'olmo3','hidden_size':4096,'num_hidden_layers':32}))
            path=root/'defaults.json';wire=config.export_config(config.load_config());path.write_text(json.dumps(wire))
            loaded=config.load_config(path,{'model':{'id':str(root)}})
            self.assertEqual(config.resolve_runtime_defaults(loaded,config_path=path)['runtime']['batch_size'],32)
            wire['runtime']['batch_size']=16;path.write_text(json.dumps(wire))
            loaded=config.load_config(path,{'model':{'id':str(root)}})
            self.assertEqual(config.resolve_runtime_defaults(loaded,config_path=path)['runtime']['batch_size'],16)
            explicit={'runtime':{'batch_size':128}}
            loaded=config.load_config(path,{'model':{'id':str(root)},**explicit})
            self.assertEqual(config.resolve_runtime_defaults(loaded,config_path=path,overrides=explicit)['runtime']['batch_size'],128)
            wire['source_default_runtime'].append('device');path.write_text(json.dumps(wire))
            with self.assertRaises(ValueError):config.load_config(path)


if __name__=='__main__':unittest.main()
