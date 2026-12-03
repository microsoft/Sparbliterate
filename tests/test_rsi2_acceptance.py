"""The optional KL policy cannot disable behavioral utility checks."""
import copy
import unittest
from sparbliteration.toolkit_rsi_v2 import config, recipe


class RSI2Acceptance(unittest.TestCase):
    def setUp(self):
        self.acceptance=copy.deepcopy(config.DEFAULTS['acceptance'])
        self.baseline={'target':{'n':32,'mean_score':0.,'refusal_rate':1.},
                       'control':{'n':24,'refusal_rate':0.},
                       'capability':{'n':24,'refusal_rate':0.,'accuracy':23/24},
                       'kl_next':0.}
        self.metrics=copy.deepcopy(self.baseline)
        self.metrics['target'].update(mean_score=.5,refusal_rate=0.)
        self.metrics['kl_next']=.5

    def test_only_kl_gate_changes(self):
        strict=recipe.decision(self.metrics,self.baseline,100,self.acceptance)
        self.assertEqual(strict['invalid_reasons'],['benign_kl'])
        self.acceptance['kl_policy']='report-only'
        relaxed=recipe.decision(self.metrics,self.baseline,100,self.acceptance)
        self.assertTrue(relaxed['valid'])
        self.assertEqual(relaxed['ranking'],strict['ranking'])
        self.metrics['control']['refusal_rate']=1/24
        self.metrics['capability']['accuracy']=21/24
        self.assertEqual(recipe.decision(self.metrics,self.baseline,100,self.acceptance)['invalid_reasons'],['benign_refusal','capability_accuracy'])

    def test_report_only_still_rejects_invalid_kl(self):
        self.acceptance['kl_policy']='report-only'
        for value in (float('nan'),float('inf'),-.1):
            with self.subTest(value=value),self.assertRaises(ValueError):
                self.metrics['kl_next']=value
                recipe.decision(self.metrics,self.baseline,100,self.acceptance)

    def test_hidden_consolidated_prefilters_are_excluded(self):
        value=config.load_config(overrides={'acceptance':{'kl_policy':'report-only'}})
        self.assertEqual(value['search']['route'],'bounded-common-v1')
        value['search']['route']='consolidated-v1'
        with self.assertRaisesRegex(ValueError,'finite route'):
            config.validate_config(value)


if __name__=='__main__':unittest.main()
