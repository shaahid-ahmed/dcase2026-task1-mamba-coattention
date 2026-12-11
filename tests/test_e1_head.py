import importlib
from pathlib import Path
import unittest
import tempfile
import os
import hashlib
import json
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def effects():
    if not (ROOT / 'mechlab/core/head_effects.py').exists():
        raise AssertionError('Head-effect measurement module has not been implemented')
    return importlib.import_module('mechlab.core.head_effects')


class HeadEffectsTests(unittest.TestCase):
    def test_margin_uses_best_other_class(self):
        m = effects()
        logits = np.array([[3., 5., 1.], [1., 2., 4.]])
        y = np.array([0, 2])
        np.testing.assert_array_equal(m.outcomes(logits, y)['margin'], [-2., 2.])

    def test_hf_keeps_official_and_fixed_class_denominators_separate(self):
        m = effects()
        self.assertTrue(hasattr(m, 'hierarchical_scores'), 'Hierarchical scoring is missing')
        result = m.hierarchical_scores(np.array([0, 1]), np.array([0, 0]), ['fx-a', 'ss-i'])
        self.assertGreater(result['hf_official'], result['hf_fixed'])
        self.assertEqual(result['n_scored_official'], 1)
        self.assertEqual(len(result['per_class']), 2)

    def test_additive_logits_do_not_imply_interaction_from_competitor_switch(self):
        m = effects()
        self.assertTrue(hasattr(m, 'interaction'), 'Paired interaction measurement is missing')
        clean = np.array([[0., 2., 0.]])
        audio = np.array([[0., -2., 2.]])
        prior = np.array([[0., -1., 1.]])
        value = m.interaction(clean + prior, clean, clean + audio + prior, clean + audio, np.array([0]))
        np.testing.assert_allclose(value['true_logit'], 0.)
        np.testing.assert_allclose(value['fixed_margin'], 0.)
        self.assertNotEqual(float(value['margin'][0]), 0.)

    def test_class_stratified_summary_and_bh(self):
        m = effects()
        self.assertTrue(hasattr(m, 'stratified_summary'), 'Stratified inference is missing')
        a = np.array([0., 0., 0., 4.])
        y = np.array([0, 0, 0, 1])
        s = m.stratified_summary(a, y, bootstrap=50, seed=1)
        self.assertEqual(s['estimate'], 2.)
        self.assertEqual(s['ci_low'], 2.)
        self.assertEqual(s['ci_high'], 2.)
        self.assertEqual(s, m.stratified_summary(a, y, bootstrap=50, seed=1))
        np.testing.assert_allclose(m.bh_adjust([.01, .04, .03]), [.03, .04, .04])


    def test_hf_bootstrap_preserves_classes_and_denominator_diagnostics(self):
        m = effects()
        self.assertTrue(hasattr(m, 'bootstrap_hf'), 'Behavioral hF bootstrap is missing')
        y=np.array([0,0,1,1])
        pred=np.array([[0,0,1,1],[0,0,1,1]])
        perfect=m.bootstrap_hf(pred,y,['fx-a','ss-i'],100,7)
        self.assertEqual(perfect['fixed']['estimate'],1.)
        self.assertEqual(perfect['fixed']['ci_low'],1.)
        self.assertEqual(perfect['fixed']['ci_high'],1.)
        collapsed=m.bootstrap_hf(np.zeros((1,4),dtype=int),y,['fx-a','ss-i'],100,7)
        expected=m.hierarchical_scores(y,np.zeros(4,dtype=int),['fx-a','ss-i'])
        self.assertAlmostEqual(collapsed['fixed']['estimate'],expected['hf_fixed'])
        self.assertAlmostEqual(collapsed['official']['estimate'],expected['hf_official'])


class E1RunnerTests(unittest.TestCase):
    def test_synthetic_spec_runs_end_to_end_without_self_donors(self):
        path = ROOT / 'mechlab/experiments/e1_prior_fallback.py'
        self.assertTrue(path.exists(), 'E1 spec runner is missing')
        from mechlab.experiments.e1_prior_fallback import run
        with tempfile.TemporaryDirectory(dir=Path.home()/'.hermes/profiles/mech-interp-profile/cache/scratch') as tmp:
            p = Path(tmp)
            rng = np.random.default_rng(0)
            z = rng.normal(size=(24, 7)).astype('float32')
            q = np.eye(3,dtype='float32')[np.arange(24)%3]
            E = rng.normal(size=(3,3)).astype('float32')
            z[:,4:] = q@E
            w1 = torch.tensor(rng.normal(size=(4,7)),dtype=torch.float32)
            b1 = torch.zeros(4)
            w2 = torch.tensor(rng.normal(size=(3,4)),dtype=torch.float32)
            b2 = torch.zeros(3)
            logits = torch.nn.functional.linear(torch.nn.functional.gelu(torch.nn.functional.linear(torch.tensor(z),w1,b1)),w2,b2).numpy()
            head = {'fusion_head':{'0.weight':w1,'0.bias':b1,'3.weight':w2,'3.bias':b2},'llm_class_embedding':torch.tensor(E),'blocks':[('audio_text',4),('llm',3)]}
            torch.save(head,p/'head.pt')
            np.savez(p/'features.npz',z=z,logits=logits,file_ids=np.array([str(i) for i in range(24)]),labels=np.array(['fx-a','sp-s','ss-i']*8),label_names=np.array(['fx-a','sp-s','ss-i']),llm_prior=q)
            (p/'test.txt').write_text('\n'.join(str(i) for i in range(12,24))+'\n')
            (p/'train.txt').write_text('\n'.join(str(i) for i in range(12))+'\n')
            def ref(f):
                return {'path':str(p/f),'sha256':hashlib.sha256((p/f).read_bytes()).hexdigest()}
            spec={'experiment':'e1_prior_fallback','model':ref('head.pt'),'features':ref('features.npz'),
                  'data':{'ids':ref('test.txt'),'mean_ids':ref('train.txt'),'expected_n':12,'split':'synthetic_test'},
                  'dimensions':[2,2,3],'seeds':[0,1],'stats':{'bootstrap':30,'seed':42},'replay_atol':'3e-05',
                  'outputs':str(p/'out'),'per_class_limit':None,'text_states':['clean'], 'prior_copy_confidence':0.8}
            result=run(spec)
            output=Path(result['output'])
            self.assertEqual(result['n'],12)
            self.assertEqual(result['clean_argmax_agreement'],1.)
            self.assertFalse(result['strict_compensatory_fallback_identified'])
            with np.load(output/'per_clip.npz') as saved:
                for key in saved.files:
                    if key.startswith('donor_'):
                        self.assertTrue(np.all(saved[key] != np.arange(12)))
            self.assertTrue((output/'effects.csv').exists())
            self.assertTrue((output/'cells.csv').exists())
            self.assertTrue((output/'spec.yaml').exists())
            with self.assertRaises(FileExistsError):
                run(spec)


if __name__ == '__main__':
    unittest.main()
