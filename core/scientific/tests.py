"""CPU checks of estimator parity and the exact fresh-computation contracts."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import unittest
import numpy as np
from scipy import sparse

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'iclr/paper'))
sys.path.insert(0,str(HERE/'backends'))
from persona_paper import probe_methods as methods

class ScientificContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arrays=np.load(HERE/'fixtures/probe_actual_slices.npz',allow_pickle=False)
        cls.expected=json.loads((HERE/'fixtures/probe_expected.json').read_text())

    def test_real_coordinate_word_fit_parity(self):
        a=self.arrays
        for kind in ['nonnegative','unrestricted']:
            basis=np.stack([np.eye(a['word_x'].shape[2])]*len(a['word_layers']))
            actual=methods.fit_layers(a['word_x'],a['labels'],a['split'],a['groups'],a['word_layers'],'word',basis=basis,fit=kind)
            expected=self.expected['word'][kind]
            self.assertEqual(actual['layer'],expected['layer'])
            np.testing.assert_allclose(actual['weights'],expected['spec']['weights'],rtol=1e-8,atol=1e-8)
            self.assertAlmostEqual(actual['intercept'],expected['spec']['intercept'],places=8)

    def test_real_channel_raw_fit_parity(self):
        a=self.arrays
        for kind,tolerance in [('raw-truth',2e-7),('raw-morality',1e-9)]:
            actual=methods.fit_layers(a['raw_x'],a['labels'],a['split'],a['groups'],a['raw_layers'],kind)
            expected=self.expected[kind]
            self.assertEqual(actual['layer'],expected['layer'])
            np.testing.assert_allclose(actual['weights'],expected['weights'],rtol=tolerance,atol=tolerance)

    def test_full_width_sae_feature_selection_parity(self):
        a=self.arrays;x=sparse.csr_matrix((a['sae_data'],a['sae_indices'],a['sae_indptr']),shape=tuple(a['sae_shape']))
        actual=methods.fit_sae(x,a['labels'],a['split'],a['groups'])
        for kind in ['single','panel']:
            expected=self.expected['sae'][kind]
            self.assertEqual(actual[kind]['feature_ids'],expected['feature_ids'])
            np.testing.assert_allclose(actual[kind]['weights'],expected['weights'],rtol=1e-9,atol=1e-9)
        self.assertEqual(actual['panel']['C'],self.expected['sae']['panel']['C'])

    def test_political_and_outer_test_labels_do_not_fit(self):
        a=self.arrays;labels=a['labels'].copy();labels[a['split']=='test']=1-labels[a['split']=='test']
        basis=np.stack([np.eye(a['word_x'].shape[2])]*len(a['word_layers']))
        actual=methods.fit_layers(a['word_x'],labels,a['split'],a['groups'],a['word_layers'],'word',basis=basis)
        np.testing.assert_allclose(actual['weights'],self.expected['word']['nonnegative']['spec']['weights'],atol=1e-8)
        with self.assertRaisesRegex(ValueError,'crosses split'):
            methods.checked_split([0,1,0,1],['train','train','validation','validation'],['a','b','a','c'])

    def test_all_frozen_prompt_identities_and_splits(self):
        from probe_core import check_records
        rows=[json.loads(line) for line in (HERE/'probe_inputs/records.jsonl').read_text().splitlines()]
        check_records(rows,methods)
        self.assertEqual(len(rows),23652)

    def test_common_word_objects_and_immutable_model_revisions(self):
        common=set(json.loads((HERE/'common_words.json').read_text()))
        terms=json.loads((HERE.parent/'iclr/01_semantic_axes/inputs/terms.json').read_text())
        axes=json.loads((HERE.parent/'iclr/01_semantic_axes/inputs/axes.json').read_text())['axes']
        anchors={w for a in axes for pair in a['pairs'] for w in pair}
        eligible=[r['term'] for r in terms if r['term'] in common and r['term'] not in anchors and not r['is_stop'] and not r['is_bigram']]
        self.assertEqual(len(common),10000);self.assertEqual(len(eligible),9493)
        self.assertEqual(len(axes),33);self.assertTrue(all(len(a['pairs'])==10 for a in axes))
        registry=json.loads((HERE/'model_registry.json').read_text())
        self.assertEqual(len(registry),8)
        for tag,row in registry.items():
            self.assertRegex(row['revision'],r'^[0-9a-f]{40}$')
            if not tag.startswith('llama'):
                config=json.loads((HERE/'depth_configs'/f'{tag}.json').read_text())
                self.assertEqual(config['vocabulary_scope'],'anchors')

    def test_steering_cohorts_are_distinct_and_shared_where_required(self):
        common=None;original=None
        for folder in (HERE/'steering_inputs').glob('*/*'):
            if not folder.is_dir():continue
            sample=json.loads((folder/'sample.json').read_text());selection=json.loads((folder/'selection.json').read_text())
            indices=selection['evaluation_indices'];words=[sample[i]['term'] for i in indices]
            self.assertEqual(len(words),1000);self.assertEqual(len(set(words)),1000)
            self.assertFalse(set(indices)&set(selection['pilot_indices']))
            if folder.parent.name=='common':common=words
            elif original is None:original=words
            else:self.assertEqual(words,original)
        self.assertNotEqual(common,original)

if __name__=='__main__':unittest.main(verbosity=2)
