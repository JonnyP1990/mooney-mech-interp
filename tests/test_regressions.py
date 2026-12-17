"""CPU regression checks: python -m unittest discover -s tests -v."""
import ast
import csv
import json
import os
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

from analysis_utils import clustered_fie_test, split_base_images
from sae_utils import NpzActivationBuffer

ROOT = Path(__file__).resolve().parents[1]


def load_functions(filename, names, namespace):
    # Scripts parse CLI arguments at import time; isolate their real functions
    # without loading a model or running plotting/CLI setup.
    tree = ast.parse((ROOT / filename).read_text(encoding='utf-8-sig'))
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, 'exec'), namespace)
    return namespace


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        Image.new('RGB', (2, 2)).save(self.root / 'x.png')
        self.ns = load_functions('05_extract_activations.py', {
            'save_extraction', 'stimulus_fingerprint', 'save_extraction_checkpoint',
            'run_extraction'}, dict(np=np, csv=csv, os=os, json=json,
                datetime=datetime, Path=Path, Image=Image, STIMULI_DIR=self.root,
                _shutdown_requested=False, tqdm=lambda items, **kwargs: items))
        self.ns['get_hidden_states_full'] = lambda *a: (
            np.zeros((1, 2)), dict(prob_face_total=.7, prob_object_total=.3,
                                  predicted_class='face'))
        self.stimuli = [dict(idx=i, stim_name=str(i), base_name=str(i),
                            is_warped=False, is_scrambled=False, is_flipped=False,
                            image_type='gray', source_dir='faces', output_path='x.png')
                        for i in range(3)]
        self.npz = self.root / 'activations_test.npz'
        self.csv = self.root / 'activations_test_metadata.csv'
        self.cp = self.npz.with_suffix('.checkpoint.json')

    def run_extraction(self, start=0):
        return self.ns['run_extraction'](None, None, self.stimuli, 'cpu',
                                        self.npz, self.csv, save_every=2, start_idx=start)

    def test_completed_resume_does_not_duplicate(self):
        self.run_extraction()
        self.assertEqual(json.loads(self.cp.read_text())['last_idx'], 3)
        acts, rows = self.run_extraction(start=3)
        self.assertEqual(len(acts), 3)
        self.assertEqual([int(row['idx']) for row in rows], [0, 1, 2])

    def test_legacy_stale_checkpoint_does_not_duplicate(self):
        self.run_extraction()
        acts, rows = self.run_extraction(start=2)
        self.assertEqual(len(acts), 3)
        self.assertEqual([int(row['idx']) for row in rows], [0, 1, 2])

    def test_interrupted_run_resumes_remaining_rows(self):
        self.ns['_shutdown_requested'] = True
        self.run_extraction()
        self.assertEqual(json.loads(self.cp.read_text())['last_idx'], 1)
        self.ns['_shutdown_requested'] = False
        acts, rows = self.run_extraction(start=1)
        self.assertEqual(len(acts), 3)
        self.assertEqual([int(row['idx']) for row in rows], [0, 1, 2])

    def test_stale_checkpoint_replays_gaps_in_order(self):
        self.run_extraction()
        with self.csv.open(newline='') as f:
            rows = list(csv.DictReader(f))
        self.ns['save_extraction']([np.zeros((1, 2))] * 2,
                                   [rows[0], rows[2]], self.npz, self.csv)
        acts, rows = self.run_extraction(start=1)
        self.assertEqual(len(acts), 3)
        self.assertEqual([int(row['idx']) for row in rows], [0, 1, 2])

    def test_resume_rejects_missing_or_mismatched_data(self):
        with self.assertRaisesRegex(ValueError, 'missing'):
            self.run_extraction(start=2)
        self.run_extraction()
        np.savez(self.npz, activations=np.zeros((1, 1, 2)))
        with self.assertRaisesRegex(ValueError, 'row counts differ'):
            self.run_extraction(start=2)

    def test_resume_rejects_duplicate_indices(self):
        self.run_extraction()
        with self.csv.open(newline='') as f:
            reader = csv.DictReader(f)
            fields, rows = reader.fieldnames, list(reader)
        rows[-1]['idx'] = rows[-2]['idx']
        with self.csv.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, 'duplicated'):
            self.run_extraction(start=2)


class BufferTests(unittest.TestCase):
    def make_buffer(self, count, batch_size):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'acts.npz'
            np.savez(path, activations=np.arange(count * 2, dtype=np.float32).reshape(count, 1, 2))
            return NpzActivationBuffer(path, 0, batch_size=batch_size)

    def test_small_dataset_yields(self):
        buffer = self.make_buffer(3, 4096)
        # Bound the old infinite loop so this regression fails promptly.
        with patch('sae_utils.torch.randperm', side_effect=[torch.arange(3)]):
            batch = next(iter(buffer))
        self.assertEqual(tuple(batch.shape), (3, 2))

    def test_partial_batch_covers_every_sample(self):
        buffer = self.make_buffer(5, 3)
        iterator = iter(buffer)
        batches = [next(iterator), next(iterator)]
        self.assertEqual([len(b) for b in batches], [3, 2])
        self.assertEqual(sorted(torch.cat(batches)[:, 0].tolist()), [0, 2, 4, 6, 8])

    def test_invalid_sizes_fail(self):
        for count, size in [(0, 3), (3, 0), (3, -1)]:
            with self.subTest(count=count, size=size), self.assertRaises(ValueError):
                self.make_buffer(count, size)


class StatisticsTests(unittest.TestCase):
    def setUp(self):
        self.ns = load_functions('09_analyze_sae_features.py', {
            'compute_feature_selectivity', 'compute_feature_fie',
            'compute_heldout_feature_fie'}, dict(np=np,
                clustered_fie_test=clustered_fie_test, split_base_images=split_base_images))
        self.df = pd.DataFrame([
            dict(base_name=f'{face}_{i}', is_face_stimulus=face,
                 is_flipped=flipped, is_mooney=mooney)
            for face in [True, False] for i in range(8)
            for flipped in [True, False] for mooney in [True, False]])
        self.acts = np.random.RandomState(42).normal(size=(len(self.df), 4))

    def test_repeated_variants_do_not_inflate_significance(self):
        fn = self.ns['compute_feature_fie']
        original = fn(self.acts, self.df, [0, 1])
        repeated = fn(np.tile(self.acts, (8, 1)), pd.concat([self.df] * 8), [0, 1])
        for key in ['p', 't', 'd', 'n1', 'n2']:
            self.assertAlmostEqual(original[key], repeated[key])

    def test_analysis_values_cannot_change_feature_selection(self):
        fn = self.ns['compute_heldout_feature_fie']
        result = fn(self.acts, self.df, top_n=1)
        _, bases = split_base_images(self.df, 42)
        analysis_mask = self.df.base_name.isin(bases).values
        changed = self.acts.copy()
        changed[analysis_mask, 3] += self.df.loc[analysis_mask, 'is_face_stimulus'].values * 1e6
        other = fn(changed, self.df, top_n=1)
        self.assertEqual(result['selected_features'], other['selected_features'])
        self.assertEqual((result['n1'], result['n2']), (4, 4))

    def test_missing_category_returns_insufficient_data(self):
        mask = self.df.is_face_stimulus.values
        result = self.ns['compute_feature_fie'](self.acts[mask], self.df[mask], [0])
        self.assertTrue(np.isnan(result['p']))


if __name__ == '__main__':
    unittest.main()
