"""CPU deployment and freeze tests use existing development data only."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
import numpy as np
import torch
import train_completion_240 as phase
from skill_handoff_3d.spatial_temporal_detector import OnlineSpatialTemporalDetector
from skill_handoff_3d.spatial_temporal_net import TorchFeatureStandardizer


class GPUSelectionTests(unittest.TestCase):
    def test_gpu3_identity(self):
        import prescreen_pytorch_nested_140 as trainer
        from types import SimpleNamespace
        with patch.dict(os.environ, {'SKILL3D_GPU_INDEX': '3', 'CUDA_VISIBLE_DEVICES': '3'}), \
             patch.object(trainer.torch.cuda, 'is_available', return_value=True), \
             patch.object(trainer.torch.cuda, 'get_device_properties', return_value=SimpleNamespace(name='test')), \
             patch.object(trainer.subprocess, 'check_output', return_value=f"{trainer.GPU_IDENTITIES['3'][0]}, 00000000:5A:00.0, 0, 48676") as query:
            result = trainer._gpu_identity_check()
            self.assertEqual(result['physical_gpu_pci'], '00000000:5A:00.0')
            self.assertIn('--id=3', query.call_args.args[0])

    def test_mismatched_visible_device_rejected(self):
        import prescreen_pytorch_nested_140 as trainer
        with patch.dict(os.environ, {'SKILL3D_GPU_INDEX': '3', 'CUDA_VISIBLE_DEVICES': '2'}), \
             patch.object(trainer.torch.cuda, 'is_available', return_value=True):
            with self.assertRaises(RuntimeError):
                trainer._gpu_identity_check()

    def test_wrong_physical_gpu_rejected(self):
        import prescreen_pytorch_nested_140 as trainer
        with patch.dict(os.environ, {'SKILL3D_GPU_INDEX': '3', 'CUDA_VISIBLE_DEVICES': '3'}), \
             patch.object(trainer.torch.cuda, 'is_available', return_value=True), \
             patch.object(trainer.subprocess, 'check_output', return_value='GPU-00000000-0000-0000-0000-000000000000, 00000000:38:00.0, 0, 48676'):
            with self.assertRaises(RuntimeError):
                trainer._gpu_identity_check()


class DeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_available():
            raise RuntimeError('test suite must run CPU-only')
        torch.set_num_threads(1)
        from prescreen_pytorch_nested_140 import _load_dev_data
        _, _, segments, _, _, _ = _load_dev_data()
        cls.segments = segments[:12]
        cls.batch = phase.build_batch(cls.segments, torch.device('cpu'))
        fit = torch.arange(len(cls.segments))
        _, cls.models, cls.stds = phase._fit_predict_ensemble_cached(
            cls.batch, fit, fit[:1], cls.segments[:1], seeds=(0, 1, 2),
            **phase.fit_kwargs(phase.WIDEDEEP_HP_GRID[0], torch.device('cpu'), dict(epochs=3, batch_size=6)))
        if not all(torch.count_nonzero(m.deep_out.weight).item() > 0 for m in cls.models):
            raise RuntimeError('causality tests require a nonzero trained deep path')
        cls.payload = phase.package_payload(cls.models, cls.stds, cls.batch, phase.WIDEDEEP_HP_GRID[0], 0.6, {'fixture': True})

    def test_full_ensemble_deployment_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'ensemble.pt'
            torch.save(self.payload, path)
            detector = OnlineSpatialTemporalDetector(self.models, self.stds[0], 0.6)
            result = phase.deployment_checks(detector, path, self.segments[:4], 'cpu')
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['privileged_max_abs_diff'], 0.0)
        self.assertEqual(result['n_prefixes'], sum(len(s['rows']) for s in self.segments[:4]))
        self.assertGreater(result['cpu_latency']['n'], 0)

    def test_step_contract_and_reset(self):
        detector = OnlineSpatialTemporalDetector(self.models, self.stds[0], 0.0)
        rows = self.segments[0]['rows']
        result = detector.step(rows[0])
        self.assertTrue(result['first_trigger'])
        self.assertTrue(set(detector.rows[0]).issubset(phase.PUBLIC_WHITELIST))
        self.assertNotIn('y', detector.rows[0])
        with self.assertRaises(RuntimeError):
            detector.step(rows[0])
        if len(rows) > 1:
            self.assertFalse(detector.step(rows[1])['first_trigger'])
        detector.reset()
        self.assertTrue(detector.step(rows[0])['first_trigger'])
        detector.reset()
        changed = copy.deepcopy(rows[0])
        changed['has_prev_boundary_delta'] = True
        with self.assertRaises(RuntimeError):
            detector.step(changed)

    def test_checkpoint_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'ensemble.pt'
            for name, value in [('K', 1), ('m', 2), ('feature_version', 'unknown'), ('state_dicts', [])]:
                altered = dict(self.payload, **{name: value})
                torch.save(altered, path)
                with self.assertRaises(RuntimeError):
                    OnlineSpatialTemporalDetector.load(path)

    def test_standardization_is_fitted_on_training_rows_only(self):
        batch = {k: v.clone() for k, v in self.batch.items()}
        fit = torch.tensor([0, 1, 2])
        expected = TorchFeatureStandardizer.fit_from_padded(batch, fit)
        for key in ('visual', 'low_dim', 'static_map', 'gripper_map'):
            batch[key][3:] += 1e5
        actual = TorchFeatureStandardizer.fit_from_padded(batch, fit)
        for key in expected.stats:
            self.assertTrue(torch.equal(expected.stats[key], actual.stats[key]))

    def test_oof_chain_disjoint_and_complete(self):
        segments = [dict(chain_index=i, rows=[dict(chain_id=f'c{i}', id='r')]) for i in range(10)]
        for seg in segments:
            seg['chain_id'] = seg['rows'][0]['chain_id']
        calls = []
        def fake_fit(batch, fit, val, selected, **kwargs):
            fitids, validids = set(fit.tolist()), set(val.tolist())
            self.assertFalse(fitids & validids)
            self.assertEqual(len(validids), 2)
            calls.append((fitids, validids))
            return {(r['chain_id'], r['id']): 0.5 for s in selected for r in s['rows']}, [], []
        with patch.object(phase, '_fit_predict_ensemble_cached', side_effect=fake_fit):
            probs = phase.oof(segments, {}, [list(range(i, 10, 5)) for i in range(5)],
                              phase.WIDEDEEP_HP_GRID[0], [0, 1, 2], torch.device('cpu'), dict(epochs=1, batch_size=2))
        self.assertEqual(len(calls), 5)
        self.assertEqual(len(probs), 10)
        self.assertEqual(probs, phase.decode_probs(phase.encode_probs(probs)))
        with self.assertRaises(RuntimeError):
            phase.split_indices(segments, [0, 1], [1, 2], torch.device('cpu'))

    def test_acceptance_requires_frozen_lock(self):
        with patch.object(phase, 'configure_batch', side_effect=AssertionError('must not inspect acceptance')):
            with self.assertRaises(RuntimeError):
                phase.load_acceptance_after_freeze({'frozen': False, 'gate1_started': False})

    def test_exclusive_acceptance_transaction_and_identical_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            identity = {'bundle': 'a', 'data': 'b', 'source': 'c'}
            phase.begin_evaluation(directory, identity)
            with self.assertRaises(RuntimeError):
                phase.begin_evaluation(directory, identity)
            with self.assertRaises(RuntimeError):
                phase.begin_evaluation(directory, dict(identity, data='changed'), resume=True)
            phase.begin_evaluation(directory, identity, resume=True)
            self.assertEqual(len((directory/'recovery.jsonl').read_text().splitlines()), 1)
            (directory/'evaluation.json').write_text('{}')
            with self.assertRaises(RuntimeError):
                phase.begin_evaluation(directory, identity, resume=True)

    def test_freeze_verification_checks_source_and_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            sources = {'scripts/fixed.py': 'a'*64}
            lock = dict(frozen=True, gate1_started=False, source_sha256=sources,
                        split_sha256='split', development_indices=[0, 1],
                        model_sha256=phase.hashlib.sha256(b'model').hexdigest(),
                        development_gate_passed=True)
            files = {'lock.json': json.dumps(lock), 'model_ens3.pt': 'model',
                     'deployment_checks.json': '{"passed": true}', 'development_manifest.json': '[]',
                     'selection.json': '{}', 'nested_audit.json': '{}'}
            for name, text in files.items():
                (directory/name).write_text(text)
            phase.write_manifest(directory, list(files))
            with patch.object(phase, 'source_hashes', return_value=sources), patch.object(
                    phase, 'chain_order', return_value=({'development_240': [0, 1]}, 'split', [])):
                self.assertTrue(phase.verify_frozen(directory)['frozen'])
                with patch.object(phase, 'source_hashes', return_value={}):
                    with self.assertRaises(RuntimeError):
                        phase.verify_frozen(directory)
                (directory/'model_ens3.pt').write_text('tampered')
                with self.assertRaises(RuntimeError):
                    phase.verify_frozen(directory)

    def test_manifest_immutable_and_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory/'data.json').write_text('{}')
            phase.write_manifest(directory, ['data.json'], 'EVALUATION_SHA256SUMS')
            phase.verify_result_manifest(directory)
            phase.write_manifest(directory, ['data.json'], 'EVALUATION_SHA256SUMS')
            (directory/'data.json').write_text('{"changed": true}')
            with self.assertRaises(RuntimeError):
                phase.verify_result_manifest(directory)
            with self.assertRaises(RuntimeError):
                phase.write_manifest(directory, ['data.json'], 'EVALUATION_SHA256SUMS')


if __name__ == '__main__':
    unittest.main()
