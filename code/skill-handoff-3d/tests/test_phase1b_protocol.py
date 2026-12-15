"""CPU-only contract tests. Never open historical or independent chain payloads."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import collect_train_calib_100 as collection
from skill_handoff_3d.spatial_split_protocol import (
    load_split_protocol, load_expanded_split_protocol, validate_order,
)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.saved = {k: getattr(collection, k) for k in (
            'START_INDEX', 'N_CHAINS', 'OUT_DIR', 'CHAINS', 'PRECHECK_PATH',
            'SUMMARY_PATH', 'EQUIV_PATH', 'PROTOCOL_VERSION', 'SEALED_COLLECTION')}

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(collection, k, v)

    def test_parent_unchanged_and_expanded_partition(self):
        parent, digest = load_split_protocol()
        self.assertEqual(digest, '01993d7e0903dfc604057a1254f0870618e96f3802b0456612d29610f5ad17c1')
        protocol, _ = load_expanded_split_protocol()
        self.assertEqual(protocol['parent_config_sha256'], digest)
        self.assertEqual(len(protocol['development_240']), 240)
        groups = [set(protocol[k]) for k in ('development_240', 'independent_holdout_60', 'historical_used', 'sealed', 'reserve')]
        self.assertEqual(sum(map(len, groups)), 413)
        self.assertEqual(set.union(*groups), set(range(413)))

    def test_protocol_mutation_rejected(self):
        protocol, _ = load_expanded_split_protocol()
        for field, value in [('development_240', list(range(240))), ('parent_config_sha256', '0'*64), ('order_hash', '0'*64)]:
            changed = dict(protocol, **{field: value})
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'split.json'
                path.write_text(json.dumps(changed))
                with self.assertRaises(RuntimeError):
                    load_expanded_split_protocol(path)

    def test_selection_and_fold_isolation(self):
        protocol, _ = load_expanded_split_protocol()
        for role in ('development', 'acceptance'):
            cfg = protocol['collection'][role]
            collection.configure_collection(cfg['start_index'], cfg['n_chains'], ROOT/cfg['out_dir'], cfg['protocol_version'])
            selection, ids = collection.calib_ids()
            validate_order(selection['chain_ids'], protocol)
            self.assertEqual(ids, selection['chain_ids'][cfg['start_index']:cfg['start_index']+cfg['n_chains']])
            self.assertEqual(collection.SEALED_COLLECTION, role == 'acceptance')
        folds = [protocol['development_240'][i::5] for i in range(5)]
        self.assertEqual([len(f) for f in folds], [48]*5)
        self.assertEqual(len(set(i for f in folds for i in f)), 240)
        swapped = list(selection['chain_ids'])
        swapped[2], swapped[3] = swapped[3], swapped[2]
        with self.assertRaises(RuntimeError):
            validate_order(swapped, protocol)

    def test_reject_wrong_or_historical_output(self):
        for start, n, directory, version in (
            (200, 100, ROOT/'outputs/calib_100', 'train-calib-200-299-spatial-v1'),
            (160, 40, ROOT/'outputs/calib_160_199', 'anything'),
            (300, 59, ROOT/'outputs/calib_300_359', 'train-calib-300-359-spatial-sealed-v1'),
        ):
            with self.assertRaises(RuntimeError):
                collection.configure_collection(start, n, directory, version)

    def test_sealed_resume_hashes_without_parsing_payload(self):
        collection.SEALED_COLLECTION = True
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)/('a'*64)
            # Invalid JSON proves completeness checking does not parse sealed payloads.
            engineering = dict(passed=True, worker_exit_ok=True, renderer_ok=True, probes_checked=2, probe_checks_ok=True)
            collection.write_complete(directory, 'a'*64, {k: 'not JSON' for k in ('main.json','features.json','labels.json')}, engineering)
            self.assertIsNotNone(collection.read_complete(directory, 'a'*64))
            (directory/'labels.json').write_text('changed')
            self.assertIsNone(collection.read_complete(directory, 'a'*64))

    def test_mock_pool_resume_sealed_mode(self):
        collection.SEALED_COLLECTION = True
        self.assertTrue(collection._mock_pool()['passed'])
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(collection._mock_resume(Path(tmp))['passed'])
        self.assertTrue(collection.SEALED_COLLECTION)

    def test_sealed_stats_no_semantic_fields(self):
        collection.SEALED_COLLECTION = True
        marker = {'engineering': dict(passed=True, worker_exit_ok=True, renderer_ok=True, probes_checked=2, probe_checks_ok=True)}
        with patch.object(collection, 'read_complete', return_value=marker):
            stats = collection._collection_stats(['a'*64])
        self.assertEqual(stats['probes_checked'], 2)
        self.assertNotIn('second_boundary_counts', stats)
        self.assertFalse(stats['sealed_payloads_parsed'])


if __name__ == '__main__':
    unittest.main()
