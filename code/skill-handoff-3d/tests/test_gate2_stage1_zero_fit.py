#!/usr/bin/env python3
"""Pure-CPU synthetic unit tests for Gate 2 Stage 1 Zero-Fit audit.

Never reads real Gate 1B atoms/NPZs/CSVs and never writes to live repo outputs.
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import gate2_offline_selector as g2  # noqa: E402
import gate2_stage1_zero_fit as s1  # noqa: E402


class TestStage1ZeroFit(unittest.TestCase):
    def test_import_hygiene_zero_forbidden_modules(self):
        self.assertEqual(s1.current_forbidden_modules(), [])
        self.assertNotIn("sklearn", sys.modules)
        self.assertNotIn("torch", sys.modules)

    def test_synthetic_self_test_passes_and_preserves_hygiene(self):
        rep = s1.synthetic_self_test()
        self.assertTrue(rep["passed"])
        self.assertTrue(rep["synthetic_only"])
        self.assertEqual(rep["t360_action"], "direct_handoff")
        self.assertEqual(rep["latched_trigger_action"], "direct_handoff")
        self.assertEqual(s1.current_forbidden_modules(), [])

    def test_path_allowlist_and_forbidden_tokens(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel in (
                s1.CONFIG_PATH,
                s1.ASSET_INDEX_PATH,
                s1.LABEL_CSV_PATH,
                s1.P2_REPORT_PATH,
                s1.P3A_REPORT_PATH,
                s1.SPEC_PATH,
                f"{s1.CHAIN_DIR}/abc.json",
                f"{s1.NAT_CAND_DIR}/abc_s0_t10.json",
                f"{s1.DIR_PEEK_DIR}/abc_s0_t10_return.npz",
            ):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"x")
                self.assertEqual(s1.assert_allowed_path(p, root), rel)

            for bad in (
                "outputs/gate_dev/chains/x.json",
                "outputs/locked_test/x.json",
                "outputs/calib_300_359/chains/x.json",
                "outputs/gate1b_natural_100/peek_obs/x_stay.png",
                "scripts/gate2_offline_selector.py",
                "outputs/other/random.json",
            ):
                p = root / bad
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"x")
                with self.assertRaises(s1.Stage1Error):
                    s1.assert_allowed_path(p, root)

            outside = Path(td).parent / "outside_file.json"
            with self.assertRaises(s1.Stage1Error):
                s1.assert_allowed_path(outside, root)

    def test_detector_baseline_latched_rule_spec_g1(self):
        # t_phys == 360 always selects direct_handoff regardless of score.
        t360 = g2.synthetic_boundary_record(360, "nopeek")
        for b in t360["prefix_blocks"]:
            b["detector_score"] = 0.01
        self.assertEqual(s1.detector_baseline_action(t360), "direct_handoff")

        # Latched trigger: earlier block >= 0.88 forces direct_handoff even if current drops below 0.88.
        rec = g2.synthetic_boundary_record(30, "nopeek")
        rec["prefix_blocks"][0]["detector_score"] = 0.88
        rec["prefix_blocks"][1]["detector_score"] = 0.20
        rec["prefix_blocks"][2]["detector_score"] = 0.15
        self.assertEqual(s1.detector_baseline_action(rec), "direct_handoff")

        # Current score >= 0.88 selects direct_handoff; 0.8799 selects direct_continue.
        rec2 = g2.synthetic_boundary_record(30, "nopeek")
        rec2["prefix_blocks"][0]["detector_score"] = 0.10
        rec2["prefix_blocks"][1]["detector_score"] = 0.20
        rec2["prefix_blocks"][2]["detector_score"] = 0.88
        self.assertEqual(s1.detector_baseline_action(rec2), "direct_handoff")
        rec2["prefix_blocks"][2]["detector_score"] = 0.8799
        self.assertEqual(s1.detector_baseline_action(rec2), "direct_continue")

    def test_inspect_raw_contract_and_return_parity_fail_closed(self):
        inf = g2.synthetic_boundary_record(340, "informed")
        bld = g2.restrict(inf, "blind")
        s1.assert_blind_informed_return_parity(inf, bld, "k0")
        info_inf = s1.inspect_raw_contract(inf, "informed")
        info_bld = s1.inspect_raw_contract(bld, "blind")
        self.assertEqual(info_inf["raw_dimensions"], s1.EXPECTED_RAW_DIMS)
        self.assertEqual(info_bld["raw_dimensions"], s1.EXPECTED_RAW_DIMS)

        # Mutate blind I_return -> must fail parity check.
        bld_bad = dict(bld)
        bld_bad["I_return_static_grid"] = np.asarray(bld["I_return_static_grid"]).copy()
        bld_bad["I_return_static_grid"][0] += 1.0
        with self.assertRaises(s1.Stage1Error) as cm:
            s1.assert_blind_informed_return_parity(inf, bld_bad, "k1")
        self.assertIn("blind_informed_return_mismatch", str(cm.exception))

        # Leak peek key into blind -> must fail parity check.
        bld_leak = dict(bld)
        bld_leak["I_peek_static_grid"] = inf["I_peek_static_grid"]
        with self.assertRaises(s1.Stage1Error) as cm:
            s1.assert_blind_informed_return_parity(inf, bld_leak, "k2")
        self.assertIn("blind_contains_peek_keys", str(cm.exception))

        # Misaligned last block t_phys -> must fail contract.
        bad_t = g2.synthetic_boundary_record(30, "nopeek")
        bad_t["prefix_blocks"][-1]["t_phys"] = 20
        with self.assertRaises(Exception):
            s1.inspect_raw_contract(bad_t, "nopeek")

    def test_canonical_key_sort_orders_t_phys_numerically(self):
        cands = {
            "c1_s3_t200": {"chain_id": "c1", "subtask_index": 3, "t_phys": 200},
            "c1_s3_t80": {"chain_id": "c1", "subtask_index": 3, "t_phys": 80},
            "c1_s0_t90": {"chain_id": "c1", "subtask_index": 0, "t_phys": 90},
        }
        self.assertEqual(s1.canonical_key_sort(cands), ["c1_s0_t90", "c1_s3_t80", "c1_s3_t200"])

    def test_verify_p2_manifest_and_p3a_report_fail_closed(self):
        with self.assertRaises(s1.Stage1Error):
            s1.verify_p2_manifest({"passed": False})
        with self.assertRaises(s1.Stage1Error):
            s1.verify_p2_manifest({"passed": True, "source_digest": {"source_digest_sha256": "0" * 64, "files": []}})
        good_files = [{"path": f"p/{i}", "sha256": "a" * 64} for i in range(s1.P2_SOURCE_FILE_COUNT)]
        manifest = s1.verify_p2_manifest({
            "passed": True,
            "source_digest": {"source_digest_sha256": s1.P2_SOURCE_DIGEST_SHA256, "files": good_files},
        })
        self.assertEqual(len(manifest), s1.P2_SOURCE_FILE_COUNT)

        with self.assertRaises(s1.Stage1Error):
            s1.verify_p3a_report({"passed": False, "code_dirty": False})
        with self.assertRaises(s1.Stage1Error):
            s1.verify_p3a_report({"passed": True, "code_dirty": True})
        p3a = s1.verify_p3a_report({
            "passed": True,
            "code_dirty": False,
            "code_files_sha256": {"scripts/gate2_offline_selector.py": "b" * 64},
            "test_files_sha256": {"tests/test_gate2_offline_selector.py": "c" * 64},
        })
        self.assertEqual(len(p3a), 2)

    def test_atomic_write_new_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stage1.json"
            s1.atomic_write_new(out, {"passed": True})
            before = hashlib.sha256(out.read_bytes()).hexdigest()
            with self.assertRaises(s1.Stage1Error) as cm:
                s1.atomic_write_new(out, {"passed": False})
            self.assertIn("refusing_to_overwrite_stage1_report", str(cm.exception))
            self.assertEqual(hashlib.sha256(out.read_bytes()).hexdigest(), before)

    def test_cli_refuses_non_empty_cuda_or_bytecode_without_writing_report(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / s1.OUT_PATH
            with mock.patch.object(s1, "ROOT", root), \
                 mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "PYTHONDONTWRITEBYTECODE": "1"}), \
                 contextlib.redirect_stderr(io.StringIO()):
                rc = s1.main(["--zero-fit-precheck"])
            self.assertEqual(rc, 2)
            self.assertFalse(out.exists())

            with mock.patch.object(s1, "ROOT", root), \
                 mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "0"}), \
                 contextlib.redirect_stderr(io.StringIO()):
                rc = s1.main(["--zero-fit-precheck"])
            self.assertEqual(rc, 2)
            self.assertFalse(out.exists())

    def test_run_stage1_fails_closed_on_tampered_p2_or_spec_hash(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p2p = root / s1.P2_REPORT_PATH
            p2p.parent.mkdir(parents=True, exist_ok=True)
            p2p.write_text('{"passed": true}\n')
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}):
                with self.assertRaises(s1.Stage1Error) as cm:
                    s1.run_stage1(root, require_clean_git=False)
            self.assertIn("p2_report_sha256_mismatch", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
