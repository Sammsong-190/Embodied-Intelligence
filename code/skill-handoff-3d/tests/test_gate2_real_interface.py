#!/usr/bin/env python3
"""Unit tests for Gate 2 P2 real-data read-only interface precheck (synthetic fixtures only)."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import gate2_real_interface_audit as p2  # noqa: E402
import gate2_offline_selector as g2  # noqa: E402


class TestGate2RealInterfaceP2(unittest.TestCase):
    """Covers all 22 mandatory P2 failure modes plus whitelist, orphan NPZ, and index-continuity checks."""

    def _make_env(self):
        td = tempfile.TemporaryDirectory(prefix="test_p2_iface_")
        self.addCleanup(td.cleanup)
        troot = Path(td.name)
        fx = p2.build_synthetic_fixture(troot)
        return troot, fx

    def _refresh_protected(self, troot: Path, fx: dict) -> dict[str, str]:
        return {rel: p2._sha256(troot / rel) for rel in fx["expected_protected_map"]}

    def _run(self, troot: Path, fx: dict, **kwargs) -> dict:
        defaults = dict(
            root=troot,
            out_path=troot / p2.P2_OUT_PATH,
            expected_source_digest=p2.compute_source_digest(troot, fx["source_files"])["source_digest_sha256"],
            source_files=fx["source_files"],
            expected_protected_map=self._refresh_protected(troot, fx),
            expected_counts=fx["expected_counts"],
            check_git_dirty=False,
            require_startup_env=False,
        )
        defaults.update(kwargs)
        return p2.run_p2_audit(**defaults)

    # Baseline positive check
    def test_00_synthetic_baseline_passes(self):
        troot, fx = self._make_env()
        rep = self._run(troot, fx)
        self.assertTrue(rep["passed"], rep["fail_closed_reasons"])
        self.assertEqual(rep["stop_point"], p2.STOP_POINT)
        self.assertFalse(rep["real_data_fit"])
        self.assertFalse(rep["real_data_pca"])
        self.assertFalse(rep["real_data_oof"])
        self.assertFalse(rep["real_data_scoring"])
        self.assertFalse(rep["gpu_touched"])
        self.assertFalse(rep["cuda_initialized"])
        self.assertFalse(rep["gate2_started"])
        self.assertTrue(rep["p2_started"])
        self.assertFalse(rep["environment"]["sklearn_imported"])
        self.assertEqual(rep["environment"]["forbidden_runtime_modules"], [])

    # 1. Duplicate candidate key
    def test_01_duplicate_candidate_key(self):
        troot, fx = self._make_env()
        idx_path = troot / p2.ASSET_INDEX_PATH
        lines = idx_path.read_text(encoding="utf-8").splitlines()
        lines.append(lines[0])
        idx_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("workset:duplicate_candidate_key", rep["fail_closed_reasons"])

        troot2, fx2 = self._make_env()
        first_atom = sorted((troot2 / p2.NAT_CAND_DIR).glob("*.json"))[0]
        (troot2 / p2.NAT_CAND_DIR / "duplicate_alias.json").write_text(
            first_atom.read_text(encoding="utf-8"), encoding="utf-8"
        )
        rep2 = self._run(troot2, fx2)
        self.assertFalse(rep2["passed"])
        self.assertIn("workset:multiple_atom_files_per_candidate", rep2["fail_closed_reasons"])

    # 2. Natural/Directed cross-contamination
    def test_02_natural_directed_cross_contamination(self):
        troot, fx = self._make_env()
        nat_atom_path = sorted((troot / p2.NAT_CAND_DIR).glob("*.json"))[0]
        obj = json.loads(nat_atom_path.read_text(encoding="utf-8"))
        obj["candidate"]["directed_candidate_index"] = 99
        obj["directed_candidate_index"] = 99
        del obj["candidate"]["natural_candidate_index"]
        (troot / p2.DIR_CAND_DIR / nat_atom_path.name).write_text(json.dumps(obj), encoding="utf-8")

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("workset:natural_directed_cross_contamination", rep["fail_closed_reasons"])

        troot2, fx2 = self._make_env()
        dir_atom_path = sorted((troot2 / p2.DIR_CAND_DIR).glob("*.json"))[0]
        obj2 = json.loads(dir_atom_path.read_text(encoding="utf-8"))
        obj2["candidate"]["natural_candidate_index"] = 99
        obj2["candidate"].pop("directed_candidate_index", None)
        obj2.pop("directed_candidate_index", None)
        (troot2 / p2.NAT_CAND_DIR / dir_atom_path.name).write_text(json.dumps(obj2), encoding="utf-8")

        rep2 = self._run(troot2, fx2)
        self.assertFalse(rep2["passed"])
        self.assertIn("workset:natural_directed_cross_contamination", rep2["fail_closed_reasons"])

    # 3. Duplicate arm record
    def test_03_duplicate_arm_record(self):
        troot, fx = self._make_env()
        csv_path = troot / p2.CSV_OUTCOMES_PATH
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
            fields = list(rows[0].keys())
        rows.append(dict(rows[0]))
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("labels:duplicate_arm_record", rep["fail_closed_reasons"])

    # 4. Missing arm record
    def test_04_missing_arm_record(self):
        troot, fx = self._make_env()
        csv_path = troot / p2.CSV_OUTCOMES_PATH
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
            fields = list(rows[0].keys())
        rows = rows[1:]
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("labels:missing_arm_record", rep["fail_closed_reasons"])
        self.assertFalse(rep["checks"]["arm_outcomes_and_labels"]["main_support_label_completeness"]["complete"])

    # 5. Illegal labels
    def test_05_illegal_labels(self):
        for good, expected in (
            (True, True), (False, False), (np.bool_(True), True), (np.bool_(False), False),
            ("True", True), ("False", False), ("", None), (None, None),
        ):
            self.assertEqual(g2.normalize_binary_label(good), expected)

        for bad in (0, 1, 0.0, 1.0, "0", "1", "true", "false", " True", "False ", "nan", "None", "yes", np.int64(1)):
            with self.assertRaises(g2.FailClosed, msg=f"expected reject for {bad!r}"):
                g2.normalize_binary_label(bad)

        for bad_str in ("0", "1", "true", "false", " True", "nan", "None"):
            troot, fx = self._make_env()
            csv_path = troot / p2.CSV_OUTCOMES_PATH
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
                fields = list(rows[0].keys())
            rows[0]["local_joint_ok"] = bad_str
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
            rep = self._run(troot, fx)
            self.assertFalse(rep["passed"], f"should fail on {bad_str!r}")
            self.assertIn("labels:illegal_label", rep["fail_closed_reasons"])

    # 6. Label key misalignment
    def test_06_label_key_misalignment(self):
        troot, fx = self._make_env()
        csv_path = troot / p2.CSV_OUTCOMES_PATH
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
            fields = list(rows[0].keys())
        rows[0]["task"] = "wrong_task_name"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("labels:label_key_metadata_mismatch", rep["fail_closed_reasons"])

    # 7. Chain sequence vs subtasks task name mismatch
    def test_07_chain_sequence_subtasks_name_mismatch(self):
        troot, fx = self._make_env()
        c_nat = fx["chains"]["nat"]
        cp = troot / p2.GATE1A_CHAINS_DIR / f"{c_nat}.json"
        obj = json.loads(cp.read_text(encoding="utf-8"))
        obj["subtasks"][1]["name"] = "turn_on_led"
        cp.write_text(json.dumps(obj), encoding="utf-8")
        new_sha = p2._sha256(cp)
        idx_p = troot / p2.ASSET_INDEX_PATH
        rows = [json.loads(line) for line in idx_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        for r in rows:
            if r["chain_id"] == c_nat:
                r["gate1a_sha256"] = new_sha
        idx_p.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8")

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("chains:subtasks_sequence_name_mismatch", rep["fail_closed_reasons"])

    # 8. Truncated sequence is_last_subtask
    def test_08_truncated_sequence_is_last_subtask(self):
        troot, fx = self._make_env()
        _, candidates_by_key, _, _ = p2.audit_workset(troot, fx["expected_counts"])
        creport, _, cmeta = p2.audit_history_chains(troot, candidates_by_key)
        self.assertTrue(creport["passed"])
        self.assertTrue(creport["truncated_sequence_is_last_subtask_all_false"])
        trunc_key = f"{fx['chains']['ov']}_s2_t350"
        full_last_key = f"{fx['chains']['nat']}_s4_t20"
        self.assertFalse(cmeta[trunc_key]["is_last_subtask"])
        self.assertTrue(cmeta[trunc_key]["truncated_sequence_last_executed"])
        self.assertTrue(cmeta[full_last_key]["is_last_subtask"])

        idx_p = troot / p2.ASSET_INDEX_PATH
        rows = [json.loads(line) for line in idx_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        for r in rows:
            if r["key"] == trunc_key:
                r["is_last_subtask"] = True
        idx_p.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8")

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("chains:is_last_subtask_mismatch", rep["fail_closed_reasons"])

    # 9. Missing first block (t=10)
    def test_09_missing_first_block(self):
        troot, fx = self._make_env()
        c_nat = fx["chains"]["nat"]
        cp = troot / p2.GATE1A_CHAINS_DIR / f"{c_nat}.json"
        obj = json.loads(cp.read_text(encoding="utf-8"))
        obj["subtasks"][0]["blocks"] = obj["subtasks"][0]["blocks"][1:]
        cp.write_text(json.dumps(obj), encoding="utf-8")

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("chains:missing_first_block", rep["fail_closed_reasons"])

    # 10. Missing middle block
    def test_10_missing_middle_block(self):
        troot, fx = self._make_env()
        c_nat = fx["chains"]["nat"]
        cp = troot / p2.GATE1A_CHAINS_DIR / f"{c_nat}.json"
        obj = json.loads(cp.read_text(encoding="utf-8"))
        obj["subtasks"][0]["blocks"] = [b for b in obj["subtasks"][0]["blocks"] if b["t_phys"] != 20]
        cp.write_text(json.dumps(obj), encoding="utf-8")

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("chains:missing_middle_block", rep["fail_closed_reasons"])

    # 11. t_det != t_phys
    def test_11_t_det_ne_t_phys(self):
        troot, fx = self._make_env()
        c_nat = fx["chains"]["nat"]
        cp = troot / p2.GATE1A_CHAINS_DIR / f"{c_nat}.json"
        obj = json.loads(cp.read_text(encoding="utf-8"))
        obj["subtasks"][0]["blocks"][1]["t_det"] = 25
        cp.write_text(json.dumps(obj), encoding="utf-8")

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("chains:t_det_ne_t_phys", rep["fail_closed_reasons"])

    # 12. NPZ missing key
    def test_12_npz_missing_key(self):
        troot, fx = self._make_env()
        npz_path = sorted((troot / p2.NAT_PEEK_DIR).glob("*_return.npz"))[0]
        with np.load(npz_path, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files if k != "I_peek_valid_token_mean"}
        np.savez(npz_path, **data)

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("npz:missing_key", rep["fail_closed_reasons"])
        self.assertEqual(rep["checks"]["peek_npz"]["missing_key_count"], 1)

    # 13. NPZ float32 rejected
    def test_13_npz_float32_rejected(self):
        troot, fx = self._make_env()
        npz_path = sorted((troot / p2.NAT_PEEK_DIR).glob("*_return.npz"))[0]
        with np.load(npz_path, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        data["I_return_static_grid"] = data["I_return_static_grid"].astype(np.float32)
        np.savez(npz_path, **data)

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("npz:dtype_error", rep["fail_closed_reasons"])
        self.assertEqual(rep["checks"]["peek_npz"]["dtype_error_count"], 1)

    # 14. NPZ wrong shape rejected
    def test_14_npz_wrong_shape_rejected(self):
        troot, fx = self._make_env()
        npz_path = sorted((troot / p2.NAT_PEEK_DIR).glob("*_return.npz"))[0]
        with np.load(npz_path, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        data["I_return_robot_obs"] = np.zeros((14,), dtype=np.float64)
        np.savez(npz_path, **data)

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("npz:shape_error", rep["fail_closed_reasons"])
        self.assertEqual(rep["checks"]["peek_npz"]["shape_error_count"], 1)

    # 15. NPZ NaN/Inf rejected
    def test_15_npz_nan_and_inf_rejected(self):
        for bad_val in (np.nan, np.inf, -np.inf):
            troot, fx = self._make_env()
            npz_path = sorted((troot / p2.NAT_PEEK_DIR).glob("*_return.npz"))[0]
            with np.load(npz_path, allow_pickle=False) as d:
                data = {k: d[k].copy() for k in d.files}
            data["I_peek_gripper_grid"][0, 0, 0] = bad_val
            np.savez(npz_path, **data)

            rep = self._run(troot, fx)
            self.assertFalse(rep["passed"])
            self.assertIn("npz:non_finite", rep["fail_closed_reasons"])
            self.assertEqual(rep["checks"]["peek_npz"]["non_finite_count"], 1)

    # 16. NPZ object/pickle rejected under allow_pickle=False
    def test_16_npz_object_pickle_rejected(self):
        troot, fx = self._make_env()
        npz_path = sorted((troot / p2.NAT_PEEK_DIR).glob("*_return.npz"))[0]
        with np.load(npz_path, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        data["I_return_robot_obs"] = np.array([{"evil": 1}] * 15, dtype=object)
        np.savez(npz_path, **data)

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("npz:pickle_or_object", rep["fail_closed_reasons"])
        self.assertEqual(rep["checks"]["peek_npz"]["pickle_or_object_count"], 1)

    # 17. t=350 mask
    def test_17_budget_t350_mask(self):
        troot, fx = self._make_env()
        rep = self._run(troot, fx)
        self.assertTrue(rep["passed"])
        bm = rep["checks"]["budget_and_masks"]
        self.assertEqual(bm["counts"]["t_eq_350"], 1)
        t350_legal = bm["legal_actions_by_budget_bucket"]["t_eq_350"]
        self.assertEqual(t350_legal["six"], ["direct_continue", "direct_handoff", "direct_repair", "peek_handoff"])
        self.assertNotIn("peek_continue", t350_legal["six"])
        self.assertNotIn("peek_repair", t350_legal["six"])
        self.assertEqual(t350_legal["peek"], ["peek_handoff"])

    # 18. t=360 mask and non-corruption of skipped Peek
    def test_18_budget_t360_mask(self):
        troot, fx = self._make_env()
        rep = self._run(troot, fx)
        self.assertTrue(rep["passed"])
        bm = rep["checks"]["budget_and_masks"]
        self.assertEqual(bm["counts"]["t_eq_360"], 1)
        t360_legal = bm["legal_actions_by_budget_bucket"]["t_eq_360"]
        self.assertEqual(t360_legal["six"], ["direct_handoff"])
        self.assertEqual(t360_legal["direct"], ["direct_handoff"])
        self.assertEqual(t360_legal["peek"], [])
        npz_rep = rep["checks"]["peek_npz"]
        self.assertEqual(npz_rep["budget_skipped_peek_count"], 1)
        self.assertEqual(npz_rep["missing_file_count"], 0)
        self.assertEqual(npz_rep["budget_skipped_peek"][0]["status"], "peek_not_executed_insufficient_budget")

        idx_p = troot / p2.ASSET_INDEX_PATH
        rows = [json.loads(line) for line in idx_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        for r in rows:
            if r["t_phys"] == 360:
                r["valid_peek"] = True
        idx_p.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8")
        rep2 = self._run(troot, fx)
        self.assertFalse(rep2["passed"])
        self.assertIn("budget:valid_peek_index_mismatch", rep2["fail_closed_reasons"])

    # 19. Protected file hash change
    def test_19_protected_file_hash_change(self):
        troot, fx = self._make_env()
        orig_prot = self._refresh_protected(troot, fx)
        (troot / p2.SPEC_PATH).write_text("tampered spec\n", encoding="utf-8")
        rep = self._run(troot, fx, expected_protected_map=orig_prot)
        self.assertFalse(rep["passed"])
        self.assertIn("protected_file_hash_mismatch_before", rep["fail_closed_reasons"])

        troot2, fx2 = self._make_env()
        orig_prot2 = self._refresh_protected(troot2, fx2)

        def tamper_mid_run(stage: str):
            if stage == "whitelist_projection":
                (troot2 / p2.OLD_PRECHECK_PATH).write_text('{"tampered": true}\n', encoding="utf-8")

        rep2 = self._run(troot2, fx2, expected_protected_map=orig_prot2, fail_hook=tamper_mid_run)
        self.assertFalse(rep2["passed"])
        self.assertIn("protected_file_hash_changed", rep2["fail_closed_reasons"])

    # 20. Source digest mismatch
    def test_20_source_digest_mismatch(self):
        troot, fx = self._make_env()
        rep = self._run(troot, fx, expected_source_digest="f" * 64)
        self.assertFalse(rep["passed"])
        self.assertIn("source_digest_mismatch", rep["fail_closed_reasons"])

    # 21. Atomic report write
    def test_21_atomic_report_write(self):
        troot, fx = self._make_env()
        target = troot / p2.P2_OUT_PATH
        p2.atomic_write_p2_report(target, {"v": 1}, root=troot)
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"v": 1})
        self.assertEqual(list(target.parent.glob("*.tmp")), [])

        for prot_rel in (p2.OLD_PRECHECK_PATH, p2.P1_PRECHECK_PATH):
            with self.assertRaises(g2.FailClosed):
                p2.atomic_write_p2_report(troot / prot_rel, {"evil": True}, root=troot)

        with mock.patch("os.replace", side_effect=OSError("simulated_replace_fail")):
            with self.assertRaises(OSError):
                p2.atomic_write_p2_report(target, {"v": 2}, root=troot)
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"v": 1})
        self.assertEqual(list(target.parent.glob("*.tmp")), [])

    # 22. Precheck exception writes structured failure report (no bare exit without report)
    def test_22_precheck_exception_structured_dump(self):
        troot, fx = self._make_env()
        out_path = troot / p2.P2_OUT_PATH

        def boom(stage: str):
            if stage == "peek_npz":
                raise RuntimeError("simulated_unexpected_io_boom")

        rep = self._run(troot, fx, out_path=out_path, fail_hook=boom)
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["failure_stage"], "peek_npz")
        self.assertEqual(rep["failure_type"], "RuntimeError")
        self.assertIn("simulated_unexpected_io_boom", rep["failure_reason"])
        self.assertTrue(rep["fail_closed_reasons"])
        self.assertTrue(out_path.is_file())
        disk = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertFalse(disk["passed"])
        self.assertEqual(disk["failure_stage"], "peek_npz")
        self.assertEqual(disk["failure_type"], "RuntimeError")
        self.assertEqual(disk["stop_point"], p2.STOP_POINT)

    # Extra 23. Whitelist projection forbids I_peek_robot_obs & all forbidden fields, zero sklearn import
    def test_23_whitelist_projection_and_no_sklearn(self):
        troot, fx = self._make_env()
        rep = self._run(troot, fx)
        self.assertTrue(rep["passed"])
        proj = rep["checks"]["whitelist_projection"]
        self.assertEqual(proj["forbidden_fields_present"], [])
        self.assertTrue(proj["forbidden_guard_all_rejected"])
        self.assertNotIn("I_peek_robot_obs", proj["observed_keys"]["blind"])
        self.assertNotIn("I_peek_robot_obs", proj["observed_keys"]["informed"])
        self.assertFalse(proj["scaler_constructed"])
        self.assertFalse(proj["pca_constructed"])
        self.assertFalse(proj["model_matrix_constructed"])
        self.assertFalse(any(m == "sklearn" or m.startswith("sklearn.") for m in sys.modules))

    # Extra 24. Orphan return NPZ & stray NPZ rejected while diagnostic stay NPZ accounted without opening
    def test_24_orphan_npz_rejected_and_stay_accounted(self):
        troot, fx = self._make_env()
        rep = self._run(troot, fx)
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["checks"]["peek_npz"]["diagnostic_stay_npz_referenced_not_opened_count"], 1)
        self.assertEqual(rep["checks"]["peek_npz"]["orphan_file_count"], 0)
        self.assertEqual(rep["checks"]["peek_npz"]["unreferenced_file_count"], 0)

        np.savez(troot / p2.NAT_PEEK_DIR / "orphan_c0_s0_t10_return.npz", x=np.zeros((1,), dtype=np.float64))
        rep2 = self._run(troot, fx)
        self.assertFalse(rep2["passed"])
        self.assertIn("npz:orphan_return_npz", rep2["fail_closed_reasons"])
        self.assertEqual(rep2["checks"]["peek_npz"]["orphan_file_count"], 1)

    # Extra 25. Non-continuous candidate index & filename mismatch rejected
    def test_25_non_continuous_index_and_filename_mismatch(self):
        troot, fx = self._make_env()
        first_atom = sorted((troot / p2.NAT_CAND_DIR).glob("*.json"))[0]
        obj = json.loads(first_atom.read_text(encoding="utf-8"))
        obj["candidate"]["natural_candidate_index"] = 5
        first_atom.write_text(json.dumps(obj), encoding="utf-8")

        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("workset:non_continuous_natural_candidate_index", rep["fail_closed_reasons"])

    # Extra 26. Non-empty CUDA_VISIBLE_DEVICES fails closed before reading real data and writes structured JSON
    def test_26_cuda_visible_devices_nonempty_fails_closed(self):
        troot, fx = self._make_env()
        out_path = troot / p2.P2_OUT_PATH
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            rep = self._run(troot, fx, out_path=out_path)
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["failure_stage"], "env_and_runtime")
        self.assertIn("cuda_visible_devices_not_empty", rep["fail_closed_reasons"])
        self.assertTrue(out_path.is_file())
        disk = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertFalse(disk["passed"])
        self.assertEqual(disk["failure_stage"], "env_and_runtime")

    # Extra 27. Zero-candidate chain coverage and data-file source binding
    def test_27_zero_candidate_chain_is_checked_and_bound(self):
        troot, fx = self._make_env()
        rep = self._run(troot, fx)
        self.assertTrue(rep["passed"], rep["fail_closed_reasons"])
        history = rep["checks"]["history_chains"]
        self.assertEqual(history["expected_chain_count"], 4)
        self.assertEqual(history["zero_candidate_chain_count"], 1)
        self.assertEqual(history["zero_candidate_chains_checked"], 1)
        source_paths = {entry["path"] for entry in rep["source_digest"]["files"]}
        self.assertIn("outputs/gate1a_287/chains/chain_zero_003.json", source_paths)
        self.assertIn("outputs/gate1b_natural_100/candidates/chain_nat_000_s0_t30.json", source_paths)
        self.assertIn("outputs/gate1b_natural_100/peek_obs/chain_nat_000_s0_t30_return.npz", source_paths)

    # Extra 28. A wrong but approved-directory NPZ reference must fail closed
    def test_28_npz_filename_and_directory_binding(self):
        troot, fx = self._make_env()
        nat_atom = sorted((troot / p2.NAT_CAND_DIR).glob("*.json"))[0]
        obj = json.loads(nat_atom.read_text(encoding="utf-8"))
        key = nat_atom.stem
        obj["expansion"]["arms"]["shared_peek_prefix"]["peek_obs_files"]["npz"] = str(
            troot / p2.NAT_PEEK_DIR / f"{key}_wrong.npz"
        )
        nat_atom.write_text(json.dumps(obj), encoding="utf-8")
        lines = []
        for raw in (troot / p2.ASSET_INDEX_PATH).read_text(encoding="utf-8").splitlines():
            row = json.loads(raw)
            if row["key"] == key:
                row["atom_sha256"] = p2._sha256(nat_atom)
            lines.append(json.dumps(row, sort_keys=True))
        (troot / p2.ASSET_INDEX_PATH).write_text("\n".join(lines) + "\n", encoding="utf-8")
        rep = self._run(troot, fx)
        self.assertFalse(rep["passed"])
        self.assertIn("npz:npz_filename_mismatch", rep["fail_closed_reasons"])

        troot2, fx2 = self._make_env()
        nat_atom2 = sorted((troot2 / p2.NAT_CAND_DIR).glob("*.json"))[0]
        obj2 = json.loads(nat_atom2.read_text(encoding="utf-8"))
        key2 = nat_atom2.stem
        directed_npz = sorted((troot2 / p2.DIR_PEEK_DIR).glob("*_return.npz"))[0]
        obj2["expansion"]["arms"]["shared_peek_prefix"]["peek_obs_files"]["npz"] = str(directed_npz)
        nat_atom2.write_text(json.dumps(obj2), encoding="utf-8")
        lines2 = []
        for raw in (troot2 / p2.ASSET_INDEX_PATH).read_text(encoding="utf-8").splitlines():
            row = json.loads(raw)
            if row["key"] == key2:
                row["atom_sha256"] = p2._sha256(nat_atom2)
            lines2.append(json.dumps(row, sort_keys=True))
        (troot2 / p2.ASSET_INDEX_PATH).write_text("\n".join(lines2) + "\n", encoding="utf-8")
        rep2 = self._run(troot2, fx2)
        self.assertFalse(rep2["passed"])
        self.assertIn("npz:npz_source_directory_mismatch", rep2["fail_closed_reasons"])


if __name__ == "__main__":
    unittest.main()
