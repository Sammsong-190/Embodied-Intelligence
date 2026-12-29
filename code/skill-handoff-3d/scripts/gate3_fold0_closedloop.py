#!/usr/bin/env python3
"""Gate 3 Fold-0 closed-loop entrypoint."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "scripts", ROOT / "src", ROOT):
    text = str(extra)
    if text not in sys.path:
        sys.path.insert(0, text)

OUT = ROOT / "outputs/gate3_fold0_closedloop"


def cpu_gate0() -> dict:
    from gate3_closedloop.isolation import assert_train_eval_disjoint, load_fold_plan
    from gate3_closedloop.models import (MODEL_DIR, fit_fold0_family, load_bundle,
                                        parity_against_archive, save_bundle)
    from gate3_closedloop.tau_select import select_tau_star, select_first_crossing

    plan = load_fold_plan()
    assert_train_eval_disjoint(plan["train_chains"], plan["fold0"])
    reports = {}
    saved = {}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gate3_gate0_", dir=MODEL_DIR) as tmpdir:
        for family, name in (("lr", "fold0_no_peek_lr"), ("hgb", "fold0_no_peek_hgb")):
            bundle = fit_fold0_family(family, plan)
            saved[name] = save_bundle(bundle, name, directory=tmpdir)
            reloaded = load_bundle(name, saved[name]["sha256"], directory=tmpdir)
            reports[family] = parity_against_archive(reloaded, plan)
            if not reports[family]["passed"]:
                raise RuntimeError(f"parity failed for {family}: {reports[family]}")
        candidate_tau = select_tau_star(plan)
        tau = select_first_crossing(plan)
        # Publish exactly the round-tripped bytes. The gate JSON binds their hashes.
        for name, metadata in saved.items():
            dest = MODEL_DIR / (name + ".pkl")
            os.replace(Path(tmpdir) / dest.name, dest)
            metadata["path"] = str(dest.relative_to(ROOT))
            load_bundle(name, metadata["sha256"])
    payload = {
        "passed": True,
        "fold0_n": len(plan["fold0"]),
        "train_eval_disjoint": True,
        "parity": reports,
        "models": saved,
        "tau_candidate_only": candidate_tau,
        "tau_star": tau,
        "matrix": MATRIX,
        "parity_max_abs_diff": reports["lr"]["max_abs_diff"],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    from gate3_closedloop.runtime import atomic_write
    atomic_write(OUT / "gate0_parity.json", payload)
    print(json.dumps({"passed": True, "parity_max_abs_diff": payload["parity_max_abs_diff"], "tau_star": tau["tau_star"], "candidate_only": candidate_tau["tau_star"]}, indent=2))
    return payload


MATRIX = ["arm1_lr", "arm2_hgb", "arm3_direct2_lr", "arm4_tau0.65"]
REFERENCE = "reference_1a_2"
ALIGN = "align_197_tau088"
BASELINE = "baseline_197_tau088"
SMOKES = (REFERENCE, ALIGN, "smoke_lr")
ORDER = list(SMOKES) + [BASELINE] + MATRIX
RUNS = OUT / "runs_197"


def _require_gpu3():
    import fcntl
    import gate1a_287 as g1
    from gate3_closedloop.deployment import DEVICE
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != DEVICE["uuid"] or os.getenv("SKILL3D_GPU_INDEX") != "3"
            or os.getenv("GATE3_SHARED_LOCK_FD") != "9"
            or not os.path.samefile("/proc/self/fd/9", ROOT / "logs/gpu3.lock")):
        raise RuntimeError("use scripts/run_gate3_shared_gpu3.sh")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = g1.nvml_snapshot("3")
    if (identity["uuid"] != DEVICE["uuid"] or identity["pci_bus_id"] != DEVICE["pci"]
            or identity["memory_free_mib"] < 8192):
        raise RuntimeError(f"GPU 3 identity or memory mismatch {identity}")
    return identity


def _load_runtime(chain_ids, reference=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    import gate1a_287 as g1
    from gate1b_real_loop import SharedDetectorBundle
    from skill_handoff_3d import worker_session
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from smoke_flower_calvin import _enable_deterministic, load_annotations, val_transforms, _official_state

    _enable_deterministic()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU 3 is not the only visible CUDA device")
    torch.cuda.reset_peak_memory_stats()
    worker_session.WORKER = ROOT / "scripts/gate3_closedloop/deferred_worker.py"
    config, train, natural, directed, union = g1.load_sets()
    g1.validate_source(config)
    calls = []
    _force_local_from_pretrained(AutoProcessor, calls)
    _force_local_from_pretrained(AutoModelForCausalLM, calls)
    model, _ = build_cpu_flower(load_local_paths(), calls)
    model = model.to("cuda:0").eval()
    torch.cuda.synchronize()
    official, _ = val_transforms()
    annotations = load_annotations()
    policy = g1.GatePolicy(model)
    if reference:
        shared = g1.SharedDetector(g1.MODEL_PATH, "cuda:0", threading.Lock())
        tau = shared.inner.tau
    else:
        shared = SharedDetectorBundle(g1.MODEL_PATH, "cuda:0", threading.Lock())
        tau = shared.tau
    if tau != .88:
        raise RuntimeError("detector tau drift")
    ordered = sorted(union)
    chain_index = {cid: int(train[cid].get("manifest_index", ordered.index(cid))) for cid in chain_ids}
    reset_states = {cid: _official_state(train[cid]) for cid in chain_ids}
    return {
        "train": train, "natural": natural, "directed": directed, "policy": policy,
        "official": official, "annotations": annotations, "shared": shared,
        "chain_index": chain_index, "reset_states": reset_states, "torch": torch,
    }


def _scorer(arm, gate0):
    from gate3_closedloop.models import load_bundle
    from gate3_closedloop.contract import DIRECT_ARMS
    from gate3_closedloop.scorers import DetectorThresholdScorer, TabularDirect3Scorer

    if arm in (ALIGN, "arm4_tau0.65"):
        return DetectorThresholdScorer(.88 if arm == ALIGN else .65), DIRECT_ARMS[:2]
    if arm not in ("arm1_lr", "arm2_hgb", "arm3_direct2_lr", "smoke_lr"):
        raise RuntimeError(f"unknown arm {arm}")
    name = "fold0_no_peek_hgb" if arm == "arm2_hgb" else "fold0_no_peek_lr"
    bundle = load_bundle(name, gate0["models"][name]["sha256"])
    allowed = DIRECT_ARMS[:2] if arm == "arm3_direct2_lr" else DIRECT_ARMS
    return TabularDirect3Scorer(bundle, allowed), allowed


def source_revision():
    # The GPU host only receives a manifest-bound subset of a clean source tree.
    from gate3_closedloop.deployment import MANIFEST, verify, sha256
    data = verify()
    if sha256(MANIFEST) != os.environ.get("GATE3_DEPLOY_SHA"):
        raise RuntimeError("deployment manifest changed")
    return data["git_revision"]


def validate_prerequisites(arm, ids, plan, rev):
    from gate3_closedloop.isolation import smoke_ids
    from gate3_closedloop.deployment import DEVICE
    if arm not in ORDER or sorted(ids) != sorted(smoke_ids(plan) if arm in SMOKES else plan["fold0"]):
        raise RuntimeError("invalid arm or chain set")
    gate0 = json.loads((OUT / "gate0_parity.json").read_text())
    if (gate0["passed"] is not True or gate0["fold0_n"] != 59 or not gate0["train_eval_disjoint"]
            or gate0["matrix"] != MATRIX or gate0["tau_star"]["tau_star"] != .65
            or not 0 <= gate0["parity_max_abs_diff"] < 1e-6):
        raise RuntimeError("Gate 0 did not pass")
    for family in ("lr", "hgb"):
        p = gate0["parity"][family]
        if not p["passed"] or not p["online_records_equal"] or p["n_fold0_candidates"] != 181 or p["action_mismatch"]:
            raise RuntimeError("Gate 0 parity missing")
    for previous in ORDER[:ORDER.index(arm)]:
        folder = OUT / "runs_197" / previous
        evidence = json.loads((folder / "summary.json").read_text())
        wrapper = json.loads((folder / "wrapper.json").read_text())
        expected = smoke_ids(plan) if previous in SMOKES else plan["fold0"]
        if (evidence["arm"] != previous or evidence["git_revision"] != rev or not evidence["passed"]
                or evidence["oracle_online_reads"] or evidence["code_dirty"] or evidence["errors"]
                or evidence["chain_ids"] != sorted(expected) or wrapper["exit"] != 0 or wrapper["git_revision"] != rev
                or evidence["gpu"]["uuid"] != DEVICE["uuid"] or evidence["gpu"]["pci_bus_id"] != DEVICE["pci"]
                or evidence["deployment_sha256"] != os.environ["GATE3_DEPLOY_SHA"]
                or wrapper["deployment_sha256"] != evidence["deployment_sha256"]
                or wrapper["arm"] != previous or wrapper["holder_before"] or wrapper["holder_after"]):
            raise RuntimeError(f"gate not passed at this revision: {previous}")
        if (set(evidence["record_sha256"]) != set(expected) or evidence["gate_dev_opened"]
                or evidence["locked_test_opened"] or evidence["n"] != len(expected)):
            raise RuntimeError("incomplete predecessor evidence")
        if previous == BASELINE and (len(evidence["alignment"]) != 2 or
                not all(c["passed"] for c in evidence["alignment"])):
            raise RuntimeError("same-card baseline replay checks missing")
        if previous == ALIGN and (len(evidence["alignment"]) != 2 or
                not all(check["passed"] for check in evidence["alignment"])):
            raise RuntimeError("two-chain alignment missing")
        if previous == "smoke_lr" and not evidence["snapshots_verified"]:
            raise RuntimeError("LR snapshots missing")
        if previous in MATRIX + ["smoke_lr", ALIGN] and evidence["prefix_checks"] != len(expected):
            raise RuntimeError("missing common-prefix verification")
    return gate0


def read_checked(arm, cid):
    from gate3_closedloop.deployment import sha256
    directory = RUNS / arm
    meta = json.loads((directory / "summary.json").read_text())
    path = directory / (cid + ".json")
    if (meta["deployment_sha256"] != os.environ["GATE3_DEPLOY_SHA"] or
            sha256(path) != meta["record_sha256"][cid]):
        raise RuntimeError("predecessor record drift")
    value = json.loads(path.read_text())
    if value["arm"] != arm or value["chain_id"] != cid or value["git_revision"] != meta["git_revision"]:
        raise RuntimeError("predecessor pairing mismatch")
    return value


def run_gpu(arm, chain_ids, out_dir, workers, dump_snapshots):
    import time
    from gate3_closedloop.isolation import load_fold_plan
    from gate3_closedloop.runtime import Pool, atomic_write, compare_alignment, run_chain
    from gate3_closedloop.reference_1a import run_reference
    from gate3_closedloop.threshold_audit import audit_threshold, compare_prefix, compare_repeat
    from gate3_closedloop.deployment import sha256
    from gate3_closedloop.isolation import smoke_ids
    from skill_handoff_3d import worker_session

    worker_session.WORKER = ROOT / "scripts/gate3_closedloop/deferred_worker.py"
    start = time.perf_counter()
    rev = source_revision()
    plan = load_fold_plan()
    gate0 = validate_prerequisites(arm, chain_ids, plan, rev)
    if workers not in range(1, 5) or not dump_snapshots:
        raise RuntimeError("expected 1..4 workers and verified snapshots")
    if any(out_dir.glob("*.json")):
        raise RuntimeError("existing arm evidence")
    reference = arm in (REFERENCE, BASELINE)
    if not reference:
        scorer, allowed = _scorer(arm, gate0)
    smoke = smoke_ids(plan)
    identity = _require_gpu3()
    ctx = _load_runtime(chain_ids, reference=reference)
    load_s = time.perf_counter() - start
    print(f"{arm} loaded in {load_s:.1f}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, checks = {}, []
    lock = threading.Lock()
    pool = Pool(min(workers, len(chain_ids)))

    def one(cid):
        if reference:
            rec = run_reference(ctx, cid, arm, arm == REFERENCE, pool.cancel)
        else:
            rec = run_chain(
                ctx["train"][cid], ctx["chain_index"][cid], ctx["reset_states"][cid],
                ctx["policy"], ctx["official"], ctx["annotations"], ctx["shared"].make_branch(),
                scorer, allowed, arm, dump_snapshots, ctx["natural"], ctx["directed"], pool.cancel,
            )
        rec["git_revision"] = rev
        path = out_dir / f"{cid}.json"
        try:
            if (rec["oracle_online_reads"] != 0 or not rec["sealed"] or rec["worker_exit"] != 0
                    or len(rec["attribution"]["counts"]) != 4):
                raise RuntimeError("rollout integrity failure")
            if reference or arm == ALIGN or arm == "arm4_tau0.65":
                rec["first_crossing_audit"] = audit_threshold(rec, .65 if arm == "arm4_tau0.65" else .88)
            if arm != REFERENCE and (not reference or cid in smoke):
                ref = read_checked(REFERENCE if arm in SMOKES or arm == BASELINE else BASELINE, cid)
                rec["prefix_check"] = compare_prefix(rec, ref, strict=arm in (ALIGN, BASELINE))
                if arm in (ALIGN, BASELINE):
                    check = dict(chain_id=cid, **compare_alignment(rec, ref))
                    if arm == BASELINE:
                        other = read_checked(ALIGN, cid)
                        check["versus_gate3"] = compare_prefix(other, rec, strict=True)
                    if not check["passed"]:
                        raise RuntimeError(f"alignment failed: {check}")
                    with lock:
                        checks.append(check)
                if arm == "arm1_lr" and cid in smoke:
                    rec["lr_repeat"] = compare_repeat(rec, read_checked("smoke_lr", cid))
            queries = sum(int(d["queried"]) for s in rec["subtasks"] for d in s.get("decisions", []))
            if rec["snapshots_verified"] != queries:
                raise RuntimeError("missing on-policy snapshot")
            for s in rec["subtasks"]:
                for r in s.get("repair_events", []):
                    if (not r["cache_cleared"] or not r["rearmed"] or len(r["retreat_bits"]) != 4 or
                            r["first_resampled_idx"] != r["discarded_chunk_idx"] + 1):
                        raise RuntimeError("incomplete repair reset")
        finally:
            atomic_write(path, rec)
        with lock:
            records[cid] = rec
            print(f"gate3 {arm} done {len(records)}/{len(chain_ids)} {cid}", flush=True)

    if arm in (BASELINE, "arm1_lr"):
        # Force both repeated chains into the first genuine four-worker wave.
        rest = [c for c in chain_ids if c not in smoke]
        errors = pool.run(smoke + rest[:2], one)
        if not errors:
            errors = pool.run(rest[2:], one)
    else:
        errors = pool.run(list(chain_ids), one)
    if arm in (ALIGN, BASELINE) and sorted(v["chain_id"] for v in checks) != sorted(smoke):
        errors.append("missing paired alignment check")
    snapshots = sum(r["snapshots_verified"] for r in records.values())
    if arm == "smoke_lr" and not snapshots:
        errors.append("LR smoke made no query")
    if source_revision() != rev:
        errors.append("revision changed during rollout")
    torch = ctx["torch"]
    identity.update(name=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                    torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    deterministic=torch.are_deterministic_algorithms_enabled(), tf32=torch.backends.cuda.matmul.allow_tf32)
    summary = dict(arm=arm, n=len(records), errors=errors, gpu=identity, chain_ids=sorted(records),
                   comparison="same_gpu_independent_1a", historical_alignment="failed_preserved",
                   record_sha256={c: sha256(out_dir / (c + ".json")) for c in records},
                   prefix_checks=sum("prefix_check" in r for r in records.values()),
                   repeat_checks=sum("lr_repeat" in r for r in records.values()),
                   deployment_sha256=os.environ["GATE3_DEPLOY_SHA"], source_check="clean_git_export_verified",
                   device_index=3, target="10.28.0.197", workers=pool.n,
                   passed=not errors and len(records) == len(chain_ids), git_revision=rev, code_dirty=False,
                   gate_dev_opened=False, locked_test_opened=False, oracle_online_reads=sum(
                       r["oracle_online_reads"] for r in records.values()), snapshots_verified=snapshots,
                   elapsed_seconds=time.perf_counter() - start, load_seconds=load_s, alignment=checks,
                   peak_reserved_mib=ctx["torch"].cuda.max_memory_reserved() / 2**20)
    atomic_write(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["passed"] else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-gate0", action="store_true")
    parser.add_argument("--gpu-arm")
    parser.add_argument("--chains", default="")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dump-snapshots", action="store_true")
    parser.add_argument("--dump-visual-at-blocks", default="")
    parser.add_argument("--probe-t0", action="store_true")
    args = parser.parse_args()
    if args.dump_visual_at_blocks:
        raise SystemExit("dump-visual-at-blocks is reserved; this sprint does not run the 287-chain backfill")
    if args.probe_t0:
        from gate3_closedloop.probe_t0 import probe
        print(json.dumps(probe(), indent=2, sort_keys=True))
        return 0
    if args.cpu_gate0:
        cpu_gate0()
        return 0
    if args.gpu_arm:
        from gate3_closedloop.isolation import load_fold_plan, smoke_ids
        plan = load_fold_plan()
        if args.chains:
            chain_ids = [item for item in args.chains.split(",") if item]
        else:
            chain_ids = smoke_ids(plan) if args.gpu_arm in SMOKES else list(plan["fold0"])
        out_dir = OUT / "runs_197" / args.gpu_arm
        return run_gpu(args.gpu_arm, chain_ids, out_dir, args.workers, args.dump_snapshots)
    raise SystemExit("specify --cpu-gate0, --gpu-arm, or --probe-t0")


if __name__ == "__main__":
    raise SystemExit(main())
