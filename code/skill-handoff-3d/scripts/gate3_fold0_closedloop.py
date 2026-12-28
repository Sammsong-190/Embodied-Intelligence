#!/usr/bin/env python3
"""Gate 3 Fold-0 closed-loop entrypoint."""
from __future__ import annotations

import argparse
import json
import os
import sys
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
    from gate3_closedloop.models import fit_fold0_family, parity_against_archive, save_bundle
    from gate3_closedloop.tau_select import select_tau_star

    plan = load_fold_plan()
    assert_train_eval_disjoint(plan["train_chains"], plan["fold0"])
    reports = {}
    saved = {}
    for family, name in (("lr", "fold0_no_peek_lr"), ("hgb", "fold0_no_peek_hgb")):
        bundle = fit_fold0_family(family, plan)
        saved[name] = save_bundle(bundle, name)
        reports[family] = parity_against_archive(bundle, plan)
        if not reports[family]["passed"]:
            raise RuntimeError(f"parity failed for {family}: {reports[family]}")
    tau = select_tau_star(plan)
    payload = {
        "passed": True,
        "fold0_n": len(plan["fold0"]),
        "train_eval_disjoint": True,
        "parity": reports,
        "models": saved,
        "tau_star": tau,
        "parity_max_abs_diff": reports["lr"]["max_abs_diff"],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate0_parity.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"passed": True, "parity_max_abs_diff": payload["parity_max_abs_diff"], "tau_star": tau["tau_star"], "run_arm4": tau["run_arm4"]}, indent=2))
    return payload


def _require_gpu3():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise RuntimeError("use scripts/run_on_gpu3.sh")


def _load_runtime():
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    import gate1a_287 as g1
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from smoke_flower_calvin import _enable_deterministic, load_annotations, val_transforms, _official_state

    _enable_deterministic()
    torch.cuda.reset_peak_memory_stats()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU 3 is not the only visible CUDA device")
    identity = g1.nvml_snapshot()
    if identity["uuid"] != g1.GPU_UUID or identity["pci_bus_id"] != g1.GPU_PCI:
        raise RuntimeError(f"GPU identity mismatch {identity}")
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
    shared = g1.SharedDetector(g1.MODEL_PATH, "cuda:0", threading.Lock())
    ordered = sorted(union)
    chain_index = {cid: int(train[cid].get("manifest_index", i)) for i, cid in enumerate(ordered)}
    reset_states = {cid: _official_state(train[cid]) for cid in ordered}
    return {
        "g1": g1, "train": train, "natural": natural, "directed": directed,
        "policy": policy, "official": official, "annotations": annotations,
        "shared": shared, "chain_index": chain_index, "reset_states": reset_states,
        "identity": identity,
    }


def _scorer(arm: str):
    from gate3_closedloop.models import load_bundle
    from gate3_closedloop.scorers import DetectorThresholdScorer, TabularDirect3Scorer

    if arm == "align_tau088":
        return DetectorThresholdScorer(0.88), ("direct_continue", "direct_handoff", "direct_repair")
    if arm == "arm1_lr":
        return TabularDirect3Scorer(load_bundle("fold0_no_peek_lr")), ("direct_continue", "direct_handoff", "direct_repair")
    if arm == "arm2_hgb":
        return TabularDirect3Scorer(load_bundle("fold0_no_peek_hgb")), ("direct_continue", "direct_handoff", "direct_repair")
    if arm == "arm3_direct2_lr":
        allowed = ("direct_continue", "direct_handoff")
        return TabularDirect3Scorer(load_bundle("fold0_no_peek_lr"), allowed_arms=allowed), allowed
    if arm.startswith("arm4_tau"):
        tau = float(arm.split("arm4_tau", 1)[1])
        return DetectorThresholdScorer(tau), ("direct_continue", "direct_handoff")
    if arm == "smoke_lr":
        return TabularDirect3Scorer(load_bundle("fold0_no_peek_lr")), ("direct_continue", "direct_handoff", "direct_repair")
    raise RuntimeError(f"unknown arm {arm}")


def run_gpu(arm: str, chain_ids, out_dir: Path, workers: int, dump_snapshots: bool) -> int:
    _require_gpu3()
    from gate3_closedloop.isolation import load_fold_plan
    from gate3_closedloop.runtime import Pool, atomic_write, compare_alignment, run_chain

    plan = load_fold_plan()
    if arm not in {"align_tau088", "smoke_lr"}:
        if sorted(chain_ids) != plan["fold0"]:
            raise RuntimeError("Gate 2 evaluation set is not exactly Fold-0")
    for cid in chain_ids:
        if cid not in set(plan["fold0"]):
            raise RuntimeError(f"chain outside Fold-0: {cid}")
    ctx = _load_runtime()
    scorer, allowed = _scorer(arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    lock = threading.Lock()

    def one(cid):
        rec = run_chain(
            ctx["train"][cid], ctx["chain_index"][cid], ctx["reset_states"][cid],
            ctx["policy"], ctx["official"], ctx["annotations"], ctx["shared"].new_state(),
            scorer, allowed, arm, dump_snapshots, ctx["natural"], ctx["directed"],
        )
        atomic_write(out_dir / f"{cid}.json", rec)
        with lock:
            records[cid] = rec
        print(f"gate3 {arm} done {len(records)}/{len(chain_ids)} {cid}", flush=True)

    pool = Pool(workers)
    errors = pool.run(list(chain_ids), one)
    summary = {"arm": arm, "n": len(records), "errors": errors, "gpu": ctx["identity"], "passed": not errors and len(records) == len(chain_ids)}
    if arm == "align_tau088":
        checks = []
        for cid in chain_ids:
            archived = json.loads((ROOT / "outputs/gate1a_287/chains" / f"{cid}.json").read_text(encoding="utf-8"))
            checks.append({"chain_id": cid, **compare_alignment(records[cid], archived)})
        summary["alignment"] = checks
        summary["passed"] = summary["passed"] and all(item["passed"] for item in checks)
    atomic_write(out_dir / "summary.json", summary)
    print(json.dumps({"passed": summary["passed"], "arm": arm, "n": len(records)}, indent=2))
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
        from gate3_closedloop.isolation import load_fold_plan
        plan = load_fold_plan()
        if args.chains:
            chain_ids = [item for item in args.chains.split(",") if item]
        else:
            chain_ids = list(plan["fold0"])
        out_dir = OUT / "runs" / args.gpu_arm
        return run_gpu(args.gpu_arm, chain_ids, out_dir, args.workers, args.dump_snapshots)
    raise SystemExit("specify --cpu-gate0, --gpu-arm, or --probe-t0")


if __name__ == "__main__":
    raise SystemExit(main())
