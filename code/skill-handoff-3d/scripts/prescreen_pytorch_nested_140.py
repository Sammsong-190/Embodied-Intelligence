#!/usr/bin/env python3
"""Strict nested chain-grouped 5-fold CV on 140 development chains (0..79 + 100..159)
for GPU 2 PyTorch nonlinear spatial + causal temporal completion detectors.

- Exact same 140 development chains and 5 outer folds (dev[i::5]) as
  scripts/prescreen_spatial_v3_nested_140.py for apples-to-apples comparison.
- Never reads historical-used chains 80..99 or sealed holdout 160..199.
- Enforces K=10 boundary clock, m=1 primary protocol, zero extra Florence forwards,
  strict causality (output at k independent of >k), and privileged invariance = 0.0.
- Supports --cpu-precheck (CUDA_VISIBLE_DEVICES="") and --run-gpu (via run_on_gpu2.sh).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
FLOWER_ROOT = Path("/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
OUT_DIR = ROOT / "outputs" / "calib_100_199" / "spatial_pt_nested_140"
EXPECTED_GPU_UUID = "GPU-3da2d8bd-25d0-349b-f88c-da4e93c7b230"
EXPECTED_GPU_PCI = "00000000:38:00.0"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(FLOWER_ROOT))

HP_GRID = (
    {"weight_decay": 1e-2, "dropout": 0.25, "lr": 1.5e-3},
    {"weight_decay": 3e-2, "dropout": 0.25, "lr": 1.5e-3},
    {"weight_decay": 1e-2, "dropout": 0.35, "lr": 1.5e-3},
    {"weight_decay": 3e-2, "dropout": 0.35, "lr": 1.5e-3},
)

TAU_GRID = [round(i / 100.0, 2) for i in range(1, 100)] + [0.992, 0.995, 0.998]


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seed_everything_strict(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def _gpu_identity_check() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in --run-gpu mode")
    out = subprocess.check_output(
        ["nvidia-smi", "--id=2", "--query-gpu=uuid,pci.bus_id,memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    uuid, pci = parts[0], parts[1]
    if uuid != EXPECTED_GPU_UUID or pci != EXPECTED_GPU_PCI:
        raise RuntimeError(f"GPU 2 mismatch: {uuid} / {pci}")
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_name": props.name,
        "physical_gpu_uuid": uuid,
        "physical_gpu_pci": pci,
        "nvml_used_mib_at_start": int(parts[2]),
        "nvml_free_mib_at_start": int(parts[3]),
    }


def _select_strict_cap_m1(segments, probs_map: dict, fs_cap: float) -> dict:
    """Select tau (m=1) strictly respecting fs <= fs_cap (never falls back to 10%)."""
    from train_eval_completion_detector import _score_with_probs

    cands = [_score_with_probs(segments, probs_map, tau, 1) for tau in TAU_GRID]
    feas = [c for c in cands if c["false_switch_rate"] <= fs_cap]
    if feas:
        best = max(
            feas,
            key=lambda c: (
                c["recall_rate"],
                -c["false_switch_rate"],
                -(c["delay_median"] if c["delay_median"] is not None else 1e9),
                c["tau"],
            ),
        )
        return {"selected": best, "feasible": True, "fs_cap": fs_cap}
    # If infeasible even at highest tau, pick lowest fs then highest recall
    best = min(cands, key=lambda c: (c["false_switch_rate"], -c["recall_rate"], -c["tau"]))
    return {"selected": best, "feasible": False, "fs_cap": fs_cap}


def _diagnostic_pareto_fine(segments, probs_map: dict) -> dict:
    from train_eval_completion_detector import _score_with_probs

    out = {}
    for m in (1, 2):
        cands = [_score_with_probs(segments, probs_map, tau, m) for tau in TAU_GRID]
        rows = {}
        for lim in (0.025, 0.030, 0.035, 0.040, 0.050, 0.080):
            feas = [c for c in cands if c["false_switch_rate"] <= lim]
            if feas:
                best = max(
                    feas,
                    key=lambda c: (
                        c["recall_rate"],
                        -c["false_switch_rate"],
                        -(c["delay_median"] if c["delay_median"] is not None else 1e9),
                        c["tau"],
                    ),
                )
                rows[f"fs<={lim:.3f}"] = {
                    "tau": best["tau"],
                    "fs": round(best["false_switch_rate"], 4),
                    "fs_frac": f"{best[false_switch_numer]}/{best[false_switch_denom]}",
                    "rec": round(best["recall_rate"], 4),
                    "rec_frac": f"{best[recall_numer]}/{best[recall_denom]}",
                    "med": best["delay_median"],
                    "p90": best["delay_p90"],
                }
            else:
                rows[f"fs<={lim:.3f}"] = None
        out[f"m={m}"] = rows
    return out


def _fit_predict_one_seed(
    fit_feats: list[dict[str, np.ndarray]],
    fit_targets: list[np.ndarray],
    val_feats: list[dict[str, np.ndarray]],
    val_segs: list[dict],
    *,
    temporal_mode: str,
    loss_mode: str,
    neg_max_weight: float,
    pos_max_weight: float,
    hp: dict,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> tuple[dict, object, object]:
    from skill_handoff_3d.spatial_temporal_net import (
        FeatureStandardizer,
        SpatialTemporalCompletionNet,
        collate_segments,
        compute_segment_loss,
    )

    _seed_everything_strict(seed)
    std = FeatureStandardizer.fit(fit_feats)
    fit_norm = [std.transform_segment(f) for f in fit_feats]
    val_norm = [std.transform_segment(f) for f in val_feats]

    low_dim = fit_norm[0]["low_dim"].shape[1]
    vis_dim = fit_norm[0]["visual"].shape[1]
    lang_dim = fit_norm[0]["lang"].shape[0]

    model = SpatialTemporalCompletionNet(
        low_dim=low_dim,
        vis_dim=vis_dim,
        lang_dim=lang_dim,
        hidden_dim=128,
        dropout=float(hp["dropout"]),
        vis_dropout=0.45,
        temporal_mode=temporal_mode,
    ).to(device)

    train_batch_all = collate_segments(fit_norm, fit_targets, device)
    val_batch = collate_segments(val_norm, None, device)
    n_fit = len(fit_norm)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(hp["lr"]),
        weight_decay=float(hp["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    g = torch.Generator(device="cpu")
    g.manual_seed(seed * 997 + 17)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_fit, generator=g).to(device)
        for start in range(0, n_fit, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                train_batch_all["visual"][idx],
                train_batch_all["static_map"][idx],
                train_batch_all["gripper_map"][idx],
                train_batch_all["low_dim"][idx],
                train_batch_all["lang"][idx],
            )
            loss = compute_segment_loss(
                logits,
                train_batch_all["targets"][idx],
                train_batch_all["mask"][idx],
                loss_mode=loss_mode,
                neg_max_weight=neg_max_weight,
                pos_max_weight=pos_max_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(
            val_batch["visual"],
            val_batch["static_map"],
            val_batch["gripper_map"],
            val_batch["low_dim"],
            val_batch["lang"],
        )
        val_probs = torch.sigmoid(val_logits).cpu().numpy()

    probs_map = {}
    for seg, p_arr in zip(val_segs, val_probs):
        for i, row in enumerate(seg["rows"]):
            val = float(p_arr[i])
            if not np.isfinite(val):
                raise RuntimeError("non-finite predicted probability")
            probs_map[(row["chain_id"], row["id"])] = val
    return probs_map, model, std


def _fit_predict_ensemble(
    fit_feats,
    fit_targets,
    val_feats,
    val_segs,
    *,
    seeds: tuple[int, ...],
    **kwargs,
) -> tuple[dict, list, list]:
    acc = defaultdict(float)
    models, stds = [], []
    for sd in seeds:
        pmap, model, std = _fit_predict_one_seed(fit_feats, fit_targets, val_feats, val_segs, seed=sd, **kwargs)
        for k, v in pmap.items():
            acc[k] += v / float(len(seeds))
        models.append(model)
        stds.append(std)
    return dict(acc), models, stds


def _run_nested_candidate(
    spec: dict,
    segments: list[dict],
    seg_feats: list[dict[str, np.ndarray]],
    seg_targets: list[np.ndarray],
    folds: list[list[int]],
    device: torch.device,
    epochs: int,
    batch_size: int,
) -> dict:
    from prescreen_spatial_v3_nested_140 import _score_per_segment_triggers
    from skill_handoff_3d.completion_features import iter_tau, select_operating_point
    from skill_handoff_3d.spatial_temporal_net import verify_causality_and_invariance
    from train_eval_completion_detector import _score_with_probs, _segment_log_loss

    t0 = time.perf_counter()
    name = spec["name"]
    temporal_mode = spec["temporal_mode"]
    loss_mode = spec["loss_mode"]
    neg_w = float(spec["neg_max_weight"])
    pos_w = float(spec["pos_max_weight"])
    eval_seeds = tuple(spec["eval_seeds"])
    select_by = spec["select_by"]  # "log_loss" or "rec_at_fs40"

    def _subset(chain_indices):
        chosen = set(chain_indices)
        s_sub, f_sub, t_sub = [], [], []
        for s, f, tg in zip(segments, seg_feats, seg_targets):
            if s["chain_index"] in chosen:
                s_sub.append(s)
                f_sub.append(f)
                t_sub.append(tg)
        return s_sub, f_sub, t_sub

    outer_probs = {}
    policy_names = ("strict_cap_3.0", "strict_cap_3.5", "strict_cap_4.0", "strict_cap_5.0", "legacy_op")
    seg_decisions = {p: {} for p in policy_names}
    outer_fold_logs = []

    for outer_k, outer_test_idx in enumerate(folds):
        inner_folds = [folds[j] for j in range(len(folds)) if j != outer_k]
        outer_train_idx = [i for f in inner_folds for i in f]
        ot_segs, ot_feats, ot_targets = _subset(outer_train_idx)
        ov_segs, ov_feats, _ = _subset(outer_test_idx)

        # Inner 4-fold CV strictly inside outer_train_idx to select HP (seed=0 for fast clean selection)
        best_hp = None
        best_score = None
        best_inner_probs_1seed = None
        hp_records = []

        for hp in HP_GRID:
            pmap = {}
            for ifold_idx in inner_folds:
                ifit_idx = [i for f in inner_folds if f is not ifold_idx for i in f]
                _, f_if, t_if = _subset(ifit_idx)
                s_iv, f_iv, _ = _subset(ifold_idx)
                p_iv, _, _ = _fit_predict_one_seed(
                    f_if,
                    t_if,
                    f_iv,
                    s_iv,
                    temporal_mode=temporal_mode,
                    loss_mode=loss_mode,
                    neg_max_weight=neg_w,
                    pos_max_weight=pos_w,
                    hp=hp,
                    seed=0,
                    epochs=epochs,
                    batch_size=batch_size,
                    device=device,
                )
                pmap.update(p_iv)
            ll = _segment_log_loss(ot_segs, pmap)
            op40 = _select_strict_cap_m1(ot_segs, pmap, 0.040)["selected"]
            hp_records.append({"hp": hp, "inner_ll": round(ll, 5), "inner_rec40": round(op40["recall_rate"], 4)})
            if select_by == "log_loss":
                key = (-ll, op40["recall_rate"])
            else:
                key = (op40["recall_rate"], -op40["false_switch_rate"], -ll)
            if best_score is None or key > best_score:
                best_score = key
                best_hp = hp
                best_inner_probs_1seed = pmap

        # If eval_seeds has >1 seed, compute exact multi-seed inner OOF for best_hp so tau matches ensemble distribution!
        if len(eval_seeds) > 1:
            best_inner_probs = {}
            for ifold_idx in inner_folds:
                ifit_idx = [i for f in inner_folds if f is not ifold_idx for i in f]
                _, f_if, t_if = _subset(ifit_idx)
                s_iv, f_iv, _ = _subset(ifold_idx)
                p_iv, _, _ = _fit_predict_ensemble(
                    f_if,
                    t_if,
                    f_iv,
                    s_iv,
                    seeds=eval_seeds,
                    temporal_mode=temporal_mode,
                    loss_mode=loss_mode,
                    neg_max_weight=neg_w,
                    pos_max_weight=pos_w,
                    hp=best_hp,
                    epochs=epochs,
                    batch_size=batch_size,
                    device=device,
                )
                best_inner_probs.update(p_iv)
        else:
            best_inner_probs = best_inner_probs_1seed

        # Select operating points strictly on inner OOF under all 5 policies
        picks = {}
        for pname, cap in (
            ("strict_cap_3.0", 0.030),
            ("strict_cap_3.5", 0.035),
            ("strict_cap_4.0", 0.040),
            ("strict_cap_5.0", 0.050),
        ):
            sel = _select_strict_cap_m1(ot_segs, best_inner_probs, cap)["selected"]
            picks[pname] = (float(sel["tau"]), 1, sel["false_switch_rate"], sel["recall_rate"])

        leg_cands = [_score_with_probs(ot_segs, best_inner_probs, tau, m) for m in (1, 2) for tau in iter_tau()]
        leg_op = select_operating_point(leg_cands)
        leg_sel = leg_op["selected"]
        picks["legacy_op"] = (
            float(leg_sel["tau"]),
            int(leg_sel["m"]),
            leg_sel["false_switch_rate"],
            leg_sel["recall_rate"],
        )

        # Fit on outer_train and score outer_test ONCE
        fold_probs, _, _ = _fit_predict_ensemble(
            ot_feats,
            ot_targets,
            ov_feats,
            ov_segs,
            seeds=eval_seeds,
            temporal_mode=temporal_mode,
            loss_mode=loss_mode,
            neg_max_weight=neg_w,
            pos_max_weight=pos_w,
            hp=best_hp,
            epochs=epochs,
            batch_size=batch_size,
            device=device,
        )
        outer_probs.update(fold_probs)
        for seg in ov_segs:
            skey = (seg["chain_id"], seg["subtask_idx"])
            for pname in policy_names:
                tau_p, m_p, _, _ = picks[pname]
                seg_decisions[pname][skey] = (fold_probs, tau_p, m_p)

        fold_log = {
            "outer_fold": outer_k,
            "selected_hp": best_hp,
            "hp_grid_inner": hp_records,
            "picks": {
                k: {"tau": v[0], "m": v[1], "inner_fs": round(v[2], 4), "inner_rec": round(v[3], 4)}
                for k, v in picks.items()
            },
        }
        outer_fold_logs.append(fold_log)
        p35 = picks["strict_cap_3.5"]
        p40 = picks["strict_cap_4.0"]
        print(
            f"[{name}] fold={outer_k} wd={best_hp[weight_decay]} dp={best_hp[dropout]} "
            f"cap3.5(tau={p35[0]:.2f} in_fs={p35[2]*100:.1f}% in_rec={p35[3]*100:.1f}%) "
            f"cap4.0(tau={p40[0]:.2f} in_fs={p40[2]*100:.1f}% in_rec={p40[3]*100:.1f}%)",
            flush=True,
        )

    nested_ll = _segment_log_loss(segments, outer_probs)
    nested_by_policy = {p: _score_per_segment_triggers(segments, seg_decisions[p]) for p in policy_names}
    diag_pareto = _diagnostic_pareto_fine(segments, outer_probs)

    # Causality & privileged invariance audit on a refitted model (strictly on dev segments)
    ref_hp = outer_fold_logs[0]["selected_hp"]
    _, ref_model, ref_std = _fit_predict_one_seed(
        seg_feats,
        seg_targets,
        seg_feats[:16],
        segments[:16],
        temporal_mode=temporal_mode,
        loss_mode=loss_mode,
        neg_max_weight=neg_w,
        pos_max_weight=pos_w,
        hp=ref_hp,
        seed=0,
        epochs=max(5, epochs // 4),
        batch_size=batch_size,
        device=device,
    )
    audit = verify_causality_and_invariance(ref_model, ref_std, [s["rows"] for s in segments[:16]], device)
    if not audit["passed"]:
        raise RuntimeError(f"causality/invariance audit failed for {name}: {audit}")

    return {
        "name": name,
        "spec": spec,
        "param_count": int(sum(p.numel() for p in ref_model.parameters())),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "nested_oof_log_loss": float(nested_ll),
        "nested_by_policy": nested_by_policy,
        "diagnostic_pareto_on_outer_probs": diag_pareto,
        "outer_folds": outer_fold_logs,
        "audit": audit,
        "outer_probs": {f"{k[0]}::{k[1]}": v for k, v in outer_probs.items()},
    }


def _load_dev_data():
    from prescreen_spatial_v3_nested_140 import _load_merged_segments_140
    from skill_handoff_3d.spatial_split_protocol import SPLIT_PATH, load_split_protocol, validate_actual_ids
    from skill_handoff_3d.spatial_temporal_net import extract_segment_public_features

    protocol, split_sha = load_split_protocol(SPLIT_PATH)
    segments = _load_merged_segments_140()
    actual_indices = sorted({int(s["chain_index"]) for s in segments})
    validate_actual_ids(actual_indices, protocol["development"], "development")
    # Explicitly assert zero overlap with historical 80..99 and sealed 160..199
    if set(actual_indices) & (set(protocol["historical_used"]) | set(protocol["sealed"])):
        raise RuntimeError("split leakage detected")

    seg_feats = [extract_segment_public_features(s["rows"]) for s in segments]
    seg_targets = [np.asarray([int(r["y"]) for r in s["rows"]], dtype=np.float32) for s in segments]
    folds = [protocol["development"][i::5] for i in range(5)]
    return protocol, split_sha, segments, seg_feats, seg_targets, folds


def run_cpu_precheck() -> int:
    from skill_handoff_3d.spatial_temporal_net import (
        FeatureStandardizer,
        SpatialTemporalCompletionNet,
        collate_segments,
        verify_causality_and_invariance,
    )
    from smoke_flower_calvin import _holder_pids

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU precheck must run with CUDA_VISIBLE_DEVICES=")
    if torch.cuda.is_available():
        raise RuntimeError("CUDA must be invisible in CPU precheck")

    before = list(_holder_pids())
    t0 = time.perf_counter()
    protocol, split_sha, segments, seg_feats, seg_targets, folds = _load_dev_data()
    device = torch.device("cpu")

    # Smoke fit both MLP and GRU + minimax on 24 segments for 3 epochs, test save/reload + causality + invariance
    checks = {}
    for mode, loss_m, nw, pw in (("mlp", "bce", 0.0, 0.0), ("gru", "minimax", 1.0, 0.5)):
        pmap, model, std = _fit_predict_one_seed(
            seg_feats[:24],
            seg_targets[:24],
            seg_feats[24:32],
            segments[24:32],
            temporal_mode=mode,
            loss_mode=loss_m,
            neg_max_weight=nw,
            pos_max_weight=pw,
            hp=HP_GRID[0],
            seed=0,
            epochs=3,
            batch_size=8,
            device=device,
        )
        audit = verify_causality_and_invariance(model, std, [s["rows"] for s in segments[24:32]], device)
        if not audit["passed"]:
            raise RuntimeError(f"CPU precheck audit failed ({mode}): {audit}")

        # Checkpoint save/reload bit-exactness check
        tmp_ckpt = OUT_DIR / f"_precheck_{mode}.pt"
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "std": std.stats}, tmp_ckpt)
        reloaded_blob = torch.load(tmp_ckpt, map_location="cpu", weights_only=False)
        model2 = SpatialTemporalCompletionNet(
            low_dim=seg_feats[0]["low_dim"].shape[1],
            vis_dim=seg_feats[0]["visual"].shape[1],
            lang_dim=seg_feats[0]["lang"].shape[0],
            hidden_dim=128,
            dropout=HP_GRID[0]["dropout"],
            vis_dropout=0.45,
            temporal_mode=mode,
        )
        model2.load_state_dict(reloaded_blob["state_dict"])
        model2.eval()
        std2 = FeatureStandardizer(reloaded_blob["std"])
        b_val = collate_segments([std2.transform_segment(f) for f in seg_feats[24:32]], None, device)
        with torch.no_grad():
            p2 = torch.sigmoid(model2(b_val["visual"], b_val["static_map"], b_val["gripper_map"], b_val["low_dim"], b_val["lang"])).numpy()
        max_reload_diff = 0.0
        for seg, arr in zip(segments[24:32], p2):
            for i, row in enumerate(seg["rows"]):
                max_reload_diff = max(max_reload_diff, abs(float(arr[i]) - pmap[(row["chain_id"], row["id"])]))
        tmp_ckpt.unlink(missing_ok=True)
        if max_reload_diff > 1e-7:
            raise RuntimeError(f"checkpoint reload drift {max_reload_diff}")

        checks[f"{mode}_{loss_m}"] = {
            "param_count": int(sum(p.numel() for p in model.parameters())),
            "audit": audit,
            "reload_max_abs_diff": float(max_reload_diff),
        }

    after = list(_holder_pids())
    if before != after:
        raise RuntimeError(f"holder PIDs changed during CPU precheck: {before} -> {after}")

    report = {
        "passed": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_chains": len(protocol["development"]),
        "n_segments": len(segments),
        "n_rows": sum(len(s["rows"]) for s in segments),
        "low_dim": int(seg_feats[0]["low_dim"].shape[1]),
        "vis_dim": int(seg_feats[0]["visual"].shape[1]),
        "fold_sizes": [len(f) for f in folds],
        "split_config_sha256": split_sha,
        "chains_80_99_touched": False,
        "chains_160_199_touched": False,
        "holders_before": before,
        "holders_after": after,
        "checks": checks,
    }
    _write(OUT_DIR / "cpu_precheck.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return 0


def run_gpu_benchmark(epochs: int, batch_size: int) -> int:
    from smoke_flower_calvin import code_dirty

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    gpu_info = _gpu_identity_check()
    git_rev, dirty = code_dirty()
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)

    t_all = time.perf_counter()
    protocol, split_sha, segments, seg_feats, seg_targets, folds = _load_dev_data()
    print(
        f"Loaded {len(segments)} segments ({sum(len(s[rows]) for s in segments)} rows) "
        f"from {len(protocol[development])} dev chains | low_dim={seg_feats[0][low_dim].shape[1]} | "
        f"device={gpu_info[device_name]} git={git_rev[:7]} dirty={bool(dirty)}",
        flush=True,
    )

    specs = [
        {
            "name": "pt_spatial_mlp_bce",
            "temporal_mode": "mlp",
            "loss_mode": "bce",
            "neg_max_weight": 0.0,
            "pos_max_weight": 0.0,
            "eval_seeds": (0,),
            "select_by": "log_loss",
        },
        {
            "name": "pt_spatial_gru_bce",
            "temporal_mode": "gru",
            "loss_mode": "bce",
            "neg_max_weight": 0.0,
            "pos_max_weight": 0.0,
            "eval_seeds": (0,),
            "select_by": "log_loss",
        },
        {
            "name": "pt_spatial_gru_minimax",
            "temporal_mode": "gru",
            "loss_mode": "minimax",
            "neg_max_weight": 1.0,
            "pos_max_weight": 0.5,
            "eval_seeds": (0,),
            "select_by": "rec_at_fs40",
        },
        {
            "name": "pt_spatial_gru_minimax_ens3",
            "temporal_mode": "gru",
            "loss_mode": "minimax",
            "neg_max_weight": 1.0,
            "pos_max_weight": 0.5,
            "eval_seeds": (0, 1, 2),
            "select_by": "rec_at_fs40",
        },
        {
            "name": "pt_spatial_gru_bce_ens3",
            "temporal_mode": "gru",
            "loss_mode": "bce",
            "neg_max_weight": 0.0,
            "pos_max_weight": 0.0,
            "eval_seeds": (0, 1, 2),
            "select_by": "log_loss",
        },
    ]

    results = {}
    for spec in specs:
        res = _run_nested_candidate(spec, segments, seg_feats, seg_targets, folds, device, epochs, batch_size)
        _write(OUT_DIR / f"{spec[name]}_outer_probs.json", res["outer_probs"])
        results[spec["name"]] = {k: v for k, v in res.items() if k != "outer_probs"}

    summary = {
        "protocol": "spatial-pt-nested-140-v1",
        "git_revision": git_rev,
        "git_dirty": bool(dirty),
        "dirty_files": dirty,
        "script_sha256": _sha256_file(Path(__file__)),
        "module_sha256": _sha256_file(ROOT / "src" / "skill_handoff_3d" / "spatial_temporal_net.py"),
        "split_config_sha256": split_sha,
        "n_chains": len(protocol["development"]),
        "n_segments": len(segments),
        "n_rows": sum(len(s["rows"]) for s in segments),
        "development_indices": protocol["development"],
        "historical_indices_not_read": protocol["historical_used"],
        "sealed_indices_not_read": protocol["sealed"],
        "chains_80_99_touched": False,
        "chains_160_199_touched": False,
        "nested_cv": "5 outer folds (28 chains each, dev[i::5]) x 4 inner folds (84 fit / 28 inner-val)",
        "epochs": epochs,
        "batch_size": batch_size,
        "gpu": gpu_info,
        "torch_max_memory_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2),
        "torch_max_memory_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 2),
        "total_elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "candidates": results,
    }
    _write(OUT_DIR / "nested_summary.json", summary)

    print("\n=== GPU 2 PYTORCH STRICT NESTED 5-FOLD CV SUMMARY (140 DEV CHAINS) ===", flush=True)
    for cname, c in results.items():
        print(
            f"\n{cname} (params={c[param_count]}, ll={c[nested_oof_log_loss]:.4f}, "
            f"t={c[elapsed_seconds]}s, audit_priv={c[audit][privileged_max_abs_diff]}, "
            f"audit_causal={c[audit][causal_max_abs_diff]:.2e})",
            flush=True,
        )
        for pname in ("strict_cap_3.0", "strict_cap_3.5", "strict_cap_4.0", "strict_cap_5.0", "legacy_op"):
            nm = c["nested_by_policy"][pname]
            print(
                f"  {pname:15s}: fs={nm[false_switch_rate]*100:5.2f}% ({nm[false_switch_numer]:2d}/{nm[false_switch_denom]}) "
                f"rec={nm[recall_rate]*100:5.2f}% ({nm[recall_numer]:3d}/{nm[recall_denom]}) "
                f"med={nm[delay_median]} p90={nm[delay_p90]} tier={nm[nested_tier]}",
                flush=True,
            )
        p1 = c["diagnostic_pareto_on_outer_probs"]["m=1"]
        print(f"  pareto m=1: {json.dumps(p1)}", flush=True)
        bf = c["nested_by_policy"]["strict_cap_3.5"]["by_family"]
        for fam in ("push", "push_into", "stack", "unstack", "lift", "place", "move_slider", "rotate"):
            if fam in bf:
                d = bf[fam]
                print(
                    f"    [cap3.5] {fam:12s}: fs={d[fs_numer]:2d}/{d[fs_denom]:3d} ({(d[fs_rate] or 0)*100:4.1f}%) "
                    f"rec={d[rec_numer]:3d}/{d[rec_denom]:3d} ({(d[rec_rate] or 0)*100:4.1f}%)",
                    flush=True,
                )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-precheck", action="store_true")
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.cpu_precheck == args.run_gpu:
        raise RuntimeError("specify exactly one of --cpu-precheck or --run-gpu")
    if args.cpu_precheck:
        return run_cpu_precheck()
    return run_gpu_benchmark(args.epochs, args.batch_size)


if __name__ == "__main__":
    raise SystemExit(main())
