#!/usr/bin/env python3
"""Strict nested chain-grouped 5-fold CV on 140 development chains (0..79 + 100..159)
for GPU 2 PyTorch Wide & Deep nonlinear spatial + causal temporal completion detectors.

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
GPU_IDENTITIES = {
    "2": ("GPU-3da2d8bd-25d0-349b-f88c-da4e93c7b230", "00000000:38:00.0"),
    "3": ("GPU-942a66be-30dd-0550-04cc-821da746d285", "00000000:5A:00.0"),
}

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(FLOWER_ROOT))

WIDE_LINEAR_HP_GRID = (
    {"wide_wd": 0.02, "deep_wd": 0.0, "dropout": 0.0, "lr": 2.0e-3},
    {"wide_wd": 0.06, "deep_wd": 0.0, "dropout": 0.0, "lr": 2.0e-3},
    {"wide_wd": 0.20, "deep_wd": 0.0, "dropout": 0.0, "lr": 2.0e-3},
)

WIDEDEEP_HP_GRID = (
    {"wide_wd": 0.03, "deep_wd": 0.03, "dropout": 0.30, "lr": 1.5e-3},
    {"wide_wd": 0.10, "deep_wd": 0.05, "dropout": 0.30, "lr": 1.5e-3},
    {"wide_wd": 0.10, "deep_wd": 0.15, "dropout": 0.35, "lr": 1.5e-3},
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
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def _gpu_identity_check() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in --run-gpu mode")
    gpu_index = os.environ.get("SKILL3D_GPU_INDEX", "2")
    if gpu_index not in GPU_IDENTITIES:
        raise RuntimeError(f"unsupported physical GPU index: {gpu_index}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu_index:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must match the selected physical GPU")
    expected_uuid, expected_pci = GPU_IDENTITIES[gpu_index]
    out = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu_index}", "--query-gpu=uuid,pci.bus_id,memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    uuid, pci = parts[0], parts[1]
    if uuid != expected_uuid or pci != expected_pci:
        raise RuntimeError(f"GPU {gpu_index} mismatch: {uuid} / {pci}")
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_name": props.name,
        "physical_gpu_uuid": uuid,
        "physical_gpu_pci": pci,
        "nvml_used_mib_at_start": int(parts[2]),
        "nvml_free_mib_at_start": int(parts[3]),
    }


def _fast_score_m1_all_taus(segments: list[dict], probs_map: dict, taus: list[float]) -> list[dict]:
    """Vectorized exact m=1 first-trigger scoring across all taus (100x faster than Python loop)."""
    S = len(segments)
    max_len = max(len(s["rows"]) for s in segments)
    scores = np.full((S, max_len), -1.0, dtype=np.float64)
    ys = np.zeros((S, max_len), dtype=np.int32)
    ts = np.zeros((S, max_len), dtype=np.int32)
    valid = np.zeros((S, max_len), dtype=bool)
    has_neg = np.zeros(S, dtype=bool)
    has_pos = np.zeros(S, dtype=bool)
    first_pos_t = np.zeros(S, dtype=np.int32)

    for i, seg in enumerate(segments):
        rows = seg["rows"]
        L = len(rows)
        valid[i, :L] = True
        for j, r in enumerate(rows):
            scores[i, j] = float(probs_map[(r["chain_id"], r["id"])])
            yv = int(r["y"])
            tv = int(r["t"])
            ys[i, j] = yv
            ts[i, j] = tv
            if yv == 0:
                has_neg[i] = True
            else:
                if not has_pos[i]:
                    first_pos_t[i] = tv
                has_pos[i] = True

    fs_denom = int(has_neg.sum())
    rec_denom = int(has_pos.sum())
    seg_idx = np.arange(S)

    out = []
    for tau in taus:
        fired = valid & (scores >= tau)
        any_fired = fired.any(axis=1)
        first_idx = np.argmax(fired, axis=1)
        trig_y = ys[seg_idx, first_idx]
        trig_t = ts[seg_idx, first_idx]

        fs_mask = any_fired & (trig_y == 0)
        rec_mask = any_fired & (trig_y == 1) & has_pos
        fs_num = int(fs_mask.sum())
        rec_num = int(rec_mask.sum())
        if rec_num > 0:
            delays = (trig_t[rec_mask] - first_pos_t[rec_mask]).astype(np.float64)
            d_med = float(np.median(delays))
            d_p90 = float(np.percentile(delays, 90))
        else:
            d_med = None
            d_p90 = None

        out.append(
            {
                "tau": float(tau),
                "m": 1,
                "false_switch_numer": fs_num,
                "false_switch_denom": fs_denom,
                "false_switch_rate": float(fs_num / fs_denom) if fs_denom else 0.0,
                "recall_numer": rec_num,
                "recall_denom": rec_denom,
                "recall_rate": float(rec_num / rec_denom) if rec_denom else 0.0,
                "delay_median": d_med,
                "delay_p90": d_p90,
            }
        )
    return out


def _select_strict_cap_m1(segments: list[dict], probs_map: dict, fs_cap: float) -> dict:
    """Select tau (m=1) strictly respecting fs <= fs_cap (never falls back to 10%)."""
    cands = _fast_score_m1_all_taus(segments, probs_map, TAU_GRID)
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
    best = min(cands, key=lambda c: (c["false_switch_rate"], -c["recall_rate"], -c["tau"]))
    return {"selected": best, "feasible": False, "fs_cap": fs_cap}


def _diagnostic_pareto_fine(segments, probs_map: dict) -> dict:
    from train_eval_completion_detector import _score_with_probs

    out = {}
    for m in (1, 2):
        cands = _fast_score_m1_all_taus(segments, probs_map, TAU_GRID) if m == 1 else [_score_with_probs(segments, probs_map, tau, 2) for tau in TAU_GRID]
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
                fs_n = best["false_switch_numer"]
                fs_d = best["false_switch_denom"]
                rec_n = best["recall_numer"]
                rec_d = best["recall_denom"]
                rows[f"fs<={lim:.3f}"] = {
                    "tau": best["tau"],
                    "fs": round(best["false_switch_rate"], 4),
                    "fs_frac": f"{fs_n}/{fs_d}",
                    "rec": round(best["recall_rate"], 4),
                    "rec_frac": f"{rec_n}/{rec_d}",
                    "med": best["delay_median"],
                    "p90": best["delay_p90"],
                }
            else:
                rows[f"fs<={lim:.3f}"] = None
        out[f"m={m}"] = rows
    return out


def _fit_predict_one_seed_cached(
    all_batch: dict[str, torch.Tensor],
    fit_seg_idx: torch.Tensor,
    val_seg_idx: torch.Tensor,
    val_segs: list[dict],
    *,
    arch_mode: str,
    loss_mode: str,
    neg_max_weight: float,
    pos_max_weight: float,
    label_smoothing: float,
    hp: dict,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> tuple[dict, object, object]:
    from skill_handoff_3d.spatial_temporal_net import (
        TorchFeatureStandardizer,
        WideDeepSpatialTemporalNet,
        compute_segment_loss,
    )

    _seed_everything_strict(seed)
    std = TorchFeatureStandardizer.fit_from_padded(all_batch, fit_seg_idx)
    fit_b = std.transform_padded(all_batch, fit_seg_idx)
    val_b = std.transform_padded(all_batch, val_seg_idx)

    low_dim = int(fit_b["low_dim"].shape[-1])
    vis_dim = int(fit_b["visual"].shape[-1])
    lang_dim = int(fit_b["lang"].shape[-1])

    model = WideDeepSpatialTemporalNet(
        low_dim=low_dim,
        vis_dim=vis_dim,
        lang_dim=lang_dim,
        hidden_dim=64,
        dropout=float(hp["dropout"]),
        vis_dropout=0.50,
        arch_mode=arch_mode,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.param_groups(wide_wd=float(hp["wide_wd"]), deep_wd=float(hp["deep_wd"])),
        lr=float(hp["lr"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    n_fit = int(fit_seg_idx.numel())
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
                fit_b["visual"][idx],
                fit_b["static_map"][idx],
                fit_b["gripper_map"][idx],
                fit_b["low_dim"][idx],
                fit_b["lang"][idx],
            )
            loss = compute_segment_loss(
                logits,
                fit_b["targets"][idx],
                fit_b["mask"][idx],
                loss_mode=loss_mode,
                neg_max_weight=neg_max_weight,
                pos_max_weight=pos_max_weight,
                label_smoothing=label_smoothing,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(
            val_b["visual"],
            val_b["static_map"],
            val_b["gripper_map"],
            val_b["low_dim"],
            val_b["lang"],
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


def _fit_predict_ensemble_cached(
    all_batch,
    fit_seg_idx,
    val_seg_idx,
    val_segs,
    *,
    seeds: tuple[int, ...],
    **kwargs,
) -> tuple[dict, list, list]:
    acc = defaultdict(float)
    models, stds = [], []
    for sd in seeds:
        pmap, model, std = _fit_predict_one_seed_cached(
            all_batch, fit_seg_idx, val_seg_idx, val_segs, seed=sd, **kwargs
        )
        for k, v in pmap.items():
            acc[k] += v / float(len(seeds))
        models.append(model)
        stds.append(std)
    return dict(acc), models, stds


def _run_nested_candidate(
    spec: dict,
    segments: list[dict],
    all_batch: dict[str, torch.Tensor],
    seg_chain_indices: np.ndarray,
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
    arch_mode = spec["arch_mode"]
    loss_mode = spec["loss_mode"]
    neg_w = float(spec["neg_max_weight"])
    pos_w = float(spec["pos_max_weight"])
    ls_eps = float(spec["label_smoothing"])
    eval_seeds = tuple(spec["eval_seeds"])
    select_by = spec["select_by"]
    hp_grid = WIDE_LINEAR_HP_GRID if arch_mode == "wide_linear" else WIDEDEEP_HP_GRID

    def _idx_and_segs(chain_indices: list[int]):
        mask = np.isin(seg_chain_indices, chain_indices)
        pos = np.flatnonzero(mask)
        return torch.from_numpy(pos).long().to(device), [segments[int(i)] for i in pos]

    outer_probs = {}
    policy_names = ("strict_cap_3.0", "strict_cap_3.5", "strict_cap_4.0", "strict_cap_5.0", "legacy_op")
    seg_decisions = {p: {} for p in policy_names}
    outer_fold_logs = []

    for outer_k, outer_test_idx in enumerate(folds):
        inner_folds = [folds[j] for j in range(len(folds)) if j != outer_k]
        outer_train_idx = [i for f in inner_folds for i in f]
        ot_tidx, ot_segs = _idx_and_segs(outer_train_idx)
        ov_tidx, ov_segs = _idx_and_segs(outer_test_idx)

        inner_splits = []
        for ifold_idx in inner_folds:
            ifit_idx = [i for f in inner_folds if f is not ifold_idx for i in f]
            f_tidx, _ = _idx_and_segs(ifit_idx)
            v_tidx, v_segs = _idx_and_segs(ifold_idx)
            inner_splits.append((f_tidx, v_tidx, v_segs))

        best_hp = None
        best_score = None
        best_inner_probs_1seed = None
        hp_records = []

        for hp in hp_grid:
            pmap = {}
            for f_tidx, v_tidx, v_segs in inner_splits:
                p_iv, _, _ = _fit_predict_one_seed_cached(
                    all_batch,
                    f_tidx,
                    v_tidx,
                    v_segs,
                    arch_mode=arch_mode,
                    loss_mode=loss_mode,
                    neg_max_weight=neg_w,
                    pos_max_weight=pos_w,
                    label_smoothing=ls_eps,
                    hp=hp,
                    seed=0,
                    epochs=epochs,
                    batch_size=batch_size,
                    device=device,
                )
                pmap.update(p_iv)
            ll = _segment_log_loss(ot_segs, pmap)
            op35 = _select_strict_cap_m1(ot_segs, pmap, 0.035)["selected"]
            op40 = _select_strict_cap_m1(ot_segs, pmap, 0.040)["selected"]
            hp_records.append(
                {
                    "hp": hp,
                    "inner_ll": round(ll, 5),
                    "inner_rec35": round(op35["recall_rate"], 4),
                    "inner_rec40": round(op40["recall_rate"], 4),
                }
            )
            if select_by == "log_loss":
                key = (-ll, op40["recall_rate"])
            else:
                key = (op35["recall_rate"], op40["recall_rate"], -ll)
            if best_score is None or key > best_score:
                best_score = key
                best_hp = hp
                best_inner_probs_1seed = pmap

        if len(eval_seeds) > 1:
            best_inner_probs = {}
            for f_tidx, v_tidx, v_segs in inner_splits:
                p_iv, _, _ = _fit_predict_ensemble_cached(
                    all_batch,
                    f_tidx,
                    v_tidx,
                    v_segs,
                    seeds=eval_seeds,
                    arch_mode=arch_mode,
                    loss_mode=loss_mode,
                    neg_max_weight=neg_w,
                    pos_max_weight=pos_w,
                    label_smoothing=ls_eps,
                    hp=best_hp,
                    epochs=epochs,
                    batch_size=batch_size,
                    device=device,
                )
                best_inner_probs.update(p_iv)
        else:
            best_inner_probs = best_inner_probs_1seed

        picks = {}
        for pname, cap in (
            ("strict_cap_3.0", 0.030),
            ("strict_cap_3.5", 0.035),
            ("strict_cap_4.0", 0.040),
            ("strict_cap_5.0", 0.050),
        ):
            sel = _select_strict_cap_m1(ot_segs, best_inner_probs, cap)["selected"]
            picks[pname] = (float(sel["tau"]), 1, sel["false_switch_rate"], sel["recall_rate"])

        leg_cands = _fast_score_m1_all_taus(ot_segs, best_inner_probs, list(iter_tau())) + [
            _score_with_probs(ot_segs, best_inner_probs, tau, 2) for tau in iter_tau()
        ]
        leg_op = select_operating_point(leg_cands)
        leg_sel = leg_op["selected"]
        picks["legacy_op"] = (
            float(leg_sel["tau"]),
            int(leg_sel["m"]),
            leg_sel["false_switch_rate"],
            leg_sel["recall_rate"],
        )

        fold_probs, _, _ = _fit_predict_ensemble_cached(
            all_batch,
            ot_tidx,
            ov_tidx,
            ov_segs,
            seeds=eval_seeds,
            arch_mode=arch_mode,
            loss_mode=loss_mode,
            neg_max_weight=neg_w,
            pos_max_weight=pos_w,
            label_smoothing=ls_eps,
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
        wwd = best_hp["wide_wd"]
        dwd = best_hp["deep_wd"]
        print(
            f"[{name}] fold={outer_k} w_wd={wwd} d_wd={dwd} "
            f"cap3.5(tau={p35[0]:.2f} in_fs={p35[2]*100:.1f}% in_rec={p35[3]*100:.1f}%) "
            f"cap4.0(tau={p40[0]:.2f} in_fs={p40[2]*100:.1f}% in_rec={p40[3]*100:.1f}%)",
            flush=True,
        )

    nested_ll = _segment_log_loss(segments, outer_probs)
    nested_by_policy = {p: _score_per_segment_triggers(segments, seg_decisions[p]) for p in policy_names}
    diag_pareto = _diagnostic_pareto_fine(segments, outer_probs)

    all_tidx = torch.arange(len(segments), device=device)
    ref_hp = outer_fold_logs[0]["selected_hp"]
    _, ref_model, ref_std = _fit_predict_one_seed_cached(
        all_batch,
        all_tidx,
        all_tidx[:16],
        segments[:16],
        arch_mode=arch_mode,
        loss_mode=loss_mode,
        neg_max_weight=neg_w,
        pos_max_weight=pos_w,
        label_smoothing=ls_eps,
        hp=ref_hp,
        seed=0,
        epochs=max(6, epochs // 3),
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
    if set(actual_indices) & (set(protocol["historical_used"]) | set(protocol["sealed"])):
        raise RuntimeError("split leakage detected")

    seg_feats = [extract_segment_public_features(s["rows"]) for s in segments]
    seg_targets = [np.asarray([int(r["y"]) for r in s["rows"]], dtype=np.float32) for s in segments]
    folds = [protocol["development"][i::5] for i in range(5)]
    return protocol, split_sha, segments, seg_feats, seg_targets, folds


def run_cpu_precheck() -> int:
    from skill_handoff_3d.spatial_temporal_net import (
        TorchFeatureStandardizer,
        WideDeepSpatialTemporalNet,
        collate_segments,
        verify_causality_and_invariance,
    )
    from smoke_flower_calvin import _holder_pids
    from train_eval_completion_detector import _score_with_probs

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU precheck must run with CUDA_VISIBLE_DEVICES=''")
    if torch.cuda.is_available():
        raise RuntimeError("CUDA must be invisible in CPU precheck")

    before = list(_holder_pids())
    t0 = time.perf_counter()
    protocol, split_sha, segments, seg_feats, seg_targets, folds = _load_dev_data()
    device = torch.device("cpu")
    sub_batch = collate_segments(seg_feats[:32], seg_targets[:32], device)
    fit_idx = torch.arange(0, 24, dtype=torch.long)
    val_idx = torch.arange(24, 32, dtype=torch.long)

    checks = {}
    for arch_m, loss_m, nw, pw, hp in (
        ("wide_linear", "bce", 0.0, 0.0, WIDE_LINEAR_HP_GRID[1]),
        ("widedeep_mlp", "bce", 0.0, 0.0, WIDEDEEP_HP_GRID[0]),
        ("widedeep_gru", "minimax", 0.8, 0.4, WIDEDEEP_HP_GRID[0]),
    ):
        pmap, model, std = _fit_predict_one_seed_cached(
            sub_batch,
            fit_idx,
            val_idx,
            segments[24:32],
            arch_mode=arch_m,
            loss_mode=loss_m,
            neg_max_weight=nw,
            pos_max_weight=pw,
            label_smoothing=0.02,
            hp=hp,
            seed=0,
            epochs=3,
            batch_size=12,
            device=device,
        )
        audit = verify_causality_and_invariance(model, std, [s["rows"] for s in segments[24:32]], device)
        if not audit["passed"]:
            raise RuntimeError(f"CPU precheck audit failed ({arch_m}): {audit}")

        # Verify fast vectorized m=1 scorer matches legacy _score_with_probs bit-for-bit
        fast_grid = _fast_score_m1_all_taus(segments[24:32], pmap, [0.2, 0.5, 0.8])
        for fg in fast_grid:
            ref = _score_with_probs(segments[24:32], pmap, fg["tau"], 1)
            for k in ("false_switch_numer", "false_switch_denom", "recall_numer", "recall_denom", "delay_median"):
                if fg[k] != ref[k]:
                    raise RuntimeError(f"fast scorer mismatch on {k} at tau={fg['tau']}: {fg[k]} != {ref[k]}")

        # Checkpoint save/reload bit-exactness check
        tmp_ckpt = OUT_DIR / f"_precheck_{arch_m}.pt"
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "std": std.state_dict_cpu()}, tmp_ckpt)
        blob = torch.load(tmp_ckpt, map_location="cpu", weights_only=False)
        model2 = WideDeepSpatialTemporalNet(
            low_dim=seg_feats[0]["low_dim"].shape[1],
            vis_dim=seg_feats[0]["visual"].shape[1],
            lang_dim=seg_feats[0]["lang"].shape[0],
            hidden_dim=64,
            dropout=float(hp["dropout"]),
            vis_dropout=0.50,
            arch_mode=arch_m,
        )
        model2.load_state_dict(blob["state_dict"])
        model2.eval()
        std2 = TorchFeatureStandardizer.from_state_dict(blob["std"], device)
        vb2 = std2.transform_padded(sub_batch, val_idx)
        with torch.no_grad():
            p2 = torch.sigmoid(model2(vb2["visual"], vb2["static_map"], vb2["gripper_map"], vb2["low_dim"], vb2["lang"])).numpy()
        max_reload_diff = 0.0
        for seg, arr in zip(segments[24:32], p2):
            for i, row in enumerate(seg["rows"]):
                max_reload_diff = max(max_reload_diff, abs(float(arr[i]) - pmap[(row["chain_id"], row["id"])]))
        tmp_ckpt.unlink(missing_ok=True)
        if max_reload_diff > 1e-7:
            raise RuntimeError(f"checkpoint reload drift {max_reload_diff}")

        checks[f"{arch_m}_{loss_m}"] = {
            "param_count": int(sum(p.numel() for p in model.parameters())),
            "audit": audit,
            "fast_scorer_exact": True,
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
    from skill_handoff_3d.spatial_temporal_net import collate_segments
    from smoke_flower_calvin import code_dirty

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    gpu_info = _gpu_identity_check()
    git_rev, dirty = code_dirty()
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)

    t_all = time.perf_counter()
    protocol, split_sha, segments, seg_feats, seg_targets, folds = _load_dev_data()
    all_batch = collate_segments(seg_feats, seg_targets, device)
    seg_chain_indices = np.asarray([int(s["chain_index"]) for s in segments], dtype=np.int64)

    n_rows = sum(len(s["rows"]) for s in segments)
    n_dev = len(protocol["development"])
    low_d = seg_feats[0]["low_dim"].shape[1]
    dev_name = gpu_info["device_name"]
    print(
        f"Loaded {len(segments)} segments ({n_rows} rows) from {n_dev} dev chains | "
        f"low_dim={low_d} | device={dev_name} git={git_rev[:7]} dirty={bool(dirty)} | epochs={epochs} bs={batch_size}",
        flush=True,
    )

    specs = [
        {
            "name": "pt_wide_linear",
            "arch_mode": "wide_linear",
            "loss_mode": "bce",
            "neg_max_weight": 0.0,
            "pos_max_weight": 0.0,
            "label_smoothing": 0.02,
            "eval_seeds": (0,),
            "select_by": "log_loss",
        },
        {
            "name": "pt_widedeep_mlp_bce",
            "arch_mode": "widedeep_mlp",
            "loss_mode": "bce",
            "neg_max_weight": 0.0,
            "pos_max_weight": 0.0,
            "label_smoothing": 0.02,
            "eval_seeds": (0,),
            "select_by": "log_loss",
        },
        {
            "name": "pt_widedeep_gru_bce_ens3",
            "arch_mode": "widedeep_gru",
            "loss_mode": "bce",
            "neg_max_weight": 0.0,
            "pos_max_weight": 0.0,
            "label_smoothing": 0.02,
            "eval_seeds": (0, 1, 2),
            "select_by": "log_loss",
        },
        {
            "name": "pt_widedeep_gru_minimax_ens3",
            "arch_mode": "widedeep_gru",
            "loss_mode": "minimax",
            "neg_max_weight": 0.8,
            "pos_max_weight": 0.4,
            "label_smoothing": 0.02,
            "eval_seeds": (0, 1, 2),
            "select_by": "rec_at_fs35",
        },
    ]

    results = {}
    for spec in specs:
        res = _run_nested_candidate(spec, segments, all_batch, seg_chain_indices, folds, device, epochs, batch_size)
        _write(OUT_DIR / f"{spec['name']}_outer_probs.json", res["outer_probs"])
        results[spec["name"]] = {k: v for k, v in res.items() if k != "outer_probs"}

    summary = {
        "protocol": "spatial-pt-widedeep-nested-140-v2",
        "git_revision": git_rev,
        "git_dirty": bool(dirty),
        "dirty_files": dirty,
        "script_sha256": _sha256_file(Path(__file__)),
        "module_sha256": _sha256_file(ROOT / "src" / "skill_handoff_3d" / "spatial_temporal_net.py"),
        "split_config_sha256": split_sha,
        "n_chains": n_dev,
        "n_segments": len(segments),
        "n_rows": n_rows,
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

    print("\n=== GPU 2 PYTORCH WIDE&DEEP STRICT NESTED 5-FOLD CV SUMMARY (140 DEV CHAINS) ===", flush=True)
    for cname, c in results.items():
        pcount = c["param_count"]
        nll = c["nested_oof_log_loss"]
        elap = c["elapsed_seconds"]
        apriv = c["audit"]["privileged_max_abs_diff"]
        acaus = c["audit"]["causal_max_abs_diff"]
        print(
            f"\n{cname} (params={pcount}, ll={nll:.4f}, t={elap}s, audit_priv={apriv}, audit_causal={acaus:.2e})",
            flush=True,
        )
        for pname in ("strict_cap_3.0", "strict_cap_3.5", "strict_cap_4.0", "strict_cap_5.0", "legacy_op"):
            nm = c["nested_by_policy"][pname]
            fs_r = nm["false_switch_rate"] * 100.0
            fs_n = nm["false_switch_numer"]
            fs_d = nm["false_switch_denom"]
            rc_r = nm["recall_rate"] * 100.0
            rc_n = nm["recall_numer"]
            rc_d = nm["recall_denom"]
            dmed = nm["delay_median"]
            dp90 = nm["delay_p90"]
            ntier = nm["nested_tier"]
            print(
                f"  {pname:15s}: fs={fs_r:5.2f}% ({fs_n:2d}/{fs_d}) rec={rc_r:5.2f}% ({rc_n:3d}/{rc_d}) "
                f"med={dmed} p90={dp90} tier={ntier}",
                flush=True,
            )
        p1 = c["diagnostic_pareto_on_outer_probs"]["m=1"]
        print(f"  pareto m=1: {json.dumps(p1)}", flush=True)
        bf = c["nested_by_policy"]["strict_cap_3.5"]["by_family"]
        for fam in ("push", "push_into", "stack", "unstack", "lift", "place", "move_slider", "rotate"):
            if fam in bf:
                d = bf[fam]
                fn, fd, fr = d["fs_numer"], d["fs_denom"], (d["fs_rate"] or 0.0) * 100.0
                rn, rd, rr = d["rec_numer"], d["rec_denom"], (d["rec_rate"] or 0.0) * 100.0
                print(f"    [cap3.5] {fam:12s}: fs={fn:2d}/{fd:3d} ({fr:4.1f}%) rec={rn:3d}/{rd:3d} ({rr:4.1f}%)", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-precheck", action="store_true")
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.cpu_precheck == args.run_gpu:
        raise RuntimeError("specify exactly one of --cpu-precheck or --run-gpu")
    if args.cpu_precheck:
        return run_cpu_precheck()
    return run_gpu_benchmark(args.epochs, args.batch_size)


if __name__ == "__main__":
    raise SystemExit(main())
