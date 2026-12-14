#!/usr/bin/env python3
"""Strict nested chain-grouped 5-fold CV on Train-Calib chains 0..79 with spatial RGB features.

Outer 5 folds (16 chains each): never seen during inner model/hyperparameter/tau/m selection.
Inner 4 folds (48 fit / 16 inner-val each): select C (or HGB cfg), tau, and m strictly on inner OOF.
Reads only the explicit development split from configs/spatial_completion_splits.json.
Never reads historical-used chains 80..99 or sealed chains 160..199.
Leaves hold_gpu2 untouched and does not start Gate 1.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
FLOWER_ROOT = Path("/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
SPATIAL_DIR = ROOT / "outputs" / "calib_100" / "spatial_rgb_80" / "chains"
OUT_DIR = ROOT / "outputs" / "calib_100_199" / "spatial_v3_nested_140"
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
SPLIT_CONFIG_PATH = ROOT / "configs" / "spatial_completion_splits.json"

def _configured_development_indices() -> list[int]:
    payload = json.loads(SPLIT_CONFIG_PATH.read_text(encoding="utf-8"))
    values = payload.get("development")
    if not isinstance(values, list) or any(not isinstance(x, int) for x in values):
        raise RuntimeError("invalid development split configuration")
    return values


DEV_INDICES = _configured_development_indices()

HGB_GRID = [
    {"max_iter": mi, "max_depth": md, "l2_regularization": l2, "learning_rate": 0.05}
    for mi in (100, 200)
    for md in (3, 4)
    for l2 in (1.0, 10.0)
]


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _sigmoid(decision: np.ndarray) -> np.ndarray:
    clipped = np.clip(decision, -500.0, 500.0)
    return np.where(clipped >= 0.0, 1.0 / (1.0 + np.exp(-clipped)), np.exp(clipped) / (1.0 + np.exp(clipped)))


def _fam(name: str) -> str:
    for k in (
        "lift_",
        "place_",
        "push_into",
        "push_",
        "rotate_",
        "move_slider",
        "open_drawer",
        "close_drawer",
        "turn_on_led",
        "turn_off_led",
        "turn_on_lightbulb",
        "turn_off_lightbulb",
        "stack",
        "unstack",
    ):
        if name.startswith(k):
            return k.rstrip("_")
    return name


def _load_merged_segments_140():
    import collect_train_calib_100 as collection
    from train_eval_completion_detector import _load_segments

    selection, _ = collection.calib_ids()
    order = list(selection["chain_ids"])
    dev_indices = DEV_INDICES
    if len(order) != 413 or len(set(order)) != 413:
        raise RuntimeError("invalid 413-chain order")

    collection.START_INDEX = 0
    collection.OUT_DIR = ROOT / "outputs" / "calib_100"
    collection.CHAINS = collection.OUT_DIR / "chains"
    base_ids = [order[i] for i in range(80)]
    base_segs, _ = _load_segments(base_ids)
    spatial_dir = ROOT / "outputs" / "calib_100" / "spatial_rgb_80" / "chains"
    for seg in base_segs:
        cid = seg["chain_id"]
        d = json.loads((spatial_dir / f"{cid}.json").read_text(encoding="utf-8"))
        if not d.get("verified"):
            raise RuntimeError(f"unverified spatial backfill for {cid}")
        spatial_by_id = {r["id"]: r for r in d["rows"]}
        for row in seg["rows"]:
            srow = spatial_by_id[row["id"]]
            if srow["robot_obs_sha256"] != row["robot_obs"]["sha256"]:
                raise RuntimeError(f"robot_obs_sha256 mismatch for {cid} {row['id']}")
            for key in ("static_grid_t", "static_grid_0", "static_grid_prev",
                        "gripper_grid_t", "gripper_grid_0", "gripper_grid_prev",
                        "rgb_static_sha256", "rgb_gripper_sha256", "rgb_provenance"):
                row[key] = srow[key]
        seg["chain_index"] = int(seg["chain_index"])

    collection.use_spatial_extension()
    extension_ids = [order[i] for i in range(100, 160)]
    extension_segs, _ = _load_segments(extension_ids)
    for seg in extension_segs:
        # _load_segments numbers segments by the position of their source chain.
        # Preserve that chain-level index across all subtasks in the extension.
        seg["chain_index"] = 100 + int(seg["chain_index"])

    segments = base_segs + extension_segs
    actual = sorted({int(seg["chain_index"]) for seg in segments})
    if actual != dev_indices:
        raise RuntimeError(f"development chain mismatch: {actual}")
    return segments


def _score_per_segment_triggers(segments, seg_decisions: dict) -> dict:
    from skill_handoff_3d.completion_features import _median, _percentile, first_trigger

    false_numer = false_denom = recall_numer = recall_denom = 0
    untriggered = early_miss = rev_segs = rev_false = intra_only = trunc_360 = 0
    delays = []
    by_fam = defaultdict(lambda: [0, 0, 0, 0, 0])

    for seg in segments:
        key = (seg["chain_id"], seg["subtask_idx"])
        probs_map, tau, m = seg_decisions[key]
        boundaries = [
            {"t": int(r["t"]), "y": int(r["y"]), "score": float(probs_map[(r["chain_id"], r["id"])])}
            for r in seg["rows"]
        ]
        positives = [r for r in boundaries if r["y"] == 1]
        negatives = [r for r in boundaries if r["y"] == 0]
        t_b1 = positives[0]["t"] if positives else None
        reverted = any(e["y"] == 1 and l["y"] == 0 and l["t"] > e["t"] for e in boundaries for l in boundaries)
        if reverted:
            rev_segs += 1
        if seg.get("intra_only"):
            intra_only += 1
        if seg.get("truncated_360"):
            trunc_360 += 1

        f = _fam(seg["name"])
        by_fam[f][0] += 1
        if negatives:
            false_denom += 1
            by_fam[f][1] += 1
        if positives:
            recall_denom += 1
            by_fam[f][3] += 1

        trig = first_trigger(boundaries, tau, m)
        if trig is None:
            if positives:
                untriggered += 1
            continue
        if trig["y"] == 0:
            false_numer += 1
            by_fam[f][2] += 1
            if any(r["y"] == 1 and r["t"] < trig["t"] for r in boundaries):
                rev_false += 1
            if positives and trig["t"] < t_b1:
                early_miss += 1
        elif positives:
            recall_numer += 1
            by_fam[f][4] += 1
            delays.append(int(trig["t"]) - int(t_b1))

    fam_out = {}
    for f in sorted(by_fam):
        n, fd, fn, rd, rn = by_fam[f]
        fam_out[f] = {
            "segments": n,
            "fs_numer": fn,
            "fs_denom": fd,
            "fs_rate": (fn / fd) if fd else None,
            "rec_numer": rn,
            "rec_denom": rd,
            "rec_rate": (rn / rd) if rd else None,
        }

    fs_rate = (false_numer / false_denom) if false_denom else None
    rec_rate = (recall_numer / recall_denom) if recall_denom else None
    tier = "below_secondary"
    if fs_rate is not None and rec_rate is not None:
        if fs_rate <= 0.05 and rec_rate >= 0.80:
            tier = "primary"
        elif fs_rate <= 0.10 and rec_rate >= 0.80:
            tier = "secondary"

    return {
        "nested_tier": tier,
        "false_switch_numer": false_numer,
        "false_switch_denom": false_denom,
        "false_switch_rate": fs_rate,
        "recall_numer": recall_numer,
        "recall_denom": recall_denom,
        "recall_rate": rec_rate,
        "delay_median": _median(delays),
        "delay_p90": _percentile(delays, 0.90),
        "delay_n": len(delays),
        "untriggered": untriggered,
        "early_false_then_positive": early_miss,
        "reversion_segments": rev_segs,
        "reversion_false_triggers": rev_false,
        "intra_chunk_only_segments": intra_only,
        "truncated_360": trunc_360,
        "n_segments": len(segments),
        "by_family": fam_out,
    }


def _diagnostic_pareto(segments, outer_probs: dict) -> dict:
    from skill_handoff_3d.completion_features import iter_tau
    from train_eval_completion_detector import _score_with_probs

    out = {}
    for m in (1, 2):
        cands = [_score_with_probs(segments, outer_probs, tau, m) for tau in iter_tau()]
        rows = {}
        for lim in (0.05, 0.08, 0.10, 0.15):
            ok = [c for c in cands if c["false_switch_rate"] is not None and c["false_switch_rate"] <= lim]
            if ok:
                best = max(ok, key=lambda x: (x["recall_rate"], -x["false_switch_rate"], x["tau"]))
                rows[f"fs<={lim:.2f}"] = {
                    "tau": best["tau"],
                    "fs": round(best["false_switch_rate"], 4),
                    "fs_frac": f"{best['false_switch_numer']}/{best['false_switch_denom']}",
                    "rec": round(best["recall_rate"], 4),
                    "rec_frac": f"{best['recall_numer']}/{best['recall_denom']}",
                }
            else:
                rows[f"fs<={lim:.2f}"] = None
        out[f"m={m}"] = rows
    return out


def _fit_predict_logistic_simple(X_fit, y_fit, w_fit, X_val, C: float):
    from sklearn.linear_model import LogisticRegression
    from skill_handoff_3d.completion_features import linear_scores, weighted_mean_scale

    mean, scale, _ = weighted_mean_scale(X_fit, w_fit)
    clf = LogisticRegression(C=float(C), solver="lbfgs", max_iter=2000, tol=1e-8, random_state=0)
    clf.fit((X_fit - mean) / scale, y_fit, sample_weight=w_fit)
    coef = np.ascontiguousarray(clf.coef_.reshape(-1), dtype=np.float64)
    intercept = float(clf.intercept_.reshape(-1)[0])
    probs = _sigmoid(linear_scores(X_val, mean, scale, coef, intercept))
    return probs, (mean, scale, coef, intercept)


def _fit_predict_pca16_inter(blocks_fit, y_fit, w_fit, blocks_val, C: float):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from skill_handoff_3d.completion_features import linear_scores, weighted_mean_scale

    # Fit PCA-16 strictly on spatial_grid of fit fold
    sp_mean, sp_scale, _ = weighted_mean_scale(blocks_fit["spatial_grid"], w_fit)
    pca = PCA(n_components=16, svd_solver="randomized", random_state=0)
    p_fit = pca.fit_transform((blocks_fit["spatial_grid"] - sp_mean) / sp_scale)
    p_val = pca.transform((blocks_val["spatial_grid"] - sp_mean) / sp_scale)

    def assemble(b, p):
        inter_low = np.einsum("ni,nj->nij", b["lang_vec"], b["low_dim"]).reshape(len(p), -1)
        inter_sp = np.einsum("ni,nj->nij", b["fam_dir_vec"], p).reshape(len(p), -1)
        return np.ascontiguousarray(
            np.hstack([b["visual"], b["spatial_grid"], b["low_dim"], b["lang_vec"], inter_low, inter_sp]),
            dtype=np.float64,
        )

    X_fit = assemble(blocks_fit, p_fit)
    X_val = assemble(blocks_val, p_val)
    mean, scale, _ = weighted_mean_scale(X_fit, w_fit)
    clf = LogisticRegression(C=float(C), solver="lbfgs", max_iter=2000, tol=1e-8, random_state=0)
    clf.fit((X_fit - mean) / scale, y_fit, sample_weight=w_fit)
    coef = np.ascontiguousarray(clf.coef_.reshape(-1), dtype=np.float64)
    intercept = float(clf.intercept_.reshape(-1)[0])
    probs = _sigmoid(linear_scores(X_val, mean, scale, coef, intercept))
    return probs, (sp_mean, sp_scale, pca, mean, scale, coef, intercept)


def _fit_predict_hgb(blocks_fit, y_fit, w_fit, blocks_val, cfg: dict):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from skill_handoff_3d.completion_features import weighted_mean_scale

    v_mean, v_scale, _ = weighted_mean_scale(blocks_fit["visual"], w_fit)
    pca_v = PCA(n_components=32, svd_solver="randomized", random_state=0)
    pv_fit = pca_v.fit_transform((blocks_fit["visual"] - v_mean) / v_scale)
    pv_val = pca_v.transform((blocks_val["visual"] - v_mean) / v_scale)

    sp_mean, sp_scale, _ = weighted_mean_scale(blocks_fit["spatial_grid"], w_fit)
    pca_s = PCA(n_components=16, svd_solver="randomized", random_state=0)
    ps_fit = pca_s.fit_transform((blocks_fit["spatial_grid"] - sp_mean) / sp_scale)
    ps_val = pca_s.transform((blocks_val["spatial_grid"] - sp_mean) / sp_scale)

    X_fit = np.ascontiguousarray(np.hstack([blocks_fit["low_dim"], blocks_fit["lang_vec"], pv_fit, ps_fit]), dtype=np.float64)
    X_val = np.ascontiguousarray(np.hstack([blocks_val["low_dim"], blocks_val["lang_vec"], pv_val, ps_val]), dtype=np.float64)

    clf = HistGradientBoostingClassifier(
        max_iter=cfg["max_iter"],
        max_depth=cfg["max_depth"],
        learning_rate=cfg["learning_rate"],
        l2_regularization=cfg["l2_regularization"],
        early_stopping=False,
        random_state=0,
    )
    clf.fit(X_fit, y_fit, sample_weight=w_fit)
    probs = clf.predict_proba(X_val)[:, 1]
    return probs, (v_mean, v_scale, pca_v, sp_mean, sp_scale, pca_s, clf)


def _run_nested_candidate(name: str, segments: list, folds: list, seg_blocks: list) -> dict:
    from skill_handoff_3d.completion_features import (
        iter_tau,
        linear_scores,
        segment_sample_weights,
        select_C,
        select_operating_point,
    )
    from skill_handoff_3d.completion_features_v2 import v2_feature_vector
    from skill_handoff_3d.spatial_rgb_features import (
        extract_spatial_blocks,
        spatial_privileged_invariance,
        spatial_shared_vector,
        spatial_v3_target_vector,
    )
    from train_eval_completion_detector import _score_with_probs, _segment_log_loss

    t0 = time.perf_counter()

    def build_subset(chain_indices):
        chosen = set(chain_indices)
        sub_segs, groups, ys, rows = [], [], [], []
        bdict = defaultdict(list)
        xs = []
        for seg, b, x_base, x_shared, x_v3 in seg_blocks:
            if seg["chain_index"] in chosen:
                sub_segs.append(seg)
                groups.append(seg["rows"])
                ys.extend(int(r["y"]) for r in seg["rows"])
                rows.extend(seg["rows"])
                for k, v in b.items():
                    bdict[k].append(v)
                if name == "v2_lang_interaction_baseline":
                    xs.append(x_base)
                elif name == "spatial_v2_shared":
                    xs.append(x_shared)
                elif name == "spatial_v3_target":
                    xs.append(x_v3)
        stacked_b = {k: np.vstack(v) for k, v in bdict.items()}
        X = np.vstack(xs) if xs else None
        return sub_segs, stacked_b, X, np.asarray(ys, dtype=int), segment_sample_weights(groups), rows

    outer_probs = {}
    seg_decisions = {}
    outer_fold_logs = []

    for outer_k, outer_test_idx in enumerate(folds):
        inner_folds = [folds[j] for j in range(len(folds)) if j != outer_k]
        outer_train_idx = [i for f in inner_folds for i in f]
        outer_train_segs, b_ot, X_ot, y_ot, w_ot, _ = build_subset(outer_train_idx)
        outer_test_segs, b_ov, X_ov, _, _, ov_rows = build_subset(outer_test_idx)

        # Inner 4-fold CV strictly inside outer_train_idx
        if name in ("v2_lang_interaction_baseline", "spatial_v2_shared", "spatial_v3_target", "spatial_v2_pca16_inter"):
            inner_losses = {}
            inner_oof_by_C = {}
            for C in C_GRID:
                pmap = {}
                for ifold_idx in inner_folds:
                    ifit_idx = [i for f in inner_folds if f is not ifold_idx for i in f]
                    _, b_if, X_if, y_if, w_if, _ = build_subset(ifit_idx)
                    _, b_iv, X_iv, _, _, iv_rows = build_subset(ifold_idx)
                    if name in ("v2_lang_interaction_baseline", "spatial_v2_shared", "spatial_v3_target"):
                        p, _ = _fit_predict_logistic_simple(X_if, y_if, w_if, X_iv, C)
                    else:
                        p, _ = _fit_predict_pca16_inter(b_if, y_if, w_if, b_iv, C)
                    for r, prob in zip(iv_rows, p):
                        pmap[(r["chain_id"], r["id"])] = float(prob)
                inner_losses[float(C)] = _segment_log_loss(outer_train_segs, pmap)
                inner_oof_by_C[float(C)] = pmap
            chosen = select_C(inner_losses)
            best_hp = chosen["C"]
            best_inner_probs = inner_oof_by_C[best_hp]
            if name in ("v2_lang_interaction_baseline", "spatial_v2_shared", "spatial_v3_target"):
                p_outer, _ = _fit_predict_logistic_simple(X_ot, y_ot, w_ot, X_ov, best_hp)
            else:
                p_outer, _ = _fit_predict_pca16_inter(b_ot, y_ot, w_ot, b_ov, best_hp)
        else:
            from sklearn.decomposition import PCA
            from sklearn.ensemble import HistGradientBoostingClassifier
            from skill_handoff_3d.completion_features import weighted_mean_scale

            # Precompute fold-internal PCA strictly once per inner fold (zero leakage!)
            cached_inner = []
            for ifold_idx in inner_folds:
                ifit_idx = [i for f in inner_folds if f is not ifold_idx for i in f]
                _, b_if, _, y_if, w_if, _ = build_subset(ifit_idx)
                _, b_iv, _, _, _, iv_rows = build_subset(ifold_idx)
                vm, vs, _ = weighted_mean_scale(b_if["visual"], w_if)
                pv = PCA(n_components=32, svd_solver="randomized", random_state=0)
                pvf = pv.fit_transform((b_if["visual"] - vm) / vs)
                pvv = pv.transform((b_iv["visual"] - vm) / vs)
                sm, ss, _ = weighted_mean_scale(b_if["spatial_grid"], w_if)
                ps = PCA(n_components=16, svd_solver="randomized", random_state=0)
                psf = ps.fit_transform((b_if["spatial_grid"] - sm) / ss)
                psv = ps.transform((b_iv["spatial_grid"] - sm) / ss)
                xif = np.ascontiguousarray(np.hstack([b_if["low_dim"], b_if["lang_vec"], pvf, psf]), dtype=np.float64)
                xiv = np.ascontiguousarray(np.hstack([b_iv["low_dim"], b_iv["lang_vec"], pvv, psv]), dtype=np.float64)
                cached_inner.append((xif, y_if, w_if, xiv, iv_rows))

            best_loss = float("inf")
            best_hp = None
            best_inner_probs = None
            for cfg in HGB_GRID:
                pmap = {}
                for xif, y_if, w_if, xiv, iv_rows in cached_inner:
                    clf = HistGradientBoostingClassifier(
                        max_iter=cfg["max_iter"],
                        max_depth=cfg["max_depth"],
                        learning_rate=cfg["learning_rate"],
                        l2_regularization=cfg["l2_regularization"],
                        early_stopping=False,
                        random_state=0,
                    )
                    clf.fit(xif, y_if, sample_weight=w_if)
                    probs = clf.predict_proba(xiv)[:, 1]
                    for r, prob in zip(iv_rows, probs):
                        pmap[(r["chain_id"], r["id"])] = float(prob)
                loss = _segment_log_loss(outer_train_segs, pmap)
                if loss < best_loss:
                    best_loss = loss
                    best_hp = cfg
                    best_inner_probs = pmap
            p_outer, _ = _fit_predict_hgb(b_ot, y_ot, w_ot, b_ov, best_hp)

        # Select (tau_k, m_k) strictly on inner OOF!
        cands = []
        for m in (1, 2):
            for tau in iter_tau():
                cands.append(_score_with_probs(outer_train_segs, best_inner_probs, tau, m))
        op = select_operating_point(cands)
        sel = op["selected"]

        fold_probs = {}
        for r, prob in zip(ov_rows, p_outer):
            key = (r["chain_id"], r["id"])
            outer_probs[key] = float(prob)
            fold_probs[key] = float(prob)
        for seg in outer_test_segs:
            seg_decisions[(seg["chain_id"], seg["subtask_idx"])] = (fold_probs, float(sel["tau"]), int(sel["m"]))

        outer_fold_logs.append(
            {
                "outer_fold": outer_k,
                "selected_hp": best_hp,
                "inner_tier": op["tier"],
                "inner_tau": float(sel["tau"]),
                "inner_m": int(sel["m"]),
                "inner_fs": sel["false_switch_rate"],
                "inner_rec": sel["recall_rate"],
            }
        )
        print(
            f"[{name}] outer_fold={outer_k} hp={best_hp} inner_tier={op['tier']} "
            f"tau={sel['tau']:.2f} m={sel['m']} inner_fs={sel['false_switch_rate']:.3f} inner_rec={sel['recall_rate']:.3f}",
            flush=True,
        )

    nested_ll = _segment_log_loss(segments, outer_probs)
    nested_metrics = _score_per_segment_triggers(segments, seg_decisions)
    diag_pareto = _diagnostic_pareto(segments, outer_probs)

    # Full privilege-column invariance audit on refit model (all 4 candidates including HGB!)
    _, b_all, X_all, y_all, w_all, all_rows = build_subset(DEV_INDICES)
    sample_rows = all_rows[:16]
    if name == "v2_lang_interaction_baseline":
        _, (mean, scale, coef, intercept) = _fit_predict_logistic_simple(X_all, y_all, w_all, X_all[:1], 0.01)
        inv = spatial_privileged_invariance(
            sample_rows,
            vector_fn=lambda r: v2_feature_vector(r, "v2_lang_interaction"),
            score_fn=lambda arr: _sigmoid(linear_scores(arr, mean, scale, coef, intercept)),
        )
        fdim = int(X_all.shape[1])
    elif name == "spatial_v2_shared":
        _, (mean, scale, coef, intercept) = _fit_predict_logistic_simple(X_all, y_all, w_all, X_all[:1], 0.01)
        inv = spatial_privileged_invariance(
            sample_rows,
            vector_fn=spatial_shared_vector,
            score_fn=lambda arr: _sigmoid(linear_scores(arr, mean, scale, coef, intercept)),
        )
        fdim = int(X_all.shape[1])
    elif name == "spatial_v3_target":
        _, (mean, scale, coef, intercept) = _fit_predict_logistic_simple(X_all, y_all, w_all, X_all[:1], 0.01)
        inv = spatial_privileged_invariance(
            sample_rows,
            vector_fn=spatial_v3_target_vector,
            score_fn=lambda arr: _sigmoid(linear_scores(arr, mean, scale, coef, intercept)),
        )
        fdim = int(X_all.shape[1])
    elif name == "spatial_v2_pca16_inter":
        _, (sp_mean, sp_scale, pca, mean, scale, coef, intercept) = _fit_predict_pca16_inter(b_all, y_all, w_all, b_all, 0.01)
        def _vec_pca(r):
            b = extract_spatial_blocks(r)
            p = pca.transform(((b["spatial_grid"][None, :] - sp_mean) / sp_scale))[0]
            il = np.outer(b["lang_vec"], b["low_dim"]).reshape(-1)
            isp = np.outer(b["fam_dir_vec"], p).reshape(-1)
            return np.ascontiguousarray(np.concatenate([b["visual"], b["spatial_grid"], b["low_dim"], b["lang_vec"], il, isp]), dtype=np.float64)
        inv = spatial_privileged_invariance(
            sample_rows,
            vector_fn=_vec_pca,
            score_fn=lambda arr: _sigmoid(linear_scores(arr, mean, scale, coef, intercept)),
        )
        fdim = int(_vec_pca(sample_rows[0]).shape[0])
    else:
        cfg_ref = outer_fold_logs[0]["selected_hp"]
        _, (v_mean, v_scale, pca_v, sp_mean, sp_scale, pca_s, clf) = _fit_predict_hgb(b_all, y_all, w_all, b_all, cfg_ref)
        def _vec_hgb(r):
            b = extract_spatial_blocks(r)
            pv = pca_v.transform(((b["visual"][None, :] - v_mean) / v_scale))[0]
            ps = pca_s.transform(((b["spatial_grid"][None, :] - sp_mean) / sp_scale))[0]
            return np.ascontiguousarray(np.concatenate([b["low_dim"], b["lang_vec"], pv, ps]), dtype=np.float64)
        inv = spatial_privileged_invariance(
            sample_rows,
            vector_fn=_vec_hgb,
            score_fn=lambda arr: clf.predict_proba(arr)[:, 1],
        )
        fdim = int(_vec_hgb(sample_rows[0]).shape[0])

    if not inv["passed"]:
        raise RuntimeError(f"privileged invariance failed for {name}: {inv}")

    return {
        "name": name,
        "feature_dim": fdim,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "nested_oof_log_loss": nested_ll,
        "nested_metrics": nested_metrics,
        "outer_folds": outer_fold_logs,
        "diagnostic_pareto_on_outer_probs": diag_pareto,
        "invariance": inv,
        "outer_probs": {f"{k[0]}::{k[1]}": v for k, v in outer_probs.items()},
    }


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(FLOWER_ROOT))

    from skill_handoff_3d.completion_features_v2 import v2_feature_vector
    from skill_handoff_3d.spatial_rgb_features import extract_spatial_blocks, spatial_shared_vector, spatial_v3_target_vector
    from smoke_flower_calvin import _holder_pids
    from train_eval_completion_detector import _folds

    before = list(_holder_pids())
    from skill_handoff_3d.spatial_split_protocol import load_split_protocol, SPLIT_PATH
    split_payload, split_sha256 = load_split_protocol(SPLIT_PATH)
    if split_payload["development"] != DEV_INDICES:
        raise RuntimeError("split protocol drift")
    segments = _load_merged_segments_140()
    dev_indices = DEV_INDICES
    folds = [dev_indices[i::5] for i in range(5)]
    print(f"Loaded {len(segments)} merged spatial segments from {len(dev_indices)} configured development chains (historical and sealed sets untouched)", flush=True)

    seg_blocks = []
    for seg in segments:
        blks = [extract_spatial_blocks(r) for r in seg["rows"]]
        b_cat = {k: np.stack([b[k] for b in blks]) for k in blks[0]}
        x_base = np.stack([v2_feature_vector(r, "v2_lang_interaction") for r in seg["rows"]])
        x_shared = np.stack([spatial_shared_vector(r) for r in seg["rows"]])
        x_v3 = np.stack([spatial_v3_target_vector(r) for r in seg["rows"]])
        seg_blocks.append((seg, b_cat, x_base, x_shared, x_v3))

    results = {}
    for cname in (
        "v2_lang_interaction_baseline",
        "spatial_v2_shared",
        "spatial_v3_target",
        "spatial_v2_pca16_inter",
        "spatial_v2_hgb",
    ):
        res = _run_nested_candidate(cname, segments, folds, seg_blocks)
        _write(OUT_DIR / f"{cname}_outer_probs.json", res["outer_probs"])
        results[cname] = {k: v for k, v in res.items() if k != "outer_probs"}

    after = list(_holder_pids())
    if before != after:
        raise RuntimeError(f"holder changed during nested CV: {before} -> {after}")

    summary = {
        "n_chains": 140,
        "development_indices": dev_indices,
        "sealed_indices_not_read": list(range(160, 200)),
        "historical_indices_not_read": list(range(80, 100)),
        "n_segments": len(segments),
        "chains_80_99_touched": False,
        "nested_cv": "5 outer folds (16 chains each) x 4 inner folds (48 fit / 16 inner-val)",
        "holder_unchanged": True,
        "split_config": str(SPLIT_PATH),
        "split_config_sha256": split_sha256,
        "command": " ".join(sys.argv),
        "holders": after,
        "candidates": results,
    }
    _write(OUT_DIR / "nested_summary.json", summary)
    print("=== STRICT NESTED 5-FOLD CV SUMMARY (0..79 + 100..159) ===", flush=True)
    for cname, c in results.items():
        nm = c["nested_metrics"]
        print(
            f"{cname:28s} dim={c['feature_dim']:4d} nested_ll={c['nested_oof_log_loss']:.4f} "
            f"nested_tier={nm['nested_tier']:15s} fs={nm['false_switch_rate']:.4f} ({nm['false_switch_numer']}/{nm['false_switch_denom']}) "
            f"rec={nm['recall_rate']:.4f} ({nm['recall_numer']}/{nm['recall_denom']}) inv={c['invariance']['max_abs_diff']}",
            flush=True,
        )
        print("  diag_pareto:", json.dumps(c["diagnostic_pareto_on_outer_probs"]), flush=True)
        for fam in ("push", "move_slider", "turn_on_led", "turn_off_led", "lift", "place", "rotate"):
            if fam in nm["by_family"]:
                d = nm["by_family"][fam]
                print(
                    f"    {fam:14s}: fs={d['fs_numer']}/{d['fs_denom']} ({(d['fs_rate'] or 0)*100:4.1f}%)  "
                    f"rec={d['rec_numer']}/{d['rec_denom']} ({(d['rec_rate'] or 0)*100:4.1f}%)",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
