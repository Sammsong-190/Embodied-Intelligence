#!/usr/bin/env python3
"""Pure-CPU 80-chain (0..79) 5-fold OOF pre-screen of V2 completion detector candidates.

Never loads chains 80..99. Leaves hold_gpu2 untouched and does not start Gate 1.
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
OUT_DIR = ROOT / "outputs" / "calib_100" / "v2_prescreen_80"
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
HGB_GRID = [
    {"max_iter": mi, "max_depth": md, "l2_regularization": l2, "learning_rate": 0.05, "pca_dim": 32}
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


def _family_breakdown(segments, probs_by_key, tau: float, m: int) -> dict:
    from skill_handoff_3d.completion_features import first_trigger

    by_fam = defaultdict(lambda: [0, 0, 0, 0, 0])
    for seg in segments:
        f = _fam(seg["name"])
        bs = [{"t": int(r["t"]), "y": int(r["y"]), "score": float(probs_by_key[(r["chain_id"], r["id"])])} for r in seg["rows"]]
        pos = [r for r in bs if r["y"] == 1]
        neg = [r for r in bs if r["y"] == 0]
        trig = first_trigger(bs, tau, m)
        by_fam[f][0] += 1
        if neg:
            by_fam[f][1] += 1
        if pos:
            by_fam[f][3] += 1
        if trig is not None:
            if trig["y"] == 0:
                by_fam[f][2] += 1
            elif pos:
                by_fam[f][4] += 1
    out = {}
    for f in sorted(by_fam):
        n, fd, fn, rd, rn = by_fam[f]
        out[f] = {
            "segments": n,
            "fs_numer": fn,
            "fs_denom": fd,
            "fs_rate": (fn / fd) if fd else None,
            "rec_numer": rn,
            "rec_denom": rd,
            "rec_rate": (rn / rd) if rd else None,
        }
    return out


def _pareto(cands: list) -> dict:
    out = {}
    for m in (1, 2):
        sub = [c for c in cands if int(c["m"]) == m]
        rows = {}
        for lim in (0.05, 0.08, 0.10, 0.15):
            ok = [c for c in sub if c["false_switch_rate"] is not None and c["false_switch_rate"] <= lim]
            if ok:
                best = max(ok, key=lambda x: (x["recall_rate"], -x["false_switch_rate"], x["tau"]))
                rows[f"fs<={lim:.2f}"] = {
                    "tau": best["tau"],
                    "fs": round(best["false_switch_rate"], 4),
                    "fs_frac": f"{best['false_switch_numer']}/{best['false_switch_denom']}",
                    "rec": round(best["recall_rate"], 4),
                    "rec_frac": f"{best['recall_numer']}/{best['recall_denom']}",
                    "delay_med": best["delay_median"],
                }
            else:
                rows[f"fs<={lim:.2f}"] = None
        out[f"m={m}"] = rows
    return out


def _eval_logistic_mode(train_segments, folds, mode: str) -> dict:
    from sklearn.linear_model import LogisticRegression
    from skill_handoff_3d.completion_features import (
        iter_tau,
        linear_scores,
        segment_sample_weights,
        select_C,
        select_operating_point,
        weighted_mean_scale,
    )
    from skill_handoff_3d.completion_features_v2 import v2_feature_vector, v2_privileged_invariance
    from train_eval_completion_detector import _score_with_probs, _segment_log_loss

    t0 = time.perf_counter()
    seg_rows = []
    for seg in train_segments:
        vecs = np.stack([v2_feature_vector(r, mode) for r in seg["rows"]])
        seg_rows.append((seg, vecs))

    def build_matrix(indices):
        chosen = set(indices)
        groups, xs, ys, rows = [], [], [], []
        for seg, vecs in seg_rows:
            if seg["chain_index"] in chosen:
                groups.append(seg["rows"])
                xs.append(vecs)
                ys.extend(int(r["y"]) for r in seg["rows"])
                rows.extend(seg["rows"])
        return np.vstack(xs), np.asarray(ys, dtype=int), segment_sample_weights(groups), rows

    oof_losses = {}
    oof_probs = {}
    for C in C_GRID:
        probs_map = {}
        for fold, held in enumerate(folds):
            fit_idx = [i for i in range(80) if i not in set(held)]
            X_fit, y_fit, w_fit, _ = build_matrix(fit_idx)
            X_val, _, _, val_rows = build_matrix(held)
            mean, scale, _ = weighted_mean_scale(X_fit, w_fit)
            X_fit_s = (X_fit - mean) / scale
            clf = LogisticRegression(C=float(C), solver="lbfgs", max_iter=2000, tol=1e-8, random_state=0)
            clf.fit(X_fit_s, y_fit, sample_weight=w_fit)
            coef = np.ascontiguousarray(clf.coef_.reshape(-1), dtype=np.float64)
            intercept = float(clf.intercept_.reshape(-1)[0])
            probs = _sigmoid(linear_scores(X_val, mean, scale, coef, intercept))
            for r, p in zip(val_rows, probs):
                probs_map[(r["chain_id"], r["id"])] = float(p)
        loss = _segment_log_loss(train_segments, probs_map)
        oof_losses[float(C)] = loss
        oof_probs[float(C)] = probs_map
        print(f"[{mode}] C={C} oof_log_loss={loss:.6f}", flush=True)

    chosen_C = select_C(oof_losses)
    best_probs = oof_probs[chosen_C["C"]]
    cands = []
    for m in (1, 2):
        for tau in iter_tau():
            cands.append(_score_with_probs(train_segments, best_probs, tau, m))
    op = select_operating_point(cands)
    sel = op["selected"]

    X_all, y_all, w_all, all_rows = build_matrix(list(range(80)))
    mean, scale, _ = weighted_mean_scale(X_all, w_all)
    clf = LogisticRegression(C=float(chosen_C["C"]), solver="lbfgs", max_iter=2000, tol=1e-8, random_state=0)
    clf.fit((X_all - mean) / scale, y_all, sample_weight=w_all)
    coef = np.ascontiguousarray(clf.coef_.reshape(-1), dtype=np.float64)
    intercept = float(clf.intercept_.reshape(-1)[0])
    inv = v2_privileged_invariance(
        all_rows[:16],
        mode,
        score_fn=lambda arr: _sigmoid(linear_scores(arr, mean, scale, coef, intercept)),
    )
    if not inv["passed"]:
        raise RuntimeError(f"invariance failed for {mode}: {inv}")

    return {
        "name": mode,
        "feature_dim": int(X_all.shape[1]),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "C_selection": chosen_C,
        "tier": op["tier"],
        "selected": sel,
        "pareto": _pareto(cands),
        "family_at_selected": _family_breakdown(train_segments, best_probs, sel["tau"], sel["m"]),
        "invariance": inv,
        "oof_probs": {f"{k[0]}::{k[1]}": v for k, v in best_probs.items()},
        "candidates": cands,
    }


def _eval_hgb(train_segments, folds) -> dict:
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from skill_handoff_3d.completion_features import (
        iter_tau,
        segment_sample_weights,
        select_operating_point,
        weighted_mean_scale,
    )
    from skill_handoff_3d.completion_features_v2 import extract_v2_blocks
    from train_eval_completion_detector import _score_with_probs, _segment_log_loss

    t0 = time.perf_counter()
    seg_blocks = []
    for seg in train_segments:
        blks = [extract_v2_blocks(r) for r in seg["rows"]]
        vis = np.stack([b["visual"] for b in blks])
        low_lang = np.stack([np.concatenate([b["low_dim"], b["lang_vec"]]) for b in blks])
        seg_blocks.append((seg, vis, low_lang))

    def build_split(indices):
        chosen = set(indices)
        groups, vis_l, ll_l, ys, rows = [], [], [], [], []
        for seg, vis, ll in seg_blocks:
            if seg["chain_index"] in chosen:
                groups.append(seg["rows"])
                vis_l.append(vis)
                ll_l.append(ll)
                ys.extend(int(r["y"]) for r in seg["rows"])
                rows.extend(seg["rows"])
        return np.vstack(vis_l), np.vstack(ll_l), np.asarray(ys, dtype=int), segment_sample_weights(groups), rows

    fold_data = []
    for fold, held in enumerate(folds):
        fit_idx = [i for i in range(80) if i not in set(held)]
        V_fit, LL_fit, y_fit, w_fit, _ = build_split(fit_idx)
        V_val, LL_val, _, _, val_rows = build_split(held)
        v_mean, v_scale, _ = weighted_mean_scale(V_fit, w_fit)
        pca = PCA(n_components=32, svd_solver="full", random_state=0)
        P_fit = pca.fit_transform((V_fit - v_mean) / v_scale)
        P_val = pca.transform((V_val - v_mean) / v_scale)
        X_fit = np.ascontiguousarray(np.hstack([LL_fit, P_fit]), dtype=np.float64)
        X_val = np.ascontiguousarray(np.hstack([LL_val, P_val]), dtype=np.float64)
        fold_data.append((X_fit, y_fit, w_fit, X_val, val_rows))

    grid_results = []
    best_loss = float("inf")
    best_cfg = None
    best_probs = None
    for cfg in HGB_GRID:
        probs_map = {}
        for X_fit, y_fit, w_fit, X_val, val_rows in fold_data:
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
            for r, p in zip(val_rows, probs):
                probs_map[(r["chain_id"], r["id"])] = float(p)
        loss = _segment_log_loss(train_segments, probs_map)
        grid_results.append({"cfg": cfg, "oof_log_loss": loss})
        print(f"[v2_hgb] {cfg} oof_log_loss={loss:.6f}", flush=True)
        if loss < best_loss:
            best_loss = loss
            best_cfg = cfg
            best_probs = probs_map

    cands = []
    for m in (1, 2):
        for tau in iter_tau():
            cands.append(_score_with_probs(train_segments, best_probs, tau, m))
    op = select_operating_point(cands)
    sel = op["selected"]
    return {
        "name": "v2_hgb",
        "feature_dim": int(fold_data[0][0].shape[1]),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "best_cfg": best_cfg,
        "oof_log_loss": best_loss,
        "grid": grid_results,
        "tier": op["tier"],
        "selected": sel,
        "pareto": _pareto(cands),
        "family_at_selected": _family_breakdown(train_segments, best_probs, sel["tau"], sel["m"]),
        "oof_probs": {f"{k[0]}::{k[1]}": v for k, v in best_probs.items()},
        "candidates": cands,
    }


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(FLOWER_ROOT))

    from collect_train_calib_100 import calib_ids
    from skill_handoff_3d.completion_features_v2 import LANG_ATTR_NAMES, parse_public_lang
    from smoke_flower_calvin import _holder_pids, load_annotations
    from train_eval_completion_detector import _folds, _load_segments

    holders_before = list(_holder_pids())
    ann = load_annotations()
    parsed_map = {}
    for task_name in sorted(ann):
        vec = parse_public_lang(ann[task_name][0])
        active = [LANG_ATTR_NAMES[i] for i, v in enumerate(vec) if v > 0.5]
        parsed_map[task_name] = {"lang": ann[task_name][0], "attrs": active}
    if len(parsed_map) != 34:
        raise RuntimeError(f"expected 34 tasks, got {len(parsed_map)}")

    _, ids = calib_ids()
    train_ids = ids[:80]
    train_segments, _ = _load_segments(train_ids)
    folds = _folds(80, 5)
    print(f"Loaded {len(train_segments)} segments from 80 training chains (chains 80..99 untouched)", flush=True)

    res_main = _eval_logistic_mode(train_segments, folds, "v2_main_effects")
    res_inter = _eval_logistic_mode(train_segments, folds, "v2_lang_interaction")
    res_hgb = _eval_hgb(train_segments, folds)

    holders_after = list(_holder_pids())
    if holders_before != holders_after:
        raise RuntimeError(f"holder changed during CPU prescreen: {holders_before} -> {holders_after}")

    summary = {
        "n_chains": 80,
        "n_segments": len(train_segments),
        "val_chains_loaded": False,
        "holder_unchanged": True,
        "holders": holders_after,
        "parsed_34_tasks": parsed_map,
        "folds": folds,
        "candidates": {},
    }
    for res in (res_main, res_inter, res_hgb):
        name = res["name"]
        _write(OUT_DIR / f"{name}_oof_probs.json", res["oof_probs"])
        _write(OUT_DIR / f"{name}_oof_grid.json", res["candidates"])
        compact = {k: v for k, v in res.items() if k not in ("oof_probs", "candidates")}
        summary["candidates"][name] = compact

    _write(OUT_DIR / "prescreen_summary.json", summary)
    print("=== PRESCREEN SUMMARY ===", flush=True)
    for name, c in summary["candidates"].items():
        ll = c["C_selection"]["oof_log_loss"] if "C_selection" in c else c["oof_log_loss"]
        sel = c["selected"]
        print(
            f"{name:20s} dim={c['feature_dim']:4d} oof_ll={ll:.4f} tier={c['tier']:15s} "
            f"m={sel['m']} tau={sel['tau']:.2f} fs={sel['false_switch_rate']:.4f} ({sel['false_switch_numer']}/{sel['false_switch_denom']}) "
            f"rec={sel['recall_rate']:.4f} ({sel['recall_numer']}/{sel['recall_denom']})",
            flush=True,
        )
        print("  pareto:", json.dumps(c["pareto"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
