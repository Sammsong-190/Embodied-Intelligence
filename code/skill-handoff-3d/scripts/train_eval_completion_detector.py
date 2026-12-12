#!/usr/bin/env python3
"""Fit the completion detector on chains 0..79 and score chains 80..99 once.

The validation chains are loaded only after C, tau, and m are frozen. This
script does not open a simulator and does not start Gate 1.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
FLOWER_ROOT = Path("/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
N_BOOTSTRAP = 2000


def _dumps(payload) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = payload if isinstance(payload, str) else _dumps(payload)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _load_segments(chain_ids):
    from collect_train_calib_100 import chain_dir, read_complete

    segments = []
    coverage = []
    for index, chain_id in enumerate(chain_ids):
        directory = chain_dir(chain_id)
        if read_complete(directory, chain_id) is None:
            raise RuntimeError(f"chain {index} {chain_id} is not a complete Train-Calib record")
        main = json.loads((directory / "main.json").read_text(encoding="utf-8"))
        features = json.loads((directory / "features.json").read_text(encoding="utf-8"))
        labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
        by_id = {row["id"]: row for row in labels["rows"]}
        grouped = {}
        for feature in features["rows"]:
            label = by_id[feature["id"]]
            row = dict(feature)
            row["chain_id"] = chain_id
            row["y"] = int(label["y"])
            row["oracle_steps"] = list(label["oracle_steps"])
            row["intra_success_reverted"] = bool(label["intra_success_reverted"])
            grouped.setdefault(int(feature["subtask_idx"]), []).append(row)
        for subtask in main["subtasks"]:
            rows = sorted(grouped[int(subtask["index"])], key=lambda item: (int(item["t"]), item["source"] != "probe"))
            labels_y = [int(item["y"]) for item in rows]
            intra_only = all(value == 0 for value in labels_y) and any(item["intra_success_reverted"] for item in rows)
            segments.append(
                {
                    "chain_index": index,
                    "chain_id": chain_id,
                    "subtask_idx": int(subtask["index"]),
                    "name": subtask["name"],
                    "rows": rows,
                    "intra_only": intra_only,
                    "truncated_360": subtask["second_boundary"] == "truncated_360",
                    "second_boundary": subtask["second_boundary"],
                }
            )
            coverage.append(subtask["name"])
    return segments, coverage


def _matrix(segments):
    from skill_handoff_3d.completion_features import public_feature_vector, segment_sample_weights

    groups = []
    rows = []
    owners = []
    for segment in segments:
        groups.append(segment["rows"])
        for row in segment["rows"]:
            rows.append(row)
            owners.append(segment)
    if not rows:
        raise RuntimeError("no boundary rows")
    values = __import__("numpy").stack([public_feature_vector(row) for row in rows])
    targets = __import__("numpy").asarray([int(row["y"]) for row in rows], dtype=int)
    weights = segment_sample_weights(groups)
    return values, targets, weights, rows, owners


def _fit(values, targets, weights, C):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from skill_handoff_3d.completion_features import weighted_mean_scale

    if len(set(targets.tolist())) < 2:
        raise RuntimeError("a fit fold does not contain both labels")
    mean, scale, var = weighted_mean_scale(values, weights)
    scaled = (values - mean) / scale
    classifier = LogisticRegression(C=float(C), solver="lbfgs", max_iter=2000, tol=1e-8, random_state=0)
    classifier.fit(scaled, targets, sample_weight=weights)
    if classifier.classes_.tolist() != [0, 1]:
        raise RuntimeError(f"unexpected classes {classifier.classes_.tolist()}")
    coef = np.ascontiguousarray(classifier.coef_.reshape(-1), dtype=np.float64)
    intercept = float(classifier.intercept_.reshape(-1)[0])
    return mean, scale, var, coef, intercept


def _probabilities(values, mean, scale, coef, intercept):
    import numpy as np
    from skill_handoff_3d.completion_features import linear_scores

    decision = linear_scores(values, mean, scale, coef, intercept)
    return np.where(decision >= 0.0, 1.0 / (1.0 + np.exp(-np.clip(decision, -500.0, 500.0))), np.exp(np.clip(decision, -500.0, 500.0)) / (1.0 + np.exp(np.clip(decision, -500.0, 500.0))))


def _segment_log_loss(segments, probs_by_key) -> float:
    import numpy as np

    losses = []
    for segment in segments:
        row_losses = []
        for row in segment["rows"]:
            probability = float(probs_by_key[(row["chain_id"], row["id"])])
            probability = min(1.0 - 1e-12, max(1e-12, probability))
            y_value = int(row["y"])
            row_losses.append(-(y_value * np.log(probability) + (1 - y_value) * np.log(1.0 - probability)))
        losses.append(float(np.mean(row_losses)))
    return float(np.mean(losses))


def _folds(n_train: int = 80, n_folds: int = 5):
    if n_train % n_folds != 0:
        raise RuntimeError("training chains do not divide into equal folds")
    width = n_train // n_folds
    return [list(range(fold * width, (fold + 1) * width)) for fold in range(n_folds)]


def _subset(segments, indices):
    chosen = set(indices)
    return [segment for segment in segments if segment["chain_index"] in chosen]


def _score_with_probs(segments, probs_by_key, tau, streak):
    from skill_handoff_3d.completion_features import score_segments

    scored = []
    for segment in segments:
        boundaries = []
        for row in segment["rows"]:
            boundaries.append(
                {
                    "t": int(row["t"]),
                    "y": int(row["y"]),
                    "score": float(probs_by_key[(row["chain_id"], row["id"])]),
                }
            )
        scored.append(
            {
                "boundaries": boundaries,
                "intra_only": bool(segment["intra_only"]),
                "truncated_360": bool(segment["truncated_360"]),
            }
        )
    return score_segments(scored, tau, streak)


def _coverage(names, annotations):
    universe = sorted(annotations)
    if len(universe) != 34:
        raise RuntimeError(f"annotation file has {len(universe)} tasks, expected 34")
    present = sorted(set(names))
    missing = [name for name in universe if name not in set(present)]
    return {"present": len(present), "total": 34, "missing": missing}


def _bootstrap(segments, probs_by_key, tau, streak):
    import numpy as np

    grouped = {}
    for segment in segments:
        grouped.setdefault(segment["chain_index"], []).append(segment)
    indices = sorted(grouped)
    rng = np.random.default_rng(0)
    false_rates = []
    recalls = []
    for _ in range(N_BOOTSTRAP):
        draw = rng.choice(indices, size=len(indices), replace=True)
        sample = []
        for index in draw:
            sample.extend(grouped[int(index)])
        metrics = _score_with_probs(sample, probs_by_key, tau, streak)
        if metrics["false_switch_denom"]:
            false_rates.append(metrics["false_switch_rate"])
        if metrics["recall_denom"]:
            recalls.append(metrics["recall_rate"])
    def interval(values):
        if not values:
            return None
        array = np.asarray(values, dtype=np.float64)
        return [float(np.percentile(array, 2.5)), float(np.percentile(array, 97.5))]

    return {
        "n": N_BOOTSTRAP,
        "seed": 0,
        "unit": "chain",
        "false_switch_interval": interval(false_rates),
        "recall_interval": interval(recalls),
        "false_switch_samples": len(false_rates),
        "recall_samples": len(recalls),
    }


def _sha256sums(directory: Path) -> None:
    lines = []
    for path in sorted(item for item in directory.rglob("*") if item.is_file()):
        if path.name == "SHA256SUMS":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(directory).as_posix()}")
    _write(directory / "SHA256SUMS", "\n".join(lines) + "\n")


def train_and_evaluate() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np
    from skill_handoff_3d.completion_features import (
        FEATURE_VERSION,
        iter_tau,
        privileged_invariance,
        select_C,
        select_operating_point,
        whitelist_document,
    )
    from smoke_flower_calvin import load_annotations

    from collect_train_calib_100 import N_CHAINS, OUT_DIR, PROTOCOL_VERSION, calib_ids

    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
        raise RuntimeError("detector training must stay on CPU")
    selection, ids = calib_ids()
    if len(ids) != N_CHAINS:
        raise RuntimeError("Train-Calib prefix is not 100 chains")
    train_ids = ids[:80]
    train_segments, train_names = _load_segments(train_ids)
    folds = _folds()
    fold_rows = []
    for fold, indices in enumerate(folds):
        fold_rows.append(
            {
                "fold": fold,
                "chain_indices": indices,
                "chain_ids": [train_ids[index] for index in indices],
            }
        )
    oof_losses = {}
    oof_probs = {float(C): {} for C in C_GRID}
    for C in C_GRID:
        for fold, held in enumerate(folds):
            fit_index = [index for index in range(80) if index not in set(held)]
            fit_segments = _subset(train_segments, fit_index)
            held_segments = _subset(train_segments, held)
            values, targets, weights, _rows, _owners = _matrix(fit_segments)
            mean, scale, _var, coef, intercept = _fit(values, targets, weights, C)
            held_values, _targets, _weights, held_rows, _held_owners = _matrix(held_segments)
            probabilities = _probabilities(held_values, mean, scale, coef, intercept)
            for row, probability in zip(held_rows, probabilities):
                oof_probs[float(C)][(row["chain_id"], row["id"])] = float(probability)
            print(f"oof C={C} fold={fold} rows={len(held_rows)}", flush=True)
        oof_losses[float(C)] = _segment_log_loss(train_segments, oof_probs[float(C)])
        print(f"oof C={C} log_loss={oof_losses[float(C)]}", flush=True)
    chosen_C = select_C(oof_losses)
    candidates = []
    for streak in (1, 2):
        for tau in iter_tau():
            metrics = _score_with_probs(train_segments, oof_probs[chosen_C["C"]], tau, streak)
            candidates.append(metrics)
    operating = select_operating_point(candidates)
    selected = operating["selected"]
    values, targets, weights, rows, _owners = _matrix(train_segments)
    mean, scale, var, coef, intercept = _fit(values, targets, weights, chosen_C["C"])
    train_prob = _probabilities(values, mean, scale, coef, intercept)
    # The frozen head is the numpy expit of the stored weights. Confirm it matches this refit.
    if not np.isfinite(train_prob).all():
        raise RuntimeError("refit probabilities are not finite")
    val_ids = ids[80:]
    val_segments, val_names = _load_segments(val_ids)
    for segment in val_segments:
        segment["chain_index"] = 80 + int(segment["chain_index"])
    val_values, _val_targets, _val_weights, val_rows, _val_owners = _matrix(val_segments)
    val_prob = _probabilities(val_values, mean, scale, coef, intercept)
    val_probs = {(row["chain_id"], row["id"]): float(probability) for row, probability in zip(val_rows, val_prob)}
    validation = _score_with_probs(val_segments, val_probs, selected["tau"], selected["m"])
    validation["bootstrap_95"] = _bootstrap(val_segments, val_probs, selected["tau"], selected["m"])
    sample = [dict(row) for row in rows[:4]]
    invariance = privileged_invariance(sample, mean, scale, coef, intercept)
    if not invariance["passed"] or invariance["max_abs_diff"] != 0.0:
        raise RuntimeError(f"frozen detector failed the privileged-column check: {invariance}")
    feat_dim = int(np.asarray(rows[0]["feat"]["shape"])[0]) if False else None
    from skill_handoff_3d.completion_features import unpack_array

    feat_dim = int(unpack_array(rows[0]["feat"]).shape[0])
    robot_dim = int(unpack_array(rows[0]["robot_obs"]).shape[0])
    annotations = load_annotations()
    package = OUT_DIR / "frozen_completion_detector"
    if package.exists():
        import shutil

        shutil.rmtree(package)
    package.mkdir(parents=True)
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "feature_version": FEATURE_VERSION,
        "ordered_ids_sha256": selection["ordered_ids_sha256"],
        "train_indices": list(range(80)),
        "validation_indices": list(range(80, 100)),
        "chain_ids": ids,
        "gate1_started": False,
    }
    _write(package / "chain_manifest.json", manifest)
    _write(package / "folds.json", {"scheme": "contiguous blocks of 16 by Train-Calib index", "folds": fold_rows})
    _write(package / "whitelist.json", whitelist_document(feat_dim, robot_dim))
    _write(
        package / "scaler.json",
        {
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "var": var.tolist(),
            "weighting": "each segment sums to 1; each boundary has weight 1/N_s",
        },
    )
    _write(
        package / "weights.json",
        {
            "C": chosen_C["C"],
            "coef": coef.tolist(),
            "intercept": intercept,
            "classes": [0, 1],
            "probability": "expit(scaled_features @ coef + intercept)",
        },
    )
    _write(
        package / "operating_point.json",
        {
            "C_selection": chosen_C,
            "tier": operating["tier"],
            "tau": selected["tau"],
            "m": selected["m"],
            "oof": selected,
        },
    )
    _write(package / "oof_grid.json", {"C": chosen_C["C"], "candidates": candidates})
    _write(package / "invariance.json", invariance)
    report = {
        "tier": operating["tier"],
        "C": chosen_C["C"],
        "tau": selected["tau"],
        "m": selected["m"],
        "oof_log_loss": chosen_C["oof_log_loss"],
        "oof_metrics": selected,
        "train_coverage": _coverage(train_names, annotations),
        "validation_coverage": _coverage(val_names, annotations),
        "validation": validation,
        "invariance_max_abs_diff": invariance["max_abs_diff"],
        "n_train_segments": len(train_segments),
        "n_validation_segments": len(val_segments),
        "n_train_rows": int(len(rows)),
        "n_validation_rows": int(len(val_rows)),
        "gate1_started": False,
    }
    _write(package / "validation_report.json", report)
    _sha256sums(package)
    _write(OUT_DIR / "detector_report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return 0


def main():
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(FLOWER_ROOT))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    raise SystemExit(train_and_evaluate())


if __name__ == "__main__":
    main()
