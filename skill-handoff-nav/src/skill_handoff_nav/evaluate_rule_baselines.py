"""Rule baselines for LocateTarget -> ApproachTarget handoff.

Completion-Only treats visibility as readiness. Handoff-Aware uses the same
visible + interactable + distance rule that defines the ground-truth label.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
JSONL_PATH = PROJECT_ROOT / "outputs" / "dataset" / "handoff_states.jsonl"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
JSON_PATH = METRICS_DIR / "first_experiment_metrics.json"
CSV_PATH = METRICS_DIR / "first_experiment_metrics.csv"
READY_DISTANCE_M = 1.0

FAILURE_TYPES = [
    "ready",
    "target_not_visible",
    "target_visible_but_too_far",
    "target_visible_but_not_interactable",
    "target_visible_but_not_ready",
]
COMPLETION_COLOR = "#d55e00"
HANDOFF_COLOR = "#0072b2"
NEUTRAL_COLOR = "#009e73"


def load_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            rows.append(row)
    if not rows:
        raise ValueError(f"Dataset is empty: {path}")
    return rows


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return False


def completion_only_predict(row: Mapping[str, Any]) -> int:
    return 1 if as_bool(row.get("target_visible")) else 0


def handoff_aware_predict(row: Mapping[str, Any]) -> int:
    distance = row.get("target_distance")
    try:
        distance_value = float(distance)
    except (TypeError, ValueError):
        return 0
    if distance_value != distance_value:
        return 0
    ready = as_bool(row.get("target_visible")) and as_bool(row.get("target_interactable")) and distance_value <= READY_DISTANCE_M
    return 1 if ready else 0


def safe_rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return float(numerator) / float(denominator)


def binary_scores(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Any]:
    if len(y_true) != len(y_pred):
        raise ValueError("Prediction and label lengths differ.")
    tp = fp = tn = fn = 0
    for truth, pred in zip(y_true, y_pred):
        if pred == 1 and truth == 1:
            tp += 1
        elif pred == 1 and truth == 0:
            fp += 1
        elif pred == 0 and truth == 0:
            tn += 1
        elif pred == 0 and truth == 1:
            fn += 1
        else:
            raise ValueError(f"Labels must be 0 or 1, got truth={truth} pred={pred}")
    total = tp + fp + tn + fn
    return {
        "accuracy": safe_rate(tp + tn, total),
        "false_advance_count": fp,
        "false_advance_rate": safe_rate(fp, total),
        "precision": safe_rate(tp, tp + fp),
        "recall": safe_rate(tp, tp + fn),
        "confusion_matrix": {
            "labels": [0, 1],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    y_true = [int(row["next_skill_ready"]) for row in rows]
    completion_pred = [completion_only_predict(row) for row in rows]
    handoff_pred = [handoff_aware_predict(row) for row in rows]
    completion = binary_scores(y_true, completion_pred)
    handoff = binary_scores(y_true, handoff_pred)
    complete_count = sum(int(row["current_skill_complete"]) for row in rows)
    ready_count = sum(y_true)
    premature_count = sum(int(row["premature_handoff"]) for row in rows)
    return {
        "sample_count": len(rows),
        "current_skill_complete_count": complete_count,
        "next_skill_ready_count": ready_count,
        "premature_handoff_count": premature_count,
        "premature_handoff_rate": safe_rate(premature_count, len(rows)),
        "premature_handoff_rate_among_complete": safe_rate(premature_count, complete_count),
        "completion_only_accuracy": completion["accuracy"],
        "completion_only_false_advance_count": completion["false_advance_count"],
        "completion_only_false_advance_rate": completion["false_advance_rate"],
        "handoff_aware_accuracy": handoff["accuracy"],
        "handoff_aware_false_advance_count": handoff["false_advance_count"],
        "handoff_aware_false_advance_rate": handoff["false_advance_rate"],
        "completion_only_precision": completion["precision"],
        "completion_only_recall": completion["recall"],
        "handoff_aware_precision": handoff["precision"],
        "handoff_aware_recall": handoff["recall"],
        "confusion_matrix": {
            "completion_only": completion["confusion_matrix"],
            "handoff_aware": handoff["confusion_matrix"],
        },
    }


def grouped_metrics(rows: Sequence[Mapping[str, Any]], key: str, known_keys: Sequence[str] | None = None) -> Dict[str, Dict[str, Any]]:
    buckets: MutableMapping[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row[key])].append(row)
    ordered = list(known_keys) if known_keys is not None else sorted(buckets)
    if known_keys is None:
        ordered = sorted(buckets)
    else:
        for name in buckets:
            if name not in ordered:
                ordered.append(name)
    metrics: Dict[str, Dict[str, Any]] = {}
    for name in ordered:
        group_rows = buckets.get(name, [])
        if not group_rows:
            metrics[name] = {
                "sample_count": 0,
                "current_skill_complete_count": 0,
                "next_skill_ready_count": 0,
                "premature_handoff_count": 0,
                "premature_handoff_rate": 0.0,
                "completion_only_accuracy": 0.0,
                "completion_only_false_advance_rate": 0.0,
                "handoff_aware_accuracy": 0.0,
                "handoff_aware_false_advance_rate": 0.0,
                "completion_only_precision": 0.0,
                "completion_only_recall": 0.0,
                "handoff_aware_precision": 0.0,
                "handoff_aware_recall": 0.0,
            }
            continue
        summary = summarize(group_rows)
        keep = [
            "sample_count",
            "current_skill_complete_count",
            "next_skill_ready_count",
            "premature_handoff_count",
            "premature_handoff_rate",
            "completion_only_accuracy",
            "completion_only_false_advance_rate",
            "handoff_aware_accuracy",
            "handoff_aware_false_advance_rate",
            "completion_only_precision",
            "completion_only_recall",
            "handoff_aware_precision",
            "handoff_aware_recall",
        ]
        metrics[name] = {item: summary[item] for item in keep}
    return metrics


def flatten_rows(scope: str, metrics: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "scope": scope,
        "sample_count": metrics["sample_count"],
        "current_skill_complete_count": metrics["current_skill_complete_count"],
        "next_skill_ready_count": metrics["next_skill_ready_count"],
        "premature_handoff_count": metrics["premature_handoff_count"],
        "premature_handoff_rate": metrics["premature_handoff_rate"],
        "completion_only_accuracy": metrics["completion_only_accuracy"],
        "completion_only_false_advance_rate": metrics["completion_only_false_advance_rate"],
        "handoff_aware_accuracy": metrics["handoff_aware_accuracy"],
        "handoff_aware_false_advance_rate": metrics["handoff_aware_false_advance_rate"],
        "completion_only_precision": metrics["completion_only_precision"],
        "completion_only_recall": metrics["completion_only_recall"],
        "handoff_aware_precision": metrics["handoff_aware_precision"],
        "handoff_aware_recall": metrics["handoff_aware_recall"],
    }


def write_csv(overall: Mapping[str, Any], by_scene: Mapping[str, Any], by_object: Mapping[str, Any], by_failure: Mapping[str, Any]) -> None:
    records = [flatten_rows("overall", overall)]
    records.extend(flatten_rows(f"scene:{name}", metrics) for name, metrics in by_scene.items())
    records.extend(flatten_rows(f"object:{name}", metrics) for name, metrics in by_object.items())
    records.extend(flatten_rows(f"failure:{name}", metrics) for name, metrics in by_failure.items())
    pd.DataFrame.from_records(records).to_csv(CSV_PATH, index=False)


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_premature_by_scene(by_scene: Mapping[str, Mapping[str, Any]]) -> None:
    names = list(by_scene)
    values = [by_scene[name]["premature_handoff_rate"] for name in names]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(names, values, color=COMPLETION_COLOR, label="Premature handoff rate")
    ax.set_title("Premature Handoff Rate by Scene")
    ax.set_xlabel("Scene")
    ax.set_ylabel("Premature handoff rate")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.tick_params(axis="x", rotation=35)
    save_figure(fig, FIGURES_DIR / "premature_handoff_rate_by_scene.png")


def plot_false_advance(overall: Mapping[str, Any], by_scene: Mapping[str, Mapping[str, Any]]) -> None:
    names = ["All"] + list(by_scene)
    completion = [overall["completion_only_false_advance_rate"]] + [
        by_scene[name]["completion_only_false_advance_rate"] for name in by_scene
    ]
    handoff = [overall["handoff_aware_false_advance_rate"]] + [
        by_scene[name]["handoff_aware_false_advance_rate"] for name in by_scene
    ]
    positions = list(range(len(names)))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar([p - width / 2 for p in positions], completion, width=width, color=COMPLETION_COLOR, label="Completion-Only")
    ax.bar([p + width / 2 for p in positions], handoff, width=width, color=HANDOFF_COLOR, label="Handoff-Aware")
    ax.set_title("False Advance Rate: Completion-Only vs Handoff-Aware")
    ax.set_xlabel("Scene")
    ax.set_ylabel("False advance rate")
    ax.set_xticks(positions)
    ax.set_xticklabels(names, rotation=35)
    ax.set_ylim(0, 1)
    ax.legend()
    save_figure(fig, FIGURES_DIR / "false_advance_rate_comparison.png")


def plot_failure_counts(by_failure: Mapping[str, Mapping[str, Any]]) -> None:
    names = list(by_failure)
    values = [by_failure[name]["sample_count"] for name in names]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(names, values, color=NEUTRAL_COLOR, label="Samples")
    ax.set_title("Sample Count by Failure Type")
    ax.set_xlabel("Failure type")
    ax.set_ylabel("Sample count")
    ax.legend()
    ax.tick_params(axis="x", rotation=25)
    save_figure(fig, FIGURES_DIR / "failure_type_counts.png")


def plot_distance(rows: Sequence[Mapping[str, Any]]) -> None:
    distances = []
    for row in rows:
        try:
            value = float(row["target_distance"])
        except (KeyError, TypeError, ValueError):
            continue
        if value == value:
            distances.append(value)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(distances, bins=30, color="#0072b2", edgecolor="white", label="Target distance")
    ax.axvline(READY_DISTANCE_M, color=COMPLETION_COLOR, linestyle="--", linewidth=2, label="Ready distance 1.0m")
    ax.set_title("Target Distance Distribution")
    ax.set_xlabel("Target distance (m)")
    ax.set_ylabel("Sample count")
    ax.legend()
    save_figure(fig, FIGURES_DIR / "target_distance_distribution.png")


def plot_skill_counts(overall: Mapping[str, Any]) -> None:
    names = ["current_skill_complete", "next_skill_ready"]
    values = [overall["current_skill_complete_count"], overall["next_skill_ready_count"]]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.bar(names, values, color=[COMPLETION_COLOR, HANDOFF_COLOR], label="Sample count")
    ax.set_title("LocateTarget Complete vs ApproachTarget Ready")
    ax.set_xlabel("Skill state")
    ax.set_ylabel("Sample count")
    ax.legend()
    save_figure(fig, FIGURES_DIR / "skill_state_counts.png")


def failure_type_counts(rows: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    counts = {name: 0 for name in FAILURE_TYPES}
    for row in rows:
        name = str(row.get("failure_type"))
        counts[name] = counts.get(name, 0) + 1
    return counts


def main() -> None:
    rows = load_rows(JSONL_PATH)
    overall = summarize(rows)
    by_scene = grouped_metrics(rows, "scene")
    by_object = grouped_metrics(rows, "target_object_type")
    by_failure = grouped_metrics(rows, "failure_type", FAILURE_TYPES)
    payload = dict(overall)
    payload["metrics_by_scene"] = by_scene
    payload["metrics_by_object_type"] = by_object
    payload["metrics_by_failure_type"] = by_failure
    payload["failure_type_counts"] = failure_type_counts(rows)
    payload["definitions"] = {
        "false_advance": "predict next_skill_ready=1 while the true next_skill_ready=0",
        "false_advance_rate": "false_advance_count / sample_count",
        "premature_handoff_rate": "premature_handoff_count / sample_count",
        "premature_handoff_rate_among_complete": "premature_handoff_count / current_skill_complete_count",
        "positive_class": "next_skill_ready=1",
        "precision_recall_zero_division": 0,
        "handoff_aware_rule": "visible and interactable and distance <= 1.0",
        "completion_only_rule": "visible",
        "note": (
            "Handoff-Aware uses the same predicate as the ground-truth next_skill_ready label. "
            "Its false advance rate is expected to be zero. The empirical result is how often "
            "Completion-Only advances while ApproachTarget is not ready."
        ),
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_csv(overall, by_scene, by_object, by_failure)
    plot_premature_by_scene(by_scene)
    plot_false_advance(overall, by_scene)
    plot_failure_counts(by_failure)
    plot_distance(rows)
    plot_skill_counts(overall)

    print(json.dumps({key: overall[key] for key in (
        "sample_count",
        "current_skill_complete_count",
        "next_skill_ready_count",
        "premature_handoff_count",
        "premature_handoff_rate",
        "completion_only_accuracy",
        "completion_only_false_advance_rate",
        "handoff_aware_accuracy",
        "handoff_aware_false_advance_rate",
    )}, indent=2))
    print(f"metrics_json={JSON_PATH}")
    print(f"metrics_csv={CSV_PATH}")
    print(f"figures_dir={FIGURES_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(f"command: {' '.join(sys.argv)}", file=sys.stderr)
        print(f"python: {sys.executable}", file=sys.stderr)
        raise
