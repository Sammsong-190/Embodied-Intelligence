"""Fold-0 closed-loop summary. CPU only."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/gate3_fold0_closedloop"
CHAIN_DIR = ROOT / "outputs/gate1a_287/chains"


def _load_runs(arm: str, chain_ids) -> list:
    rows = []
    for cid in chain_ids:
        path = OUT / "runs" / arm / f"{cid}.json"
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    return rows


def _anchor(chain_ids) -> dict:
    rows = []
    for cid in chain_ids:
        rec = json.loads((CHAIN_DIR / f"{cid}.json").read_text(encoding="utf-8"))
        rows.append(rec)
    return {
        "mean_len": float(np.mean([r["true_completed_prefix_at_handoff"] for r in rows])),
        "full5": int(sum(r["true_completed_prefix_at_handoff"] == 5 for r in rows)),
        "mean_steps": float(np.mean([r["env_steps"] for r in rows])),
        "by_chain": {r["chain_id"]: r for r in rows},
    }


def _bootstrap_delta(deltas, seed=0, draws=10000):
    rng = np.random.default_rng(seed)
    deltas = np.asarray(deltas, dtype=np.float64)
    n = len(deltas)
    index = rng.integers(0, n, size=(draws, n))
    means = deltas[index].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"delta_mean": float(deltas.mean()), "ci95": [float(lo), float(hi)], "B": draws, "seed": seed}


def _arm_stats(records, anchor, chain_ids, natural_ids, directed_ids) -> dict:
    lengths = [r["true_completed_prefix_at_handoff"] for r in records]
    steps = [r["env_steps"] for r in records]
    deltas = [
        r["true_completed_prefix_at_handoff"] - anchor["by_chain"][r["chain_id"]]["true_completed_prefix_at_handoff"]
        for r in records
    ]
    def stratum(ids):
        subset = [r for r in records if r["chain_id"] in ids]
        return {
            "n": len(subset),
            "mean_len": float(np.mean([r["true_completed_prefix_at_handoff"] for r in subset])),
            "full5": int(sum(r["true_completed_prefix_at_handoff"] == 5 for r in subset)),
            "mean_steps": float(np.mean([r["env_steps"] for r in subset])),
        }
    actions = {"direct_continue": 0, "direct_handoff": 0, "direct_repair": 0}
    interventions = []
    returns_088 = 0
    attr = {"premature_handoff": 0, "deferred_timeout": 0, "post_handoff_next_fail": 0, "repair_hurt_cur": 0}
    tail = {"n": 0, "handoff": 0, "timeout": 0, "premature_handoff": 0}
    oracle_reads = 0
    for rec in records:
        oracle_reads += int(rec.get("oracle_online_reads") or 0)
        for sub in rec["subtasks"]:
            interventions.append(int(sub.get("interventions_used") or 0))
            returns_088 += int(sub.get("default_088_returns") or 0)
            for dec in sub.get("decisions") or []:
                if dec.get("queried") and dec.get("arm") in actions:
                    actions[dec["arm"]] += 1
            if sub["index"] == 4:
                tail["n"] += 1
                tail["handoff"] += int(sub.get("handoff") is not None)
                tail["timeout"] += int(sub.get("handoff") is None)
        for key, value in rec["attribution"]["counts"].items():
            attr[key] += int(value)
        for row in rec["attribution"]["chain_tail_subtask_4"]:
            tail["premature_handoff"] += int(row["premature_handoff"])
    return {
        "n": len(records),
        "mean_len": float(np.mean(lengths)),
        "full5": int(sum(x == 5 for x in lengths)),
        "full5_rate": float(sum(x == 5 for x in lengths) / len(lengths)),
        "mean_steps": float(np.mean(steps)),
        "delta_steps": float(np.mean(steps) - anchor["mean_steps"]),
        "paired_delta_mean_len": _bootstrap_delta(deltas),
        "natural_21": stratum(set(natural_ids)),
        "directed_38": stratum(set(directed_ids)),
        "actions": actions,
        "intervention_hist": {str(k): interventions.count(k) for k in sorted(set(interventions))},
        "default_088_returns": returns_088,
        "attribution": attr,
        "subtask_4": tail,
        "oracle_online_reads": oracle_reads,
    }


def write_report(arms, audit) -> dict:
    from gate3_closedloop.isolation import load_fold_plan
    from gate3_closedloop.probe_t0 import probe

    plan = load_fold_plan()
    anchor = _anchor(plan["fold0"])
    payload = {
        "anchor_gate1a": {k: anchor[k] for k in ("mean_len", "full5", "mean_steps")},
        "arms": {},
        "task2_probe": probe(),
        "audit": audit,
    }
    lines = ["# Gate 3 Fold-0 closed-loop report", ""]
    lines.append(
        f"Gate 1A anchor on Fold-0: mean_len {anchor['mean_len']:.4f}/5, "
        f"full5 {anchor['full5']}/59, mean_steps {anchor['mean_steps']:.1f}."
    )
    lines.append("")
    for arm in arms:
        records = _load_runs(arm, plan["fold0"])
        stats = _arm_stats(records, anchor, plan["fold0"], plan["natural_fold0"], plan["directed_nonoverlap_fold0"])
        payload["arms"][arm] = stats
        arm_dir = OUT / "summaries"
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / f"{arm}.json").write_text(json.dumps({
            "arm": arm,
            "chains": [
                {
                    "chain_id": r["chain_id"],
                    "true_completed_prefix_at_handoff": r["true_completed_prefix_at_handoff"],
                    "env_steps": r["env_steps"],
                    "attribution": r["attribution"]["counts"],
                }
                for r in records
            ],
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        ci = stats["paired_delta_mean_len"]
        lines.append(f"## {arm}")
        lines.append(
            f"mean_len {stats['mean_len']:.4f}, delta {ci['delta_mean']:.4f}, "
            f"95% CI [{ci['ci95'][0]:.4f}, {ci['ci95'][1]:.4f}], "
            f"full5 {stats['full5']}/59, mean_steps {stats['mean_steps']:.1f}, "
            f"delta_steps {stats['delta_steps']:.1f}."
        )
        lines.append(
            f"Natural-21 mean_len {stats['natural_21']['mean_len']:.4f}, full5 {stats['natural_21']['full5']}/21. "
            f"Directed-38 mean_len {stats['directed_38']['mean_len']:.4f}, full5 {stats['directed_38']['full5']}/38."
        )
        lines.append(f"Actions {stats['actions']}. Attribution {stats['attribution']}. Tail {stats['subtask_4']}.")
        lines.append("")
    probe_rep = payload["task2_probe"]
    lines.append("## Task 2 read-only probe")
    lines.append(probe_rep["scene_obs_storage"])
    lines.append(
        f"Candidate JSON scene_obs/reset_state counts: {probe_rep['candidate_json_with_scene_obs_or_reset_state']}."
    )
    lines.append(probe_rep["shortest_lossless_path"])
    lines.append(f"Estimated replay: {probe_rep['estimated_replay']}.")
    lines.append("")
    lines.append("## Audit")
    for key in (
        "git_revision", "code_dirty", "gate_dev_opened", "locked_test_opened",
        "oracle_online_reads", "parity_max_abs_diff", "gpu3_wrapper_exit", "restore_verify_exit",
    ):
        lines.append(f"- {key}: {audit.get(key)}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fold0_closedloop_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (OUT / "fold0_closedloop_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def git_revision() -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
