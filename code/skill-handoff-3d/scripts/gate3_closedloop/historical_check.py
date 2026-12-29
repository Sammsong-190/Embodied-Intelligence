"""Reconstruct the failed cross-host autonomy gate and its two-chain CPU control."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from gate3_closedloop.isolation import load_fold_plan, smoke_ids
from gate3_closedloop.runtime import compare_alignment, atomic_write

OUT = ROOT / "outputs/gate3_fold0_closedloop"
FAILED = OUT / "runs/197_historical_333f238"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ids = smoke_ids(load_fold_plan())
    summary = read(FAILED / "summary.json")
    wrapper = read(FAILED / "wrapper.json")
    deployment = read(FAILED / "gate3_deploy.json")
    if (summary["passed"] or wrapper["exit"] != 1 or summary["n"] != 0
            or summary["git_revision"] != wrapper["git_revision"]
            or summary["git_revision"] != deployment["git_revision"]
            or wrapper["deployment_sha256"] != sha(FAILED / "gate3_deploy.json")
            or len(summary["alignment"]) != 1 or summary["alignment"][0]["passed"]):
        raise RuntimeError("unexpected original failed gate")
    replay = [json.loads(line) for line in (ROOT / "logs/g3_replay_cpu_full.jsonl").read_text().splitlines()]
    if [r["chain_id"] for r in replay] != ids:
        raise RuntimeError("CPU replay chain selection mismatch")
    for cid, result in zip(ids, replay):
        archive = ROOT / "outputs/gate1a_287/chains" / (cid + ".json")
        if (sha(archive) != deployment["inputs"][str(archive.relative_to(ROOT))]
                or read(archive)["env_steps"] != result["steps"] or result["steps"] != result["n_blocks"] * 10
                or result["peak_abs_tcp"] != 0 or not result["rgb_both_matched"] or not result["truth_matched"]
                or not result["cpu_only"] or result["exit"]):
            raise RuntimeError("invalid full CPU replay evidence")
    cid = summary["alignment"][0]["chain_id"]
    if cid != ids[1]:
        raise RuntimeError("unexpected failed sample")
    current = FAILED / (cid + ".json")
    archive = ROOT / "outputs/gate1a_287/chains" / (cid + ".json")
    new, old = read(current), read(archive)
    if dict(chain_id=cid, **compare_alignment(new, old)) != summary["alignment"][0]:
        raise RuntimeError("failure was not reproduced from raw evidence")
    fields = ("env_steps", "true_completed_prefix_at_handoff")
    deltas = []
    for k in range(2):
        x, y = [r["subtasks"][0]["blocks"][k] for r in (new, old)]
        u, v = [np.asarray(b["command_bits"], dtype=np.uint32).view(np.float32) for b in (x, y)]
        deltas.append(dict(t=x["t_phys"], unequal_commands=int(np.count_nonzero(u != v)),
                           scalars=int(u.size), max_abs_command=float(np.abs(u - v).max()),
                           detector_abs=abs(x["detector_score"] - y["detector_score"]),
                           static_same=x["rgb_static_sha256"] == y["rgb_static_sha256"],
                           gripper_same=x["rgb_gripper_sha256"] == y["rgb_gripper_sha256"]))
    def stats(row):
        return dict(**{k: row[k] for k in fields}, subtask_steps=[s["t_phys"] for s in row["subtasks"]])
    data = dict(autonomous_historical_alignment="FAIL", stage="align_tau088",
                registered_smoke_ids=ids, summary=summary, wrapper=wrapper, old=stats(old),
                observed=stats(new), first_two_blocks=deltas, command_replay_cpu=replay,
                record_sha256=sha(current), archive_sha256=sha(archive),
                historical_revision=read(archive.parent.parent / "summary.json")["git_revision"],
                interpretation="A small first-chunk action difference precedes the detector and arbiter. "
                "Physics and rendering reproduce given fixed commands. The historical initial frames and "
                "noise digests are unavailable, so the exact cause of autonomous drift is unresolved.")
    atomic_write(OUT / "historical_alignment_failure.json", data)
    print(json.dumps(dict(old=data["old"], observed=data["observed"], first_two_blocks=deltas)))


if __name__ == "__main__":
    main()
