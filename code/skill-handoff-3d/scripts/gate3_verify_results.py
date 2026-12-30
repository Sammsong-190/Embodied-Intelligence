"""Second-pass CPU verifier. No imports from the report, runner or attribution code."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gate3_closedloop.isolation import load_fold_plan

# Derive the 34 CALVIN task names from the grammar, independently of the
# learned selector. Keep a closed vocabulary to fail on unknown task IDs.
_COLORS = ("blue", "pink", "red")
_TASKS = (
    {f"{op}_{color}_block_{direction}" for op in ("rotate", "push")
     for color in _COLORS for direction in ("left", "right")}
    | {f"lift_{color}_block_{location}" for color in _COLORS
       for location in ("drawer", "slider", "table")}
    | {f"turn_{mode}_{device}" for mode in ("on", "off") for device in ("led", "lightbulb")}
    | {"push_into_drawer", "place_in_drawer", "place_in_slider",
       "move_slider_left", "move_slider_right", "open_drawer", "close_drawer",
       "stack_block", "unstack_block"}
)
TASK_FAMILY = {task: task.split("_", 1)[0] for task in _TASKS}

OUT = ROOT / "outputs/gate3_fold0_closedloop"
OLD = "historical_tau088"
BASE = "baseline_197_tau088"
ARMS = [OLD, BASE, "arm1_lr", "arm2_hgb", "arm3_direct2_lr", "arm4_tau0.65"]
NAMES = ["历史 0.88", "同机 0.88", "Direct-3 LR", "Direct-3 HGB", "Direct-2 LR", "单阈值 0.65"]


def check(row, label):
    if not row:
        raise ValueError(label)


def verify():
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "requires CPU")
    report = json.loads((OUT / "fold0_closedloop_summary.json").read_text())
    md = (OUT / "fold0_closedloop_report.md").read_text()
    plan = load_fold_plan()
    all_ids = sorted(report["pairing"])
    check(all_ids == plan["fold0"], "membership")
    result = {}
    for name in ARMS:
        source = ROOT / "outputs/gate1a_287/chains" if name == OLD else OUT / "runs_197" / name
        rows = {}
        for cid in all_ids:
            path = source / (cid + ".json")
            raw = path.read_bytes()
            digest = report["audit"]["inputs"][str(path.relative_to(ROOT))] if name == OLD else (
                report["evidence"][name]["summary"]["record_sha256"][cid])
            check(hashlib.sha256(raw).hexdigest() == digest, "record digest")
            rec = json.loads(raw)
            check(rec["chain_id"] == cid and rec["sequence"] == report["pairing"][cid]["sequence"], "chain id")
            subs = rec["subtasks"]
            successes = [bool(s["handoff"]) and s["blocks"][-1]["oracle_last"] for s in subs]
            prefix = int(np.cumprod(successes).sum())
            steps = sum(sum(len(b["command_bits"]) for b in s["blocks"]) +
                        sum(len(e["retreat_bits"]) for e in s.get("repair_events", [])) +
                        s.get("tail_steps", 0) for s in subs)
            pair = report["pairing"][cid]["arms"][name]
            check(prefix == pair["prefix"] == rec["true_completed_prefix_at_handoff"], "prefix")
            check(steps == pair["env_steps"] == rec["env_steps"], "step count")
            errors = [sum(bool(s["handoff"]) and not ok for s, ok in zip(subs, successes)),
                      sum(bool(s.get("deferred_high_score")) and not s["handoff"] for s in subs),
                      sum(u and not v for u, v in zip(successes[:-1], successes[1:])),
                      sum(e["oracle_at_trigger"] and not s["oracle_at_final_step"] for s in subs
                          for e in s.get("repair_events", []))]
            queries = [d["kind"] for s in subs for d in s.get("decisions", []) if d["queried"]]
            check(len(queries) == rec.get("snapshots_verified", 0), "visual counts")
            rows[cid] = dict(prefix=prefix, steps=steps, errors=errors, queries=queries, seq=rec["sequence"],
                             tail=len(subs)==5, blocks=sum(len(s["blocks"]) for s in subs),
                             repairs=sum(len(s.get("repair_events", [])) for s in subs))
        result[name] = rows

    def check_interval(delta, stored):
        means = np.random.default_rng(0).choice(delta, size=(10000, len(delta)), replace=True).mean(1)
        ci = np.quantile(means, [.025, .975])
        check(np.allclose(ci, stored["ci95"], atol=1.e-12, rtol=0), "paired bootstrap")
        check(sum(delta>0) == stored["wins"] and sum(delta<0) == stored["losses"]
              and sum(delta==0) == stored["ties"], "win/tie/loss")

    for label, ids in (("all",all_ids), ("natural",plan["natural_fold0"]),
                       ("directed",plan["directed_nonoverlap_fold0"])):
        for name, print_name in zip(ARMS,NAMES):
            rows = [result[name][cid] for cid in ids]
            s = report["statistics"][label][name]
            d = s["details"]
            vec = np.array([r["prefix"] for r in rows])
            steps = np.array([r["steps"] for r in rows])
            win = int((vec==5).sum())
            check(len(ids)==s["n"] and vec.sum()==s["prefix_sum"] and steps.sum()==s["steps_sum"]
                  and win==s["full5"] and s["mean_len"] == vec.mean() and s["mean_steps"] == steps.mean(), "metrics")
            check(sum(r["tail"] for r in rows) == d["tail"]["reached"] and
                  sum(r["repairs"] for r in rows) == d["repair"].get("total",0), "tail and repairs")
            for j, key in enumerate(("premature_handoff","deferred_timeout","post_handoff_next_fail","repair_hurt_cur")):
                check(sum(r["errors"][j] for r in rows) == d["attribution_all"][key], "attribution")
            for kind in ("handoff", "continue", "repair"):
                check(sum(r["queries"].count(kind) for r in rows) == d["queried"].get(kind,0), "actions")
            check(sum(r["blocks"] for r in rows) == sum(d["actions"].values()), "block accounting")
            for family, facts in d["families"].items():
                check(sum(i==r["prefix"] and TASK_FAMILY[t]==family for r in rows
                          for i,t in enumerate(r["seq"])) == facts.get("first_error",0), "first failure")
            for ref, field in ((BASE,"vs_baseline"),(OLD,"vs_historical")):
                delta = vec - np.array([result[ref][cid]["prefix"] for cid in ids])
                check_interval(delta,s[field])
            p = s["vs_baseline"]
            low, high = p["ci95"]
            check(f"| {print_name} | {vec.mean():.4f} |" in md and
                  f"| {win}/{len(ids)} ({win/len(ids):.1%}) | {steps.mean():.1f} |" in md, "Markdown numbers")
            if name != BASE:
                check(f"| {p['delta_mean_len']:+.4f} | [{low:+.3f}, {high:+.3f}] |" in md, "Markdown CI")
        for other in ARMS[3:]:
            d = np.array([result[ARMS[2]][cid]["prefix"]-result[other][cid]["prefix"] for cid in ids])
            check_interval(d,report["lr_paired"][label][other])
    print("Verified 354 paired records, 3 strata, 45 paired CIs, failure counts, action totals and report numbers.")


if __name__ == "__main__":
    verify()
