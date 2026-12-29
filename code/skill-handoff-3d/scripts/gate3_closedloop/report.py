"""Rebuild Gate 3 results from sealed Fold-0 records on CPU. Fail closed."""
from __future__ import annotations

import collections
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from gate3_fold0_closedloop import ALIGN, BASELINE, MATRIX, ORDER, OUT, REFERENCE, RUNS, SMOKES
from gate3_closedloop.attribution import attribute_chain
from gate3_closedloop.deployment import DEVICE, MANIFEST, sha256
from gate3_closedloop.isolation import load_fold_plan, smoke_ids
from gate3_closedloop.runtime import atomic_write
from gate3_closedloop.snapshots import SNAP_ROOT, verify_snapshot
from gate3_closedloop.threshold_audit import audit_threshold, compare_prefix, compare_repeat
from gate2_offline_selector import TASK_FAMILY, FAMILY_ORDER

OLD = "historical_tau088"
ARMS = [OLD, BASELINE] + MATRIX
NAMES = dict(zip(ARMS, ["历史 0.88", "同机 0.88", "Direct-3 LR", "Direct-3 HGB", "Direct-2 LR", "单阈值 0.65"]))
METRICS = ("premature_handoff", "deferred_timeout", "post_handoff_next_fail", "repair_hurt_cur")
PREFIX = "true_completed_prefix_at_handoff"
Counter = collections.Counter


def read(p):
    return json.loads(p.read_text())


def require(value, reason):
    if not value:
        raise RuntimeError(reason)


def bootstrap(delta):
    x = np.asarray(delta, dtype=np.float64)
    indices = np.random.default_rng(0).integers(0, len(x), (10000, len(x)))
    return np.percentile(x[indices].mean(axis=1), (2.5, 97.5)).tolist()


def compare(a, b, ids):
    dp = np.array([a[c][PREFIX] - b[c][PREFIX] for c in ids])
    ds = np.array([a[c]["env_steps"] - b[c]["env_steps"] for c in ids])
    df = np.array([int(a[c][PREFIX] == 5) - int(b[c][PREFIX] == 5) for c in ids])
    return dict(n=len(ids), delta_mean_len=float(dp.mean()), ci95=bootstrap(dp),
                wins=int(sum(dp > 0)), ties=int(sum(dp == 0)), losses=int(sum(dp < 0)),
                full5_gain=int(sum(df > 0)), full5_loss=int(sum(df < 0)),
                full5_delta_pp=float(df.mean() * 100), delta_steps=float(ds.mean()),
                steps_ci95=bootstrap(ds))


def absolute(records, ids):
    size = len(ids)
    lens = [records[c][PREFIX] for c in ids]
    steps = sum(records[c]["env_steps"] for c in ids)
    return dict(n=size, prefix_sum=sum(lens), mean_len=sum(lens)/size, full5=lens.count(5),
                full5_rate=lens.count(5)/size, steps_sum=steps, mean_steps=steps/size,
                solved_at_least=[sum(v >= i for v in lens) for i in range(1, 6)])


def truth_and_counts(rec):
    subs = rec["subtasks"]
    prefix = next((i for i, s in enumerate(subs) if not s["handoff"] or not s["oracle_at_handoff"]), len(subs))
    require(prefix == rec[PREFIX] and sum(s["t_phys"] for s in subs) == rec["env_steps"], "endpoint totals")
    require(rec["worker_exit"] == 0 and rec["sealed"] and len(subs) <= 5, "failed worker")
    for i, s in enumerate(subs):
        require(i == s["index"] and s["name"] == rec["sequence"][i] and s["t_phys"] <= 360, "subtask")
        if s["handoff"]:
            require(s["handoff"]["t"] == s["t_phys"] and (i == 4 or i+1 < len(subs)), "handoff timing")
        else:
            require(s["t_phys"] == 360 and i+1 == len(subs), "bad timeout")
        require(s["oracle_at_handoff"] == bool(s["handoff"] and s["blocks"][-1]["oracle_last"]), "terminal truth")
        if "completed_ok_final" not in s:
            s["completed_ok_final"] = bool(s["handoff"] and s["oracle_at_handoff"])
        require(s["completed_ok_final"] == bool(s["handoff"] and s["oracle_at_handoff"]), "outcome drift")
    attr = attribute_chain(subs)
    require(rec.get("attribution", attr) == attr, "failure attribution mismatch")
    rec["attribution"] = attr
    return rec

def check_snapshots(rec):
    n = 0
    for s in rec["subtasks"]:
        events = s.get("repair_events", [])
        require(len(events) <= 1 and len(events) == s.get("repairs_used", 0)
                and s.get("interventions_used", 0) <= 2, "intervention budget")
        require(len(s["blocks"]) * 10 + 4*len(events) + s.get("tail_steps", 0) == s["t_phys"], "clock")
        for e in events:
            require(e["cache_cleared"] and e["rearmed"] and e["first_resampled_idx"] == e["discarded_chunk_idx"]+1
                    and e["recovery_steps"] in (10, 20, 30) and len(e["retreat_bits"]) == 4
                    and 360-e["t_phys"] >= 34, "repair integrity")
        by_t = {b["t_phys"]: b for b in s["blocks"]}
        decisions = s.get("decisions", [])
        if "decisions" in s:
            require([d["t_phys"] for d in decisions] == [b["t_phys"] for b in s["blocks"] if not b.get("repair_recovery")],
                    "decision coverage")
        for d in decisions:
            b = by_t[d["t_phys"]]
            require(d["score"] == b["detector_score"] and d["remaining_steps"] == 360-d["t_phys"], "decision evidence")
            if d["queried"]:
                path = SNAP_ROOT / rec["arm"] / f"{rec['chain_id']}_s{s['index']}_t{d['t_phys']}.json"
                verify_snapshot(path, b)
                meta = read(path)
                require(meta["chain_id"] == rec["chain_id"] and meta["t_phys"] == d["t_phys"]
                        and meta["subtask_idx"] == s["index"] and meta["kind"] == d["kind"]
                        and (meta["lang_next"] is None) == (s["index"] == 4), "snapshot metadata")
                n += 1
    require(n == rec["snapshots_verified"], "snapshot count")
    return n

def load_evidence(plan):
    deploy, gate = read(MANIFEST), read(OUT / "gate0_parity.json")
    smoke = smoke_ids(plan)
    digest = sha256(MANIFEST)
    require(deploy["code_dirty"] is False and deploy["fold0"] == plan["fold0"] and deploy["device"] == DEVICE,
            "deployment mismatch")
    require(gate["passed"] and gate["train_eval_disjoint"] and gate["matrix"] == MATRIX
            and gate["parity_max_abs_diff"] < 1e-6 and gate["tau_star"]["tau_star"] == .65, "Gate 0")
    require(sha256(OUT / "gate0_parity.json") == deploy["inputs"]["outputs/gate3_fold0_closedloop/gate0_parity.json"],
            "parity evidence changed")
    for model in gate["models"].values():
        require(model["sha256"] == deploy["inputs"][model["path"]] == sha256(ROOT / model["path"]), "model drift")
    data = {OLD: {}}
    for cid in plan["fold0"]:
        path = ROOT / "outputs/gate1a_287/chains" / (cid + ".json")
        require(sha256(path) == deploy["inputs"][str(path.relative_to(ROOT))], "archive drift")
        r = read(path)
        require(r["chain_id"] == cid, "archive pairing")
        audit_threshold(r, .88)
        data[OLD][cid] = truth_and_counts(r)
    evidence = {}
    prev = None
    for arm in ORDER:
        directory = RUNS / arm
        s, w = read(directory / "summary.json"), read(directory / "wrapper.json")
        ids = sorted(smoke if arm in SMOKES else plan["fold0"])
        require(s["arm"] == w["arm"] == arm and w["exit"] == 0 and s["passed"] and not s["errors"]
                and s["n"] == len(ids) and s["chain_ids"] == ids and sorted(s["record_sha256"]) == ids,
                f"gate membership {arm}")
        require(not (s["locked_test_opened"] or s["gate_dev_opened"] or s["oracle_online_reads"] or s["code_dirty"])
                and s["git_revision"] == w["git_revision"] == deploy["git_revision"]
                and s["deployment_sha256"] == w["deployment_sha256"] == digest, "revision or isolation")
        require(s["device_index"] == 3 and s["target"] == "10.28.0.197" and s["gpu"]["uuid"] == DEVICE["uuid"]
                and s["gpu"]["pci_bus_id"] == DEVICE["pci"] and s["gpu"]["deterministic"]
                and not s["gpu"]["tf32"] and s["workers"] == (2 if arm in SMOKES else 4), "device")
        for name in ("gpu_before", "gpu_after"):
            require(w[name].split(",")[:2] == [DEVICE["uuid"], DEVICE["pci"]], "wrapper identity")
        require(not w["holder_before"] and not w["holder_after"] and w["restore"] == "not_applicable_no_takeover"
                and int(w["gpu_before"].split(",")[3]) >= 8192, "shared GPU")
        require(w["start_utc"] <= w["end_utc"] and (prev is None or w["start_utc"] >= prev), "overlap")
        prev = w["end_utc"]
        group = {}
        snaps = 0
        for cid in ids:
            path = directory / (cid + ".json")
            require(sha256(path) == s["record_sha256"][cid], "sealed chain drift")
            r = read(path)
            require(r["chain_id"] == cid and r["sequence"] == data[OLD][cid]["sequence"]
                    and r["arm"] == arm and r["git_revision"] == deploy["git_revision"]
                    and r["oracle_online_reads"] == 0 and r["decision_contract"]["deferred_worker"]
                    and not r["decision_contract"]["oracle_used_for_decision"], "wrong chain")
            snaps += check_snapshots(r)
            if arm in (REFERENCE, ALIGN, BASELINE, MATRIX[3]):
                require(audit_threshold(r, .65 if arm == MATRIX[3] else .88) == r["first_crossing_audit"], "threshold")
            if arm != REFERENCE and (arm != BASELINE or cid in smoke):
                ref = data[REFERENCE if arm in SMOKES or arm == BASELINE else BASELINE][cid]
                check = compare_prefix(r, ref, strict=arm in (ALIGN, BASELINE))
                require(check == r["prefix_check"], "prefix discrepancy")
                if arm == BASELINE:
                    compare_prefix(data[ALIGN][cid], r, strict=True)
                if arm == MATRIX[0] and cid in smoke:
                    require(compare_repeat(r, data["smoke_lr"][cid]) == r["lr_repeat"], "LR repeat")
            group[cid] = truth_and_counts(r)
        require(snaps == s["snapshots_verified"] and (arm != "smoke_lr" or snaps > 0), "snapshots")
        if arm in (ALIGN, BASELINE):
            require(sorted(x["chain_id"] for x in s["alignment"]) == sorted(smoke) and
                    all(x["passed"] and x["max_abs_diff"] <= 1e-6 for x in s["alignment"]), "alignment")
        data[arm] = group
        evidence[arm] = dict(summary=s, wrapper=w)
    return data, evidence, deploy, gate

def breakdown(group, ids):
    families = {f: Counter() for f in FAMILY_ORDER}
    tail, first, first_family, actions, queries, reasons, non_query, repairs = (Counter() for _ in range(8))
    totals, counts, initial_counts, overlap, diverge, transitions = (Counter() for _ in range(6))
    first_by_task, earliest, reached_correct = Counter(), Counter(), Counter()
    transition_opportunities = Counter()
    for cid in ids:
        r = group[cid]
        prefix = r[PREFIX]
        for i, task in enumerate(r["sequence"]):
            f = families[TASK_FAMILY[task]]
            f["assigned"] += 1
            f["prefix_credit"] += int(i < prefix)
            if i == prefix:
                f["first_error"] += 1
                first_by_task[task] += 1
                first_family[TASK_FAMILY[task]] += 1
                earliest[str(i)] += 1
        if r.get("prefix_check"):
            z = r["prefix_check"]["divergence"]
            diverge["identical" if z is None else z["baseline"] + "_to_" + z["arm"]] += 1
        for i, (s, attr) in enumerate(zip(r["subtasks"], r["attribution"]["subtasks"])):
            f = families[TASK_FAMILY[s["name"]]]
            f["executed"] += 1
            f["reached_valid"] += int(i <= prefix)
            ok = s["completed_ok_final"]
            q = s.get("decisions", [])
            events = s.get("repair_events", [])
            timeout = not s["handoff"]
            why = ("correct" if ok else ("timeout" if timeout else "incorrect_handoff"))
            totals["executed"] += 1
            totals["phys_steps"] += s["t_phys"]
            totals["blocks"] += len(s["blocks"])
            totals["tail_partial_steps"] += s.get("tail_steps", 0)
            totals[why] += 1
            totals["interventions"] += s.get("interventions_used", 0)
            totals["budget_exhausted_subtasks"] += int(s.get("interventions_used", 0) == 2)
            totals["correct_followed_by_attempt"] += int(ok and i+1 < len(r["subtasks"]))
            if i and i <= prefix:
                transition_opportunities[TASK_FAMILY[r["sequence"][i-1]] + " → " + TASK_FAMILY[s["name"]]] += 1
            if i == prefix:
                first[why] += 1
                first[why + ("_ever_true" if s["oracle_any"] else "_never_true")] += 1
                if i:
                    transitions[TASK_FAMILY[r["sequence"][i-1]] + " → " + TASK_FAMILY[s["name"]]] += 1
            if i == 4:
                tail["reached"] += 1
                tail["valid_entry"] += int(prefix >= 4)
                tail["full5"] += int(prefix == 5)
                tail[why] += 1
                tail["repair"] += len(events)
                tail["queries"] += sum(int(d["queried"]) for d in q)
                if prefix >= 4:
                    reached_correct[why] += 1
                    reached_correct["repair"] += len(events)
            marks = []
            for k in METRICS:
                hit = int(attr[k])
                counts[k] += hit
                if hit:
                    marks.append(k)
                first_at = i+1 if k == "post_handoff_next_fail" else i
                initial_counts[k] += hit * int(first_at == prefix)
            if len(marks) > 1:
                overlap["+".join(marks)] += 1
            totals["subtasks_marked"] += int(bool(marks))
            for detail, event in zip(attr["repair_detail"], events):
                repairs[detail["kind"]] += 1
                repairs["total"] += 1
                repairs["trigger_true"] += int(detail["oracle_at_trigger"])
                repairs["true_after_retreat"] += int(detail["after_retreat"])
                repairs["true_after_recovery"] += int(detail["after_recovery"])
                repairs["correct_handoff"] += int(ok)
                repairs["failed_handoff_or_timeout"] += int(not ok)
                repairs["entry_valid"] += int(i <= prefix)
                repairs["within_prefix"] += int(i < prefix)
                repairs["at_first_error"] += int(i == prefix)
                repairs["after_first_error"] += int(i > prefix)
                repairs["cooldown_six"] += int(event.get("cooldown_after") == 6)
            if "decisions" in s:
                for d in q:
                    actions[d["kind"]] += 1
                    reasons[d["reason"]] += 1
                    (queries if d["queried"] else non_query)[d["kind"]] += 1
                    totals["returned_to_default_088"] += int(d["returned_to_default_088"])
                for b in s["blocks"]:
                    if b.get("repair_recovery"):
                        key = "recovery_handoff" if b["detector_first_trigger"] else "recovery_continue"
                        actions[key] += 1
                        non_query[key] += 1
            else:
                for b in s["blocks"]:
                    key = "handoff" if b["detector_first_trigger"] else ("timeout" if b["t_phys"] == 360 else "continue")
                    actions[key] += 1
                    non_query[key] += 1
                    reasons["pure_threshold"] += 1
    require(sum(actions.values()) == totals["blocks"] == sum(queries.values())+sum(non_query.values()), "actions")
    require(sum(first_family.values()) == len(ids) - tail["full5"], "first-error attribution")
    require(sum(f["prefix_credit"] for f in families.values()) == sum(group[c][PREFIX] for c in ids), "family credit")
    return dict(totals=totals, actions=actions, queried=queries, unqueried=non_query, reasons=reasons, repair=repairs,
                attribution_all=counts, attribution_first_error=initial_counts, same_row_overlap=overlap,
                first_errors=first, first_error_tasks=first_by_task, first_error_position=earliest,
                first_error_transitions=transitions, valid_transitions=transition_opportunities, families=families, tail=tail, valid_tail=reached_correct,
                common_prefix=diverge)

def cost_estimate(data, evidence, failure, probe):
    """Bound cost using two fixed-command controls and the baseline, no new rollouts."""
    r = probe["estimated_replay"]
    controls = failure["command_replay_cpu"]
    elapsed = sum(x["elapsed_s"] for x in controls)
    residual = (elapsed - sum(x["boot_s"] + x["worker_timing"]["physics_only_s"] +
                x["worker_timing"]["render_step_s"] for x in controls)) / sum(x["steps"] for x in controls)
    def rates(rows):
        t = [x["worker_timing"] for x in rows]
        boot = np.mean([x["boot_s"] if "boot_s" in x else x["boot_reset_seconds"] for x in rows])
        return dict(boot_reset_s=float(boot),
                    physics_s=sum(y["physics_only_s"] for y in t)/sum(y["n_physics_only"] for y in t),
                    render_s=sum(y["render_step_s"] for y in t)/sum(y["n_render"] for y in t))
    def encode_cost(arm):
        return float(np.mean([b["encode_seconds"] for v in data[arm].values()
                              for s in v["subtasks"] for b in s["blocks"]]))
    settings = []
    for records, arm, concurrency, write_s in ((controls, REFERENCE, 4, .005),
                                               (list(data[BASELINE].values()), BASELINE, 3, .03)):
        units = rates(records)
        enc = encode_cost(arm)
        load = evidence[arm]["summary"]["load_seconds"]
        parts = dict(boot=r["chains"]*units["boot_reset_s"], skip=r["physics_only"]*units["physics_s"],
                     render=r["target_renders"]*units["render_s"], ipc_other_proxy=r["steps"]*residual)
        total = load + sum(parts.values())/concurrency + r["encodes"]*(enc+write_s)
        settings.append(dict(basis=arm, effective_workers=concurrency, measured_unit_s=units,
                             worker_seconds=parts, load_seconds=load, serial_encode_with_queue_s=enc,
                             assumed_write_s=write_s, projected_minutes=total/60))
    return dict(scenarios=settings, residual_per_step_s=residual,
                caveats="Illustrative scenarios, not a confidence interval. Replay omits action sampling. "
                        "IPC residual includes observation, end-of-task and shutdown. Encodes include queue time. "
                        "No overlap credited between worker, encode and write. No full backfill performed.")

def verify_repair_contrast(lr, direct2, event):
    # Both policies share a model. Their first different action must be a repair.
    n = 0
    for i, left in enumerate(lr["subtasks"]):
        right = direct2["subtasks"][i]
        require(left["initial"] == right["initial"], "LR/Direct-2 reset drift")
        for j, d in enumerate(left["decisions"]):
            other = right["decisions"][j]
            a, b = left["blocks"][j], right["blocks"][j]
            n += 1
            for k in ("sample", "t_phys", "command_bits", "rgb_static_sha256", "rgb_gripper_sha256", "oracle_last"):
                require(a[k] == b[k], f"LR/Direct-2 pre-repair drift {k}")
            require(abs(a["detector_score"]-b["detector_score"]) <= 1.e-6 and d["queried"] == other["queried"],
                    "LR/Direct-2 decision context")
            for k in ("direct_continue", "direct_handoff"):
                if d["queried"]:
                    require(abs(d["scores"][k] - other["scores"][k]) <= 1.e-6, "LR/Direct-2 score")
            if d["kind"] != other["kind"]:
                require(d["kind"] == "repair" and event is not None and
                        (event[0]["index"], event[1]["t_phys"]) == (i, d["t_phys"]), "invalid repair pair")
                return n
        require(len(left["blocks"]) == len(right["blocks"]), "LR vs Direct-2 truncation")
    require(event is None and lr[PREFIX] == direct2[PREFIX] and lr["env_steps"] == direct2["env_steps"],
            "no-repair pair outcomes")
    return n

def environment_drift(old, same):
    counts = Counter()
    magnitudes = []
    for cid, ref in old.items():
        new = same[cid]
        x, y = [np.asarray(v["subtasks"][0]["blocks"][0]["command_bits"], np.uint32).view(np.float32)
                for v in (ref, new)]
        mag = float(np.max(np.abs(x-y)))
        magnitudes.append(mag)
        counts["first_commands_changed"] += int(mag != 0)
        counts["prefix_changed"] += int(ref[PREFIX] != new[PREFIX])
        counts["full5_changed"] += int((ref[PREFIX] == 5) != (new[PREFIX] == 5))
        counts["steps_changed"] += int(ref["env_steps"] != new["env_steps"])
        counts["stop_pattern_changed"] += int([s["t_phys"] for s in ref["subtasks"]] !=
                                              [s["t_phys"] for s in new["subtasks"]])
        counts["first_error_unchanged"] += int(ref[PREFIX] == new[PREFIX] and ref[PREFIX] < 5)
    return dict(counts=counts, median_initial_command_diff=float(np.median(magnitudes)),
                peak_initial_command_diff=max(magnitudes))


def repair_comparison(data):
    """Matched comparison based on an actual first repair, distinct from repair before/after."""
    counts, by_trigger, by_task = Counter(), {True: Counter(), False: Counter()}, {}
    changed = {}
    for cid, lr in data[MATRIX[0]].items():
        no = data[MATRIX[2]][cid]
        event = next(((s, e) for s in lr["subtasks"] for e in s["repair_events"]), None)
        counts["blocks_verified_through_repair"] += verify_repair_contrast(lr, no, event)
        key = "gain" if lr[PREFIX] > no[PREFIX] else ("loss" if lr[PREFIX] < no[PREFIX] else "tie")
        if event is None:
            counts["no_repair"] += 1
            counts["no_repair_" + key] += 1
            continue
        sub, first = event
        if key != "tie":
            i = sub["index"]
            comp = no["subtasks"][i]
            split = min(lr[PREFIX],no[PREFIX])
            require(split >= i, "prefix changed before repair")
            changed[cid] = dict(index=i, task=sub["name"], t=first["t_phys"], truth=first["oracle_at_trigger"],
                                lr_current=sub["oracle_at_handoff"], direct2_current=comp["oracle_at_handoff"],
                                first_unequal_index=split, first_unequal_task=lr["sequence"][split],
                                lr_prefix=lr[PREFIX], direct2_prefix=no[PREFIX],
                                lr_steps=sub["t_phys"], direct2_steps=comp["t_phys"],
                                delta=lr[PREFIX]-no[PREFIX])
        counts["ever"] += 1
        counts[key] += 1
        counts["prefix_diff"] += lr[PREFIX] - no[PREFIX]
        if lr[PREFIX] >= sub["index"]:
            counts["first_repair_valid_entry"] += 1
        row = by_trigger[first["oracle_at_trigger"]]
        family = by_task.setdefault(TASK_FAMILY[sub["name"]], Counter())
        for bucket in (row, family):
            bucket[key] += 1
            bucket["n"] += 1
            bucket["prefix_diff"] += lr[PREFIX] - no[PREFIX]
    return dict(total=counts, changed=changed, first_trigger_true=by_trigger[True], first_trigger_false=by_trigger[False],
                first_repair_by_family=by_task)

def error_diagnostics(a, baseline, ids):
    causes, changes, first_kind, delta_by_trigger, task_flags, tail_valid = {}, {}, {}, {}, {}, Counter()
    for cid in ids:
        rec, ref = a[cid], baseline[cid]
        p, p0 = rec[PREFIX], ref[PREFIX]
        key = "gain" if p > p0 else ("loss" if p < p0 else "tie")
        d = rec.get("prefix_check", {}).get("divergence")
        if d is not None:
            label = d["baseline"] + "_to_" + d["arm"]
            row = delta_by_trigger.setdefault(label, Counter())
            row[key] += 1
            row["prefix_sum_delta"] += p-p0
            row["post_error"] += int(d["index"] > min(p, p0))
        if p != p0:
            # Count the first task that *contributes* to a length difference.
            f = TASK_FAMILY[rec["sequence"][min(p,p0)]]
            bucket = changes.setdefault(f, Counter())
            bucket[key] += 1
            bucket["prefix_sum_delta"] += p-p0
        if p == 5:
            continue
        s = rec["subtasks"][p]
        cause = "timeout" if not s["handoff"] else "incorrect_handoff"
        family = TASK_FAMILY[s["name"]]
        if p == 4:
            tail_valid[cause] += 1
        flags = task_flags.setdefault(s["name"], Counter())
        flags[cause] += 1
        flags["ever_true"] += int(s["oracle_any"])
        c = causes.setdefault(family, Counter())
        c[cause] += 1
        c["ever_true"] += int(s["oracle_any"])
        c["new_loss"] += int(key == "loss")
        c["repair"] += int(bool(s.get("repair_events")))
        reason = s["handoff"].get("reason","threshold") if s["handoff"] else "timeout"
        r = first_kind.setdefault(reason, Counter())
        r[family] += 1
    return dict(by_family=causes, at_first_unequal_credit=changes,
                first_wrong_stop=first_kind, by_first_action_difference=delta_by_trigger,
                by_task=task_flags, valid_entry_tail_errors=tail_valid)

def verify_prior_baseline(data, report):
    # This former run is a reproducibility diagnostic only. It never supplies the control outcomes.
    olddir = OUT / "runs" / "attempt_70372be_20261229" / "runs_197" / BASELINE
    require(sha256(olddir / "summary.json") == report["runs"][BASELINE]["summary_sha256"], "old diagnostic changed")
    previous = read(olddir / "summary.json")
    require(previous["passed"] and previous["chain_ids"] == sorted(data[BASELINE]), "diagnostic coverage")
    checks = []
    for cid, current in data[BASELINE].items():
        path = olddir / (cid + ".json")
        require(sha256(path) == previous["record_sha256"][cid], "old diagnostic record changed")
        checks.append(compare_prefix(current, read(path), strict=True))
    return dict(n=len(checks), blocks=sum(c["blocks"] for c in checks),
                max_abs_diff=max(c["max_abs_diff"] for c in checks),
                prior_revision=previous["git_revision"], included_in_estimates=False)

def test_evidence():
    import re
    results = {}
    for topic in ("offline_selector", "real_interface", "stage1_zero_fit", "stage2_oof", "gate3"):
        path = ROOT / "logs" / (f"gate3_takeover_test_gate2_{topic}_20261229T065817Z.log" if topic != "gate3"
                                else "g3_historical_regression_074621.log")
        log = path.read_text().rstrip()
        match = re.search(r"Ran (\d+) tests in ([\d.]+)s\s+OK$", log)
        require(match, "test evidence missing")
        results[topic] = dict(tests=int(match.group(1)), seconds=float(match.group(2)),
                              log=path.name, sha256=sha256(path))
    require(results["gate3"]["tests"] == 33 and sum(x["tests"] for x in results.values()) == 145, "tests")
    return results


def duration(w):
    return (datetime.strptime(w["end_utc"], "%Y-%m-%dT%H:%M:%SZ")
            - datetime.strptime(w["start_utc"], "%Y-%m-%dT%H:%M:%SZ")).total_seconds()


def build():
    plan = load_fold_plan()
    data, evidence, deploy, gate = load_evidence(plan)
    failure = read(OUT / "historical_alignment_failure.json")
    require(failure["autonomous_historical_alignment"] == "FAIL" and not failure["summary"]["passed"]
            and failure["wrapper"]["exit"] != 0, "original failure not preserved")
    excluded = read(OUT / "lr_repeat_validation_failure.json")
    require(excluded["excluded_from_final_matrix"] and not excluded["runs"]["arm1_lr"]["passed"], "validation failure")
    probe = read(OUT / "t0_inventory.json")
    strata = dict(all=plan["fold0"], natural=plan["natural_fold0"], directed=plan["directed_nonoverlap_fold0"])
    pairs = {}
    for cid in plan["fold0"]:
        pairs[cid] = dict(stratum="natural" if cid in strata["natural"] else "directed",
                          sequence=data[OLD][cid]["sequence"], arms={})
        for arm in ARMS:
            rec = data[arm][cid]
            n = rec[PREFIX]
            err = rec["subtasks"][n] if n < 5 else None
            pairs[cid]["arms"][arm] = dict(prefix=n, env_steps=rec["env_steps"],
                first_error=err["name"] if err else None, first_error_index=n if err else None,
                error_kind=("premature_handoff" if err["handoff"] else "timeout") if err else None,
                first_actual_difference=rec.get("prefix_check", {}).get("divergence"),
                steps_by_task=[s["t_phys"] for s in rec["subtasks"]],
                repair_count=sum(len(s.get("repair_events", [])) for s in rec["subtasks"]))
    stats = {}
    for label, ids in strata.items():
        stats[label] = {a: dict(**absolute(data[a], ids), vs_baseline=compare(data[a], data[BASELINE], ids),
                                vs_historical=compare(data[a], data[OLD], ids), details=breakdown(data[a], ids))
                        for a in ARMS}
    error_details = {k: error_diagnostics(data[k], data[BASELINE], plan["fold0"]) for k in ARMS}
    direct = {k: {b: compare(data[MATRIX[0]], data[b], ids) for b in MATRIX[1:]}
              for k, ids in strata.items()}
    base_check = stats["all"][OLD]
    require((base_check["prefix_sum"], base_check["full5"], base_check["steps_sum"]) == (198, 27, 27000),
            "historical anchor mismatch")
    smoke = {a: {c: dict(prefix=r[PREFIX], steps=r["env_steps"], worker_timing=r["worker_timing"],
                           boot_reset_seconds=r["boot_reset_seconds"], check=r.get("prefix_check"),
                           snapshots=r["snapshots_verified"], repairs=[e for s in r["subtasks"]
                               for e in s.get("repair_events", [])])
                       for c, r in data[a].items()} for a in SMOKES}
    weight_files = [(ROOT / "logs" / n).read_text() for n in ("g3_policy_weights.sha256", "g3_policy_weights_197.sha256")]
    require(weight_files[0] == weight_files[1] and len(weight_files[0].splitlines()) == 2, "policy host drift")
    adapter = read(ROOT / "logs/g3_adapter_check_197.json")
    require(adapter["device"] == "cpu" and len(adapter["adapter_loaded_keys"]) == 2 and
            not adapter["missing_keys"] and not adapter["unexpected_keys"] and adapter["rope_tables_equal"]
            and adapter["rope_table_count"] == 36, "weight mapping")
    digests = [line.split()[0] for line in weight_files[0].splitlines()]
    audit = dict(policy_weights_sha256=dict(zip(("FLOWER","Florence-2"),digests)), cpu_postcheck=adapter,
                 git_revision=deploy["git_revision"], code_dirty=deploy["code_dirty"],
                 deployment_sha256=sha256(MANIFEST), gate_dev_opened=any(e["summary"]["gate_dev_opened"] for e in evidence.values()),
                 locked_test_opened=any(e["summary"]["locked_test_opened"] for e in evidence.values()),
                 oracle_online_reads=sum(e["summary"]["oracle_online_reads"] for e in evidence.values()),
                 parity_max_abs_diff=gate["parity_max_abs_diff"], train_eval_disjoint=gate["train_eval_disjoint"],
                 inputs=deploy["inputs"], tests=test_evidence(), elapsed_wrappers_s=sum(duration(e["wrapper"]) for e in evidence.values()),
                 historical_failed_wrapper_s=duration(failure["wrapper"]),
                 validation_attempt_s=sum(duration(j["wrapper"]) for j in excluded["runs"].values()),
                 snapshots_total=sum(e["summary"]["snapshots_verified"] for e in evidence.values()),
                 alignment_max_abs_diff=max(x["max_abs_diff"] for x in evidence[ALIGN]["summary"]["alignment"]),
                 restore_status=evidence[BASELINE]["wrapper"]["restore"])
    return dict(protocol="gate3-same-device-v1", audit=audit, gate0=gate, evidence=evidence, smoke=smoke,
                historical_failure=failure, excluded_validation_attempt=excluded, pairing=pairs, statistics=stats, error_details=error_details, lr_paired=direct,
                environment_drift=environment_drift(data[OLD], data[BASELINE]), repair_paired=repair_comparison(data),
                bootstrap=dict(B=10000, seed=0, unit="paired chain", percentiles=[2.5,97.5]),
                probe=probe, cost=cost_estimate(data, evidence, failure, probe),
                repeat_baseline=verify_prior_baseline(data, excluded),
                main_control=BASELINE, sensitivity_control=OLD, experiment_arms=MATRIX)

def fci(x):
    return f"[{x[0]:+.3f}, {x[1]:+.3f}]"


def pairtext(p):
    return f"{p['delta_mean_len']:+.3f}，95% CI {fci(p['ci95'])}，{p['wins']}/{p['ties']}/{p['losses']} 胜平负"


def markdown(x):
    a = x["audit"]
    main = x["statistics"]["all"]
    e = x["evidence"]
    out = []
    put = out.append

    def table(headers, rows):
        put("| " + " | ".join(headers) + " |")
        put("|" + "---|" * len(headers))
        for row in rows:
            if len(row) != len(headers):
                raise RuntimeError("table width")
            put("| " + " | ".join(map(str, row)) + " |")
        put("")

    def result(k):
        p = main[k]["vs_baseline"]
        m = main[k]
        uncertainty = ("区间跨零，增益方向尚未确定" if p["ci95"][0] <= 0 <= p["ci95"][1]
                       else ("配对区间全为正" if p["ci95"][0] > 0 else "配对区间全为负"))
        return (f"{NAMES[k]} 的平均有效前缀为 {m['mean_len']:.3f}/5，相对同机基线 {pairtext(p)}。"
                f"{uncertainty}。完整成功 {m['full5']}/59，平均步数变化 {p['delta_steps']:+.1f}。")

    put("# CALVIN × 冻结 FLOWER · Fold-0 闭环首验")
    put("")
    put("四臂相对同机 0.88 的总体前缀差区间均跨零。"+result(MATRIX[2]))
    put("")
    put(result(MATRIX[0]))
    put("")
    put(f"**Repair 消融**　Direct-3 LR 相对 Direct-2 LR 的配对差为 {pairtext(x['lr_paired']['all'][MATRIX[2]])}。"
        f"相对纯 0.65 为 {pairtext(x['lr_paired']['all'][MATRIX[3]])}。")
    put("")
    put("本次只评估 Train 内固定的 59 条链。每条链最多五项，主指标计算从第一项开始连续正确交接的项数。"
        "错误交接后策略仍可继续执行，后续成功不增加有效前缀。超时在 360 步终止该链。"
        "步数包含错误后执行的步数，步数下降也可能源于提前结束。所有区间均以相同 chain_id 为配对单位，"
        "对链差值做 10,000 次有放回抽样，seed=0，取 2.5% 和 97.5% 分位数。分层和多组对比均为探索性分析。")
    put("")
    put("## 1　同机配对主结果")
    put("")
    for label, title in (("all", "全部 59 链"), ("natural", "Natural 21 链"), ("directed", "Directed 非重叠 38 链")):
        strata = x["statistics"][label]
        put(f"### {title}")
        put("")
        rows = []
        for k in [BASELINE] + MATRIX + [OLD]:
            m = strata[k]
            p = m["vs_baseline"]
            rows.append([NAMES[k], f"{m['mean_len']:.4f}", f"{p['delta_mean_len']:+.4f}" if k != BASELINE else "—",
                         fci(p["ci95"]) if k != BASELINE else "—",
                         f"{m['full5']}/{m['n']} ({m['full5_rate']:.1%})",
                         f"{m['mean_steps']:.1f}", f"{p['delta_steps']:+.1f}" if k != BASELINE else "—",
                         f"{p['wins']}/{p['ties']}/{p['losses']}" if k != BASELINE else "—"])
        table(["方案", "前缀均值", "Δ前缀", "95% CI", "完整成功", "均步数", "Δ步数", "胜/平/负"], rows)
    put("### 去除修复与单阈值对照")
    put("")
    rows = []
    for label, title in (("all", "全部"), ("natural", "Natural"), ("directed", "Directed")):
        for k in (MATRIX[2], MATRIX[3]):
            p = x["lr_paired"][label][k]
            rows.append([title, f"Direct-3 LR − {NAMES[k]}", f"{p['delta_mean_len']:+.4f}", fci(p["ci95"]),
                         f"{p['full5_delta_pp']:+.1f}", f"{p['delta_steps']:+.1f}", f"{p['wins']}/{p['ties']}/{p['losses']}"])
    table(["分层", "配对", "Δ前缀", "95% CI", "Δ完整成功 pp", "Δ步数", "胜/平/负"], rows)
    put("## 2　历史对齐失败与同机参考")
    put("")
    put("原执行版本 333f238 的历史跨机对齐失败。Directed 冒烟链的前缀同为 5，450 步变成 460 步。"
        "首块 70 个动作标量有 48 个不同，最大差 5.96 × 10⁻⁸。第二块检测分数差约 6.01 × 10⁻⁴。"
        "Natural 同伴随即停止。固定历史动作在新机 CPU 重放 1,030 步、103 个边界，双视角与每步真值相同，TCP 峰值差 0。"
        "这缩小了差异来源，但历史缺少初帧和噪声哈希，无法唯一定位硬件或算子因素。原检验保留为失败。")
    put("")
    drift = x["environment_drift"]["counts"]
    put(f"同机和历史 0.88 的 59 对样本中，{drift['first_commands_changed']} 条链的首块命令发生变化，"
        f"{drift['steps_changed']} 条总步数不同，{drift['prefix_changed']} 条前缀不同，{drift['full5_changed']} 条完整成功状态改变。"
        "下表以历史 0.88 为锚点，仅描述跨环境敏感性。")
    put("")
    rows = []
    for k in ARMS[1:]:
        p = main[k]["vs_historical"]
        rows.append([NAMES[k], f"{p['delta_mean_len']:+.4f}", fci(p["ci95"]),
                     f"{p['full5_delta_pp']:+.1f}", f"{p['delta_steps']:+.1f}", f"{p['wins']}/{p['ties']}/{p['losses']}"])
    table(["相对历史", "Δ前缀", "95% CI", "Δ完整成功 pp", "Δ步数", "胜/平/负"], rows)
    put("同机参考独立使用 Gate 1A 的 Slot、GatePolicy、SharedDetector 和首次越阈逻辑，两链参考逐物理步渲染。"
        "Gate 3 只在边界渲染。两种路径都在交接或超时后取延迟真值。正式基线沿用独立参考逻辑及边界渲染，"
        "四个 worker 首批重复两链。两链在 104 个边界上对齐了种子、噪声、动作、命令位、图像哈希、时钟与真值。"
        f"检测分数、TCP 和网格最大误差为 {a['alignment_max_abs_diff']:.3g}。LR 冒烟查询 "
        f"{e['smoke_lr']['summary']['snapshots_verified']} 次，实际执行了 "
        f"{sum(len(s['repairs']) for s in x['smoke']['smoke_lr'].values())} 次 Repair。")
    put("")
    table(["路径", "Natural 前缀/步", "Directed 前缀/步", "快照", "零在线读取"], [
        [k] + [f"{x['smoke'][k][c]['prefix']}/{x['smoke'][k][c]['steps']}" for c in x["historical_failure"]["registered_smoke_ids"]]
        + [e[k]["summary"]["snapshots_verified"], "通过"] for k in SMOKES])
    put(f"另用此前因验证器误报而排除的批次检查基线重复性。全部 {x['repeat_baseline']['n']} 条链的 "
        f"{x['repeat_baseline']['blocks']} 个边界复现，最大连续量差 {x['repeat_baseline']['max_abs_diff']:.3g}。"
        "旧批次不参与任何策略效应估计。")
    put("")
    put("每个正式臂逐链核验首个实际动作分歧所在块及此前全部块。若没有动作分歧，核验整链。"
        "查询后仍选相同动作不算分歧。下表只计首次分歧，分歧后的轨迹不再要求与基线相同。")
    put("")
    table(["方案", "整链一致", "继续→交接", "继续→修复", "交接→继续", "交接→修复", "其他"], [
        [NAMES[k], c["identical"], c["continue_to_handoff"], c["continue_to_repair"], c["handoff_to_continue"],
         c["handoff_to_repair"], 59-sum(c[n] for n in ("identical", "continue_to_handoff", "continue_to_repair",
                                                        "handoff_to_continue", "handoff_to_repair"))]
        for k in MATRIX for c in [main[k]["details"]["common_prefix"]]])

    put("## 3　首错、任务族与链尾")
    put("")
    put("各列为达到至少 k 个连续正确交接的链数，分母固定为 59。后两列只计首个失败段。")
    put("")
    table(["方案","≥1","≥2","≥3","≥4","=5","错交接","超时"],[
        [NAMES[k]] + main[k]["solved_at_least"] + [d["first_errors"]["incorrect_handoff"], d["first_errors"]["timeout"]]
        for k in ARMS for d in [main[k]["details"]]])
    put("每个任务族单元格依次为有效前缀贡献、首错数和此前均正确时实际到达数。分配数取自固定的 295 个任务槽位。"
        "此前已错的额外执行不计贡献。不同策略到达某个任务的机会不同，不能把条件成功率差当成因果效应。")
    put("")
    rows = []
    for f in FAMILY_ORDER:
        line = [f, main[OLD]["details"]["families"][f]["assigned"]]
        for k in ARMS:
            v = main[k]["details"]["families"][f]
            line.append(f"{v['prefix_credit']}/{v['first_error']}/{v['reached_valid']}")
        rows.append(line)
    table(["任务族", "分配数"] + [NAMES[k] for k in ARMS], rows)
    put("下表为首错数 / 有效进入该过渡的机会数。只有此前均正确且实际进入下一任务才计入分母。")
    put("")
    table(["过渡"] + [NAMES[k] for k in ARMS], [
        [relation] + [f"{main[k]['details']['first_error_transitions'][relation]}/{main[k]['details']['valid_transitions'][relation]}"
                      for k in ARMS] for relation in ("lift → stack", "lift → place", "move → lift", "turn → push")])
    put("链尾为 index 4。有效到达要求前四项都正确。尾项的实际正确交接含此前已错的链，完整成功只计有效到达者。")
    put("")
    table(["方案","实际到达","有效到达","尾项正确","超时","错交接","修复","完整成功/有效到达"],[
        [NAMES[k],t["reached"],t["valid_entry"],t["correct"],t["timeout"],t["incorrect_handoff"],t["repair"],
         f"{t['full5']}/{t['valid_entry']}"] for k in ARMS for t in [main[k]["details"]["tail"]]])
    put("## 4　仲裁与失败归因")
    put("")
    put("动作顺序为继续 / 交接 / 修复。查询仅计学习型打分器被调用的块。非查询列不含恢复段和超时，恢复段的交接另列。"
        "物理块数计完整 10 步块，4 步后撤和末尾不足 10 步的余数仍计入总步数。LR 和 HGB 各有 2 个在不满 10 步的余段耗尽预算的超时，因此超时块数比实际超时段数少 2。")
    put("")
    def actions(c):
        return f"{c['continue']}/{c['handoff']}/{c['repair']}"
    rows = []
    for k in ARMS:
        d = main[k]["details"]
        z, q, v, r = d["totals"], d["queried"], d["unqueried"], d["reasons"]
        rows.append([NAMES[k],z["blocks"],sum(q.values()),actions(q),actions(v),
                     f"{v['recovery_continue']}/{v['recovery_handoff']}",v["timeout"],z["interventions"],
                     r["suppress_hold"],r["p3_cooldown"],r["budget_default_088"]])
    table(["方案","物理块","查询","查询分布","非查询分布","恢复续/交","超时块","干预","抑制保持","低分未查询","预算回退"],rows)
    put("低分未查询记录 p3_cooldown 分支，包括预算耗尽。上限为每段两次偏离默认策略、一次修复。"
        "抑制保持和预算耗尽回退按实际发生块计数。两条纯阈值对照没有查询或干预。")
    put("")
    put("以下四类可以重叠。错交接指交接时当前任务不成立，包含曾成功后又回退。延迟超时要求出现过高分延迟且最终耗尽预算。"
        "下项失败要求本次正确交接、下一段实际执行但未正确交接，记在前段。修复后失效要求触发时已完成且段末物理真值为假。"
        "每格为全部事件 / 其中位于首错处的事件，下项失败按后一段是否为首错判断。")
    put("")
    rows = []
    for k in ARMS:
        d = main[k]["details"]
        z = d["totals"]
        rows.append([NAMES[k], z["executed"], z["correct_followed_by_attempt"], d["repair"]["trigger_true"]]
                    + [f"{d['attribution_all'][m]}/{d['attribution_first_error'][m]}" for m in METRICS]
                    + [sum(d["same_row_overlap"].values())])
    table(["方案","执行段","正确后有下项","触发已成","错交接","延迟超时","下项失败","修复后失效","同段多标签"], rows)
    put("前两类以执行段为总体，下项失败的机会数见“正确后有下项”，修复后失效以触发时已成的修复事件为分母。"
        "同一条失败也可能同时被标记为本段错交接和前段的下项失败，四列无法直接加总。")
    put("")
    table(["方案","修复","触发已成","仍成立","修复后失效","未成后交接正确","未成未救回","首错前/首错/首错后","进入冷却"],[
        [NAMES[k],r["total"],r["trigger_true"],r["retained_completion"],r["broke_already_complete"],
         r["rescued"],r["failed_to_rescue_incomplete"],f"{r['within_prefix']}/{r['at_first_error']}/{r['after_first_error']}",
         r["cooldown_six"]] for k in MATRIX[:2] for r in [main[k]["details"]["repair"]]])
    put("修复前后仅是描述性观察。修复在什么时候被选择与任务状态相关，即便随后正确交接，也不能判为修复带来的净收益。"
        "去掉修复的配对策略对照更适合回答这个问题。")
    put("")
    put("### Direct-3 LR 与 Direct-2 LR 的所有前缀变化链")
    put("")
    put("两臂共用同一个已拟合的 LR，Direct-2 只在推理时屏蔽 Repair。"
        "表中链 ID 为唯一前八位，触发真值来自结束后评价。当前项结果和前缀顺序均为三动作 / 两动作。")
    put("")
    table(["链 ID","首次修复任务","段内步","触发真值","当前正确","首次少完成的任务","前缀","差值"], [
        [cid[:8], c["task"],c["t"],int(c["truth"]),f"{int(c['lr_current'])}/{int(c['direct2_current'])}",
         c["first_unequal_task"],f"{c['lr_prefix']}/{c['direct2_prefix']}",f"{c['delta']:+d}"]
        for cid,c in sorted(x["repair_paired"]["changed"].items())])
    put("3 条变化链的首次差异出现在首次修复任务本身，净少 2 项。另 3 条在该任务都正确交接，"
        "差别到下一项才显现，净少 4 项。例如 9a6b722c 的抬起动作两臂均成功，三动作臂的堆叠在 360 步超时，"
        "两动作臂在 280 步交接并完成余下两项。008621b7 上方向相反，下一项放置还发生了第二次修复。"
        "因此 repair_hurt_cur 为 0 并不排除下游损失。上述拆分描述整条策略的差异，无法单独识别物理后撤的因果效果。")
    put("")

    put("## 5　诊断和下周实验建议")
    put("")
    for line in x["interpretation"]:
        put(line)
        put("")
    put("下一阶段按动作分别学习当前任务在分支交接时成立的概率 p_cur，以及当前任务正确后下一任务在预算内正确交接的条件概率 p_next_given_cur。"
        "联合分数取 Q_joint = p_cur × p_next_given_cur。当前头使用具备有效分支标签的样本，超时记未成功。"
        "下一任务头只对当前成立、下项存在且实际评估过的分支计算损失，缺失标签不补零。"
        "链尾屏蔽下一头，使用 p_cur。对时长单独报告，先固定行动约束和预算。")
    put("")
    put("按链切分并仅在训练折拟合归一化、校准器和阈值。以表格 LR 为固定参照，分步增加同一时刻双视角、"
        "已有 FLOWER 特征、下一任务语言条件，再验证双头与直接联合打分的区别。先看按链外推的联合校准和动作排序，"
        "再比较闭环前缀、完整成功、耗时与首错位置。Fold-0 已用于开发，不能充当最终独立检验。")
    put("")
    put("## 6　阈值依据和 t0 回填只读探针")
    put("")
    put("训练侧 228 条链、690 个候选切片中，0.60 与 0.65 分别有 455 和 454 个局部联合成功。"
        "切片已到达候选点，无法反映更早触发。按 1,003 段归档轨迹的首次越阈重算，0.60、0.65、0.88 的正确交接分别为 "
        "890、894、871，错交接分别为 62、55、35。故第四臂固定为每块独立判定的 0.65。"
        "历史轨迹在 0.88 首次触发时截断，以上数字不估计改交接后的下游结果。")
    put("")
    z, cost = x["probe"], x["cost"]
    f = z["estimated_replay"]
    put(f"已验证 Train-287 的 {z['gate1a_blocks']:,} 个块，均有 command_bits，逐块 scene_obs 或 reset_state 为 0。"
        f"Natural {z['candidate_json']['natural']} 和 Directed {z['candidate_json']['directed']} 份候选 JSON 均无重置状态。"
        "boot 中的 scene_b64 早于正式 reset。下周应从 Train manifest 的 initial_condition 通过 _official_state 还原，"
        "逐链按原始 float32 命令位走到最后一个目标。每个目标在两路原始 RGB 哈希相符后保存 PNG，"
        "仅用当前语言编码一次，保留 fp32 均值和 fp16 缓存。不得替换成 Peek 返回帧。")
    put("")
    put(f"{f['candidates']} 个目标覆盖 {f['chains']} 条链，最少 {f['steps']:,} 个物理步，含 {f['physics_only']:,} 次"
        f"无渲染推进和 {f['target_renders']} 次目标渲染，较完整归档节约 {f['skipped_steps']:,} 步。"
        f"双视角原始字节 {f['raw_rgb_bytes']:,}，fp16 字节 {f['fp16_bytes']:,}，fp32 字节 {f['fp32_bytes']:,}。"
        "未执行全量回填。以下按观测成本外推，非实测总耗时或置信区间。")
    put("")
    table(["情景","有效并发","启动/链 s","无图/步 ms","渲染/步 ms","编码/次 ms","假定写盘/点 ms","估算分钟"],[
        [label, s["effective_workers"],f"{u['boot_reset_s']:.2f}",f"{1000*u['physics_s']:.2f}",
         f"{1000*u['render_s']:.2f}",f"{1000*s['serial_encode_with_queue_s']:.1f}",
         f"{s['assumed_write_s']*1000:.0f}",f"{s['projected_minutes']:.1f}"]
        for label, s in zip(("低竞争","共享竞争"), cost["scenarios"]) for u in [s["measured_unit_s"]]])
    put(f"低竞争采用两链固定命令 CPU 计时与全帧参考编码均值，共享竞争用 59 链基线与 3 个有效并发估算 4 worker 下的等待。"
        f"IPC、观察、关闭及其他未分离开销按重放残差 {1000*cost['residual_per_step_s']:.2f} ms/步近似。"
        "worker 物理及渲染时间按每链累计一次。启动、推进及残差除以有效并发，模型加载、含排队的串行编码和写盘另加。"
        "额外对齐帧、存储负载及共卡争用会改变实际耗时。")
    put("")
    put("## 7　执行证据")
    put("")
    put(f"执行源码 `{a['git_revision']}`，部署清单 SHA-256 为 `{a['deployment_sha256']}`。"
        "历史 Gate 2 CPU 测试 112 项，Gate 3 CPU 测试 33 项通过。"
        f"181 个 Fold-0 候选的 LR 最大绝对误差 {a['parity_max_abs_diff']:.3g}，LR/HGB 动作失配均为 0，"
        "历史 HGB 未保留概率。训练支持 690 个样本来自 224 条有候选的训练链，与 59 条评估链不交。")
    put("")
    put(f"两机的 FLOWER 和 Florence 权重文件哈希相同。原加载器曾打印两对键名差异。CPU 复查确认冻结适配层已逐一映射，"
        "无剩余缺失键或意外键，36 组旋转位置编码表完全相同。")
    put("")
    put(f"物理 GPU 3，`{DEVICE['uuid']}`，PCI `{DEVICE['pci']}`。"
        f"同机协议各进程从装载到退出的 wrapper 时长合计 {a['elapsed_wrappers_s']/60:.1f} 分钟，"
        f"另有首次历史对齐失败 {a['historical_failed_wrapper_s']:.0f} 秒和因回读类型误报而整体排除的旧批次 {a['validation_attempt_s']/60:.1f} 分钟。"
        "70372be 初次四 worker LR 重复检查中，合法动作元组和 JSON 列表被误判为不等。核验 39 次决策相同后，仅规范列表类型，保留顺序和分数的精确检查，重跑了全部同机阶段。"
        "运行前后均未发现本账号 holder，没有接管或恢复操作。显存峰值为框架预留量，共享卡总占用另记于 JSON。")
    put("")
    table(["阶段","链数","起止 UTC","秒","预留 MiB","快照","退出"],[
        [k,s["n"],w["start_utc"][11:19]+"–"+w["end_utc"][11:19],duration(w),int(s["peak_reserved_mib"]),
         s["snapshots_verified"],w["exit"]] for k in ORDER for s,w in [(e[k]["summary"], e[k]["wrapper"])]])
    put(f"code_dirty={str(a['code_dirty']).lower()}，gate_dev_opened={str(a['gate_dev_opened']).lower()}，"
        f"locked_test_opened={str(a['locked_test_opened']).lower()}，oracle_online_reads={a['oracle_online_reads']}，"
        f"恢复状态为 `{a['restore_status']}`。每链配对、校验和、两链核验、任务族分拆和逐臂出入场证据见同目录 JSON。")
    return "\n".join(out) + "\n"

def interpret(x):
    # The following scientific commentary is tied to these eight verified runs.
    # Other runs may use build() to compute statistics and supply their own interpretation.
    evidence_hash = hashlib.sha256(b"".join((RUNS / arm / "summary.json").read_bytes() for arm in ORDER)).hexdigest()
    require(evidence_hash == "8d30dd87b51e4db10e0a5c33e727d1244d83245d7db866c02fb5c6ecaa03ca99",
            "write a new interpretation for different run evidence")
    all_rows = x["statistics"]["all"]
    r = x["repair_paired"]["total"]
    lines = []
    lines.append(
        "1. **硬件迁移与策略收益分开看。** 同样的 0.88 换到新执行环境，平均前缀变化 "
        f"{all_rows[BASELINE]['vs_historical']['delta_mean_len']:+.3f}。LR 对历史为 "
        f"{all_rows[MATRIX[0]]['vs_historical']['delta_mean_len']:+.3f}，对同机为 "
        f"{all_rows[MATRIX[0]]['vs_baseline']['delta_mean_len']:+.3f}。"
        "把跨机差额都归给仲裁器会高估收益。固定指令重放与同机重复均通过，仍不能据此认定历史采样偏移的唯一原因。")
    lines.append(
        "2. **超时下降伴随更多错交接。** 在 59 条链上，0.88 首错为 21 次超时和 7 次错交接，LR 变成 11 次和 15 次。"
        "LR 的 15 次首错交接中有 12 次此前从未达成、3 次曾达成后回退。其中 8 次来自低于 0.88 的提前交接，"
        "其余 7 次发生在高分交接或修复恢复段。总步数只减少 42 步，离线局部节步没有等比例转化为长期提效。")
    lines.append(
        "3. **增益集中在 Natural。** Natural 前缀累计增加 14 项，Directed 减少 4 项，两层区间均跨零。"
        "按首次动作分歧分组，基线交接而 LR 继续的 22 条链合计多 9 项，基线继续而 LR 交接的 12 条合计多 1 项，"
        "首次分歧为修复的 14 条净变化 0。这个分组同时包含后续所有动作对结果的影响，不能当作单次动作的因果贡献。"
        "LR 实际到链尾 50 次，但只有 38 次前四项都正确。尾项交接正确 41 次中有 8 次已经无法贡献 full5。")
    lines.append(
        f"4. **单独看修复。** LR 共 24 次修复，13 次触发时当前任务已成立，段末物理真值均保留。"
        f"另 11 次触发时未成立，其中 5 次最终正确交接。与去修复的相同 LR 逐块核对至首次修复，共 "
        f"{r['blocks_verified_through_repair']} 个边界。{r['ever']} 条含修复的链中，前缀 {r['gain']} 胜、"
        f"{r['tie']} 平、{r['loss']} 负，总变化 {r['prefix_diff']:+d}。不含修复的 {r['no_repair']} 条前缀和步数完全相同。"
        "是否保留修复要结合全体配对差和不确定性，不能只看事后救回次数。")
    lines.append(
        "5. **优先降低错误交接。** HGB 把首错超时进一步降至 9 条，但首个错交接上升到 20 条，完整成功降至 30 条。"
        "34 次修复中有 24 次在任务已经成立时触发。应区分当前是否完成和下一项是否就绪，单纯减少超时可能把未完成段提前交给下一任务。"
        "尾项不需要给下一任务留状态，宜用独立的终止校准分析这一差别。本轮未调整链尾规则。")
    lines.append(
        "6. **优先补充接触和空间关系信号。** LR 的 26 条未完成链里，push、lift、stack 分别贡献 8、6、6 个首错。"
        "lift 有 5 个首错属于错交接，其中 3 个由低分提前交接触发。建议当前头结合夹爪视角、开合量、"
        "物体相对夹爪是否稳定、离桌高度和滑落迹象。push 同时有 4 个超时与 4 个错交接，建议静态视角对齐物体相对目标的"
        "位移方向和剩余距离，避免把相机变化误当成目标物位移。")
    lines.append(
        "7. **下一任务头先检验 lift → stack。** LR 的 6 个 stack 首错和 HGB 的 8 个 stack 首错都发生在正确的 lift 之后。"
        "优先用下一句语言查询双视角的物体、支撑面与目标区域表征，学习抓取偏心、相对朝向、支撑物可见性和放置通道。"
        "按过渡类型同时记录机会数和失败数，避免从高频任务的绝对计数直接推断相对风险。"
        "这些只是待检验的机制假设，当前日志无法确认具体物理原因。")
    p = x["lr_paired"]["all"][MATRIX[3]]
    q = all_rows[MATRIX[2]]["vs_baseline"]
    lines.append(
        "8. **下一轮保留强对照。** 0.65 平均少用 " + f"{-all_rows[MATRIX[3]]['vs_baseline']['delta_steps']:.1f}"
        " 步，但前缀和完整成功均低于同机 0.88。LR 相对 0.65 的前缀差为 " + pairtext(p) + "。"
        "Direct-2 LR 在这批链上前缀与完整成功点估计最高，相对 0.88 为 " + pairtext(q) + "。"
        "Natural 上 Direct-2 增加 0.810 项，区间 [+0.048, +1.619]，Directed 上减少 0.026 项，区间 [−0.421, +0.368]。"
        "Natural 只有 21 条链，且未做多重比较校正，仅作为后续验证线索。建议将 Direct-2 作为双头仲裁器的强对照，保留 Direct-3 作为待验证的修复分支。"
        "当前尚无稳定的三动作优势证据。避免在这 59 条链上追调修复阈值，后续在未见训练折重复验证。")
    return lines


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Run the final report with CUDA hidden")
    result = build()
    result["interpretation"] = interpret(result)
    md = markdown(result)
    atomic_write(OUT / "fold0_closedloop_summary.json", result)
    dest = OUT / "fold0_closedloop_report.md"
    tmp = dest.with_suffix(".md.tmp")
    tmp.write_text(md, encoding="utf-8")
    tmp.replace(dest)
    print(md.splitlines()[2])
    print("results", sha256(OUT / "fold0_closedloop_summary.json"), sha256(dest))
