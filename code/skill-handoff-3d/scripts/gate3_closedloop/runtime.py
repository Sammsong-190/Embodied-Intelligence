"""Closed-loop Fold-0 runner. Simulator imports stay inside the GPU entrypoint."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT / "scripts", ROOT / "src", ROOT):
    text = str(extra)
    if text not in sys.path:
        sys.path.insert(0, text)

from gate3_closedloop.threshold_audit import initial_trace, sample_trace
from gate3_closedloop.attribution import attribute_chain  # noqa: E402
from gate3_closedloop.contract import BoundaryObservation  # noqa: E402
from gate3_closedloop.features import build_feature_record, public_block, stall_flag  # noqa: E402
from gate3_closedloop.fsm import BoundaryArbiterFSM, EP_LEN  # noqa: E402
from gate3_closedloop.isolation import assert_fold0  # noqa: E402
from gate3_closedloop import oracle_guard  # noqa: E402
from gate3_closedloop.oracle_guard import eval_only_oracle_context  # noqa: E402
from gate3_closedloop.snapshots import dump_query_snapshot, verify_snapshot  # noqa: E402

OUT = ROOT / "outputs/gate3_fold0_closedloop"
LP = "4"
from gate1b_real_loop import REPAIR_RETREAT_STEPS, REPAIR_RECOVER_BUDGET, REPAIR_DELTA_XYZ


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def atomic_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False, default=_json_default) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class GuardedSession:
    """The worker emits no labels until the FSM ends this subtask."""

    def __init__(self, inner):
        if not inner.boot.get("deferred_evaluation"):
            raise RuntimeError("unprotected simulator worker")
        self._inner = inner
        self.boot = inner.boot
        self.timing = {}

    def reset(self, *args):
        self._inner.reset(*args)

    def begin_task(self, *args):
        self._inner.begin_task(*args)

    def observe(self, *args):
        return self._public(self._inner.observe(*args))

    def step(self, command, image):
        return self._public(self._inner.step(command, include_images=image, skip_render=not image, timeout=300))

    def _public(self, raw):
        from gate3_closedloop.deferred_worker import PUBLIC_FIELDS
        if set(raw) - PUBLIC_FIELDS:
            raise RuntimeError("unexpected private worker field")
        return raw

    def get_task_info(self, *args):
        oracle_guard._check("get_task_info")
        raise RuntimeError("use finish_subtask")

    def finish_subtask(self, n, stop):
        oracle_guard._check("oracle_steps")
        result = self._inner.request(dict(op="finish_subtask", steps=n, stop=stop))
        truth = result["oracle_steps"]
        if result["online_reads"] != 0 or len(truth) != n or any(type(v) is not bool for v in truth):
            raise RuntimeError("invalid deferred evaluation")
        self.timing = result["timing"]
        return truth


def clear_flower_cache(policy):
    # GatePolicy.reset_model holds the lock only around reset(). Keep all writes atomic.
    with policy.lock:
        model = policy.model
        model.reset()
        model.pred_action_seq = None
        model.rollout_step_counter = 0
        if model.pred_action_seq is not None or model.rollout_step_counter != 0:
            raise RuntimeError("FLOWER cache not cleared")


def reset_after_retreat(policy, slot, detector, t_det):
    """1B builds a continuation chunk at t0, then discards it on repair.

    GatePolicy samples lazily, so consume that deterministic seed index without
    doing an unused forward. The recovery starts with the following chunk.
    """
    if slot.chunk_idx != t_det // 10:
        raise RuntimeError("repair chunk clock mismatch")
    discarded = slot.chunk_idx
    slot.chunk_idx += 1
    clear_flower_cache(policy)
    old_rows = len(detector.rows)
    detector.rearm_trigger()
    if detector.triggered or len(detector.rows) != old_rows:
        raise RuntimeError("repair rearm changed detector history")
    return discarded


def run_chain(chain, chain_index, reset_state, policy, official, annotations, detector, scorer, allowed_arms,
              arm_name, dump_snapshots, natural, directed, cancel=None):
    import gate1a_287 as g1
    from gate1b_real_loop import make_relative
    from pilot_mesa_concurrency_2 import _assert_boot
    from skill_handoff_3d.env_action import command_from_bits, command_sha256, env_command
    from skill_handoff_3d import worker_session

    cid = chain["chain_id"]
    assert_fold0(cid)
    if len(chain["sequence"]) != 5:
        raise RuntimeError("expected a five-task chain")
    if worker_session.WORKER != Path(__file__).with_name("deferred_worker.py"):
        raise RuntimeError("wrong simulator worker")
    started = time.perf_counter()
    before = oracle_guard.online_reads()
    raw_session = worker_session.WorkerSession(
        "mesa_surfaceless_egl", extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP},
        exclusive=False)
    try:
        session = GuardedSession(raw_session)
        _assert_boot(session.boot, LP)
        session.reset(*reset_state[:2])
        boot_s = time.perf_counter() - started
        slot = g1.Slot(cid)
        fsm = BoundaryArbiterFSM(scorer, allowed_arms=allowed_arms)
        subtasks = []
        snapshots = 0
        for si, task in enumerate(chain["sequence"]):
            lang = annotations[task][0]
            lang_next = annotations[chain["sequence"][si + 1]][0] if si < 4 else None
            clear_flower_cache(policy)
            slot.begin(si)
            session.begin_task(task, lang)
            raw = session.observe(True)
            if raw["public_obs"]["lang_text"] != lang:
                raise RuntimeError("worker language mismatch")
            detector.reset()
            fsm.reset_subtask()
            initial_grids, robot0 = g1.grids(raw), g1.robot_from_raw(raw)
            previous_grids = previous_feat = None
            goal = {"lang_text": lang}
            features, feat0 = policy.encode(policy.preprocess(raw, official), goal)
            start_trace = initial_trace(raw, feat0)
            blocks, public_blocks, decisions, repairs = [], [], [], []
            t_phys = t_det = recover_left = 0
            handoff = None
            tail_steps = 0
            while t_phys < EP_LEN:
                if cancel is not None and cancel.is_set():
                    raise RuntimeError("peer stopped")
                actions, chunk = policy.sample(slot, features)
                if recover_left == REPAIR_RECOVER_BUDGET:
                    if chunk["chunk_idx"] != repairs[-1]["discarded_chunk_idx"] + 1:
                        raise RuntimeError("stale recovery action chunk")
                    repairs[-1]["first_resampled_idx"] = chunk["chunk_idx"]
                n = min(10, EP_LEN - t_phys)
                command_bits = []
                for j, action in enumerate(actions[:n]):
                    command = env_command(action)
                    raw = session.step(command, image=(j == 9))
                    if raw["command"]["sha256"] != command_sha256(command):
                        raise RuntimeError("environment command hash drifted")
                    command_bits.append([int(x) for x in raw["command"]["bits"]])
                if len(command_bits) != n:
                    raise RuntimeError("incomplete action chunk")
                t_phys += n
                if n < 10:
                    tail_steps = n
                    break
                t_det += 10
                if t_phys - t_det != REPAIR_RETREAT_STEPS * len(repairs):
                    raise RuntimeError("dual clock drift")
                t_start = time.perf_counter()
                features, feat = policy.encode(policy.preprocess(raw, official), goal)
                encode_seconds = time.perf_counter() - t_start
                robot, grids = g1.robot_from_raw(raw), g1.grids(raw)
                feature = g1.boundary_feature(si, t_det, feat, feat0, previous_feat, robot, robot0,
                    command_bits, encode_seconds, lang, raw, initial_grids, previous_grids)
                prev = blocks[-1] if blocks else None
                last = command_from_bits(command_bits[-1])
                block = dict(t_phys=t_phys, t_det=t_det, command_bits=command_bits, sample=sample_trace(chunk),
                    tcp_pos=robot[:3].tolist(), tcp_orn=robot[3:6].tolist(),
                    delta_tcp_pos_prev_m=None if not prev else (robot[:3] - np.asarray(prev["tcp_pos"])).tolist(),
                    delta_tcp_orn_prev_rad=None if not prev else (robot[3:6] - np.asarray(prev["tcp_orn"])).tolist(),
                    gripper_cmd_last=float(last[-1]), rgb_static_sha256=raw["rgb_sha256"]["rgb_static"],
                    rgb_gripper_sha256=raw["rgb_sha256"]["rgb_gripper"], encode_seconds=encode_seconds,
                    repair_recovery=bool(recover_left), decision_used_oracle=False)
                g1.add_grid_fields(block, initial_grids, previous_grids, grids)
                prediction = detector.step_public(feature, t_phys)
                score = float(prediction["score"])
                block.update(detector_score=score, detector_first_trigger=bool(prediction["first_trigger"]))
                blocks.append(block)
                public_blocks.append(public_block(block, t_det, first=len(blocks) == 1))
                previous_feat, previous_grids = feat, grids
                if recover_left:
                    recover_left -= 10
                    repairs[-1]["recovery_steps"] += 10
                    if prediction["first_trigger"]:
                        handoff = dict(t=t_phys, t_det=t_det, score=score, reason="repair_recovery")
                        break
                    if recover_left == 0:
                        fsm.on_repair_finished(False)
                        repairs[-1]["cooldown_after"] = fsm.query_cooldown_left
                    continue

                record = build_feature_record(task, si, si == 4, public_blocks)
                observation = BoundaryObservation(
                    task_name=task, subtask_idx=si, is_last_subtask=si == 4, t_phys=t_phys,
                    remaining_steps=EP_LEN - t_phys, detector_score=score, is_stalled=stall_flag(public_blocks),
                    trigger_reason="detector_boundary", interventions_used=fsm.interventions_used,
                    repairs_used=fsm.repairs_used, prefix_blocks=public_blocks, feature_record=record,
                    flower_valid_token_mean=np.asarray(feat, dtype=np.float16),
                    rgb_static=raw["rgb"]["rgb_static"], rgb_gripper=raw["rgb"]["rgb_gripper"],
                    lang_cur=lang, lang_next=lang_next)
                decision = fsm.decide(observation)
                decisions.append(dict(t_phys=t_phys, t_det=t_det, score=score, stalled=observation.is_stalled,
                                      remaining_steps=observation.remaining_steps, **vars(decision)))
                if decision.queried and dump_snapshots:
                    path = dump_query_snapshot(arm_name, cid, si, t_phys, observation, decision)
                    verify_snapshot(path, block)
                    snapshots += 1
                if decision.kind == "handoff":
                    handoff = dict(t=t_phys, t_det=t_det, score=score, reason=decision.reason)
                    break
                if decision.kind == "timeout":
                    break
                if decision.kind == "repair":
                    event = dict(t_phys=t_phys, t_det=t_det, score=score, recovery_steps=0, retreat_bits=[])
                    repairs.append(event)
                    for _ in range(REPAIR_RETREAT_STEPS):
                        cmd = make_relative(session, REPAIR_DELTA_XYZ, block["gripper_cmd_last"])
                        raw = session.step(cmd, image=False)
                        event["retreat_bits"].append(raw["command"]["bits"])
                        t_phys += 1
                    event["discarded_chunk_idx"] = reset_after_retreat(policy, slot, detector, t_det)
                    event.update(cache_cleared=True, rearmed=True)
                    raw = session.observe(True)
                    features, _ = policy.encode(policy.preprocess(raw, official), goal)
                    recover_left = REPAIR_RECOVER_BUDGET
                elif decision.reason == "suppress_088":
                    detector.rearm_trigger()
            if t_phys > EP_LEN or (handoff is None and t_phys != EP_LEN):
                raise RuntimeError("invalid stop")
            with eval_only_oracle_context():
                truth = session.finish_subtask(t_phys, "handoff" if handoff else "timeout")
                ok = bool(handoff and truth[handoff["t"] - 1])
                for event in repairs:
                    event["oracle_at_trigger"] = truth[event["t_phys"] - 1]
                    event["oracle_after_retreat"] = truth[event["t_phys"] + REPAIR_RETREAT_STEPS - 1]
                    event["oracle_after_recovery"] = truth[event["t_phys"] + REPAIR_RETREAT_STEPS + event["recovery_steps"] - 1]
                for b in blocks:
                    b["oracle_last"] = truth[b["t_phys"] - 1]
                item = dict(index=si, name=task, lang=lang, initial=start_trace, blocks=blocks, handoff=handoff,
                    oracle_any=any(truth), oracle_at_handoff=ok, oracle_at_final_step=truth[-1],
                    completed_ok_final=ok, t_phys=t_phys, t_det=t_det, tail_steps=tail_steps,
                    detector_rows=len(detector.rows), state_machine="Handoff" if handoff else "Timeout",
                    deferred_high_score=fsm.deferred_high_score, repair_events=repairs, decisions=decisions,
                    default_088_returns=fsm.default_088_returns, interventions_used=fsm.interventions_used,
                    repairs_used=fsm.repairs_used)
            subtasks.append(item)
            # Do not stop on an incorrect handoff. Preserve the autonomous Gate 1A protocol.
            if handoff is None:
                break

        prefix = next((s["index"] for s in subtasks if not s["completed_ok_final"]), len(subtasks))
        reads = oracle_guard.online_reads() - before
        if reads:
            raise RuntimeError("online oracle access")
        return dict(protocol="gate3-fold0-closedloop-v2", arm=arm_name, chain_id=cid, chain_index=chain_index,
            sequence=chain["sequence"], category=g1.category(cid, natural, directed, chain), worker_exit=0,
            subtasks=subtasks, true_completed_prefix_at_handoff=prefix,
            env_steps=sum(s["t_phys"] for s in subtasks), rollout_seconds=time.perf_counter() - started,
            boot_reset_seconds=boot_s, worker_timing=session.timing, snapshots_verified=snapshots,
            attribution=attribute_chain(subtasks), oracle_online_reads=reads,
            decision_contract=dict(oracle_used_for_decision=False, deferred_worker=True, model_reset_each_subtask=True),
            sealed=True)
    finally:
        process = raw_session.proc
        raw_session.close()
        if process is None or process.returncode != 0:
            raise RuntimeError(f"worker failed: {raw_session.stderr_tail()}")


def compare_alignment(record, archived, tol=1e-6):
    diffs, peak = [], 0.
    for key in ("chain_id", "sequence", "true_completed_prefix_at_handoff", "env_steps"):
        if record[key] != archived[key]:
            diffs.append(key)
    if len(record["subtasks"]) != len(archived["subtasks"]):
        diffs.append("subtask count")
    for got, ref in zip(record["subtasks"], archived["subtasks"]):
        for key in ("index", "name", "t_phys", "t_det", "oracle_any", "oracle_at_handoff"):
            if got[key] != ref[key]:
                diffs.append(f"{key}_s{got['index']}")
        if bool(got["handoff"]) != bool(ref["handoff"]) or len(got["blocks"]) != len(ref["blocks"]):
            diffs.append(f"stop_s{got['index']}")
        for gb, rb in zip(got["blocks"], ref["blocks"]):
            for key in ("t_phys", "t_det", "detector_first_trigger", "oracle_last", "command_bits",
                        "rgb_static_sha256", "rgb_gripper_sha256"):
                if gb[key] != rb[key]:
                    diffs.append(f"{key}_s{got['index']}_t{rb['t_phys']}")
            for key in ("detector_score", "delta_tcp_pos_prev_m", "delta_tcp_orn_prev_rad",
                        "static_grid_l1_prev", "gripper_grid_l1_prev", "static_grid_l1_start", "gripper_grid_l1_start"):
                a, b = gb[key], rb[key]
                if a is None and b is None:
                    continue
                if a is None or b is None or np.shape(a) != np.shape(b):
                    diffs.append(f"{key}_shape")
                    continue
                delta = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
                if not np.isfinite(delta) or delta > tol:
                    diffs.append(f"{key}_s{got['index']}_t{rb['t_phys']}")
                peak = max(peak, delta)
    return dict(passed=not diffs, max_abs_diff=peak, diffs=diffs[:20], n_diffs=len(diffs),
                n_blocks=sum(len(s["blocks"]) for s in record["subtasks"]))


class Pool:
    def __init__(self, n):
        self.n = n
        self.cancel = threading.Event()
        self.errors = []
        self.lock = threading.Lock()

    def run(self, jobs, fn):
        queue = list(jobs)
        qlock = threading.Lock()

        def worker():
            while True:
                with qlock:
                    if not queue or self.cancel.is_set():
                        return
                    job = queue.pop()
                try:
                    fn(job)
                except Exception:
                    self.cancel.set()
                    with self.lock:
                        self.errors.append(traceback.format_exc())
                    print(self.errors[-1], flush=True)

        threads = [threading.Thread(target=worker) for _ in range(self.n)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return list(self.errors)
