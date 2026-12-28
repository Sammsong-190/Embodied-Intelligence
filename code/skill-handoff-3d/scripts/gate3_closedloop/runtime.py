"""Closed-loop Fold-0 runner. Simulator imports stay inside the GPU entrypoint."""
from __future__ import annotations

import hashlib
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

from gate3_closedloop.attribution import attribute_chain  # noqa: E402
from gate3_closedloop.contract import BoundaryObservation  # noqa: E402
from gate3_closedloop.features import build_feature_record, public_block, stall_flag  # noqa: E402
from gate3_closedloop.fsm import BoundaryArbiterFSM, COOLDOWN, EP_LEN  # noqa: E402
from gate3_closedloop.isolation import assert_allowed_chain, assert_eval_chains, load_fold_plan  # noqa: E402
from gate3_closedloop import oracle_guard  # noqa: E402
from gate3_closedloop.oracle_guard import eval_only_oracle_context  # noqa: E402
from gate3_closedloop.snapshots import dump_query_snapshot  # noqa: E402

OUT = ROOT / "outputs/gate3_fold0_closedloop"
LP = "4"
REPAIR_RETREAT_STEPS = 4
REPAIR_RECOVER_BUDGET = 30
REPAIR_DELTA_XYZ = (0.0, 0.0, 0.01)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def atomic_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=_json_default) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class GuardedSession:
    """Strip oracle fields from online observations. Eval reads use a side channel."""

    def __init__(self, inner):
        self.inner = inner
        self._oracle = []

    def __getattr__(self, name):
        if name in {"get_task_info", "oracle"} or str(name).startswith("oracle"):
            oracle_guard._check(name)
        return getattr(self.inner, name)

    @property
    def boot(self):
        return self.inner.boot

    @property
    def proc(self):
        return self.inner.proc

    def stderr_tail(self):
        return self.inner.stderr_tail()

    def close(self):
        return self.inner.close()

    def reset(self, *args, **kwargs):
        return self.inner.reset(*args, **kwargs)

    def begin_task(self, *args, **kwargs):
        return self.inner.begin_task(*args, **kwargs)

    def observe(self, *args, **kwargs):
        return self._public(self.inner.observe(*args, **kwargs), record_oracle=False)

    def step(self, *args, **kwargs):
        return self._public(self.inner.step(*args, **kwargs), record_oracle=True)

    def _public(self, raw, record_oracle=False):
        if record_oracle:
            oracle = raw.get("oracle")
            self._oracle.append(None if oracle is None else bool(oracle))
        public = {}
        for key, value in raw.items():
            if str(key).startswith("oracle") or key == "oracle":
                continue
            if key == "privileged" and isinstance(value, dict):
                public[key] = {pk: pv for pk, pv in value.items() if "oracle" not in str(pk)}
            else:
                public[key] = value
        return public

    def oracle_tail(self, n: int) -> list:
        if not oracle_guard._EVAL:
            oracle_guard._check("oracle")
        return list(self._oracle[-n:])


def clear_flower_cache(policy) -> None:
    policy.reset_model()
    model = policy.model
    if hasattr(model, "pred_action_seq"):
        model.pred_action_seq = None
    if hasattr(model, "rollout_step_counter"):
        model.rollout_step_counter = 0


def run_chain(chain, chain_index, reset_state, policy, official, annotations, detector, scorer, allowed_arms,
              arm_name, dump_snapshots, natural, directed):
    import gate1a_287 as g1
    from gate1b_real_loop import make_relative
    from pilot_mesa_concurrency_2 import _assert_boot
    from skill_handoff_3d.env_action import command_from_bits
    from skill_handoff_3d.worker_session import WorkerSession

    assert_allowed_chain(chain["chain_id"])
    raw_session = WorkerSession(
        "mesa_surfaceless_egl",
        extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP},
        exclusive=False,
    )
    session = GuardedSession(raw_session)
    slot = g1.Slot(chain["chain_id"])
    fsm = BoundaryArbiterFSM(scorer, allowed_arms=allowed_arms)
    subtasks = []
    started = time.perf_counter()
    online_oracle_reads_before = oracle_guard.ONLINE_READS
    try:
        _assert_boot(session.boot, LP)
        session.reset(*reset_state[:2])
        for subtask_idx, task in enumerate(chain["sequence"]):
            lang = annotations[task][0]
            lang_next = None
            if subtask_idx + 1 < len(chain["sequence"]):
                lang_next = annotations[chain["sequence"][subtask_idx + 1]][0]
            clear_flower_cache(policy)
            slot.begin(subtask_idx)
            session.begin_task(task, lang)
            raw = session.observe(True)
            if raw["public_obs"]["lang_text"] != lang:
                raise RuntimeError("worker language differs from annotation")
            detector.reset()
            fsm.reset_subtask()
            initial_grids = g1.grids(raw)
            previous_grids = None
            previous_feat = None
            robot0 = g1.robot_from_raw(raw)
            obs = policy.preprocess(raw, official)
            goal = {"lang_text": lang}
            features, feat0 = policy.encode(obs, goal)
            actions, _chunk = policy.sample(slot, features)
            blocks = []
            public_blocks = []
            decisions = []
            repair_events = []
            handoff = None
            t_phys = 0
            t_det = 0
            deferred_high = False
            oracle_cursor = len(session._oracle)

            def execute_n(n):
                nonlocal raw, t_phys
                bits = []
                last = None
                from skill_handoff_3d.env_action import command_sha256, env_command
                for action in actions[:n]:
                    command = env_command(action)
                    last = session.step(command, include_images=True, timeout=300)
                    if last["command"]["sha256"] != command_sha256(command):
                        raise RuntimeError("environment command hash drifted")
                    bits.append([int(item) for item in last["command"]["bits"]])
                t_phys += n
                return last, bits

            while t_phys < EP_LEN:
                remaining = EP_LEN - t_phys
                if remaining < 10:
                    execute_n(remaining)
                    break
                block_started = time.perf_counter()
                raw, command_bits = execute_n(10)
                t_det += 10
                obs_img = policy.preprocess(raw, official)
                encode_started = time.perf_counter()
                next_features, feat = policy.encode(obs_img, goal)
                encode_seconds = time.perf_counter() - encode_started
                robot = g1.robot_from_raw(raw)
                current_grids = g1.grids(raw)
                feature = g1.boundary_feature(
                    subtask_idx, t_det, feat, feat0, previous_feat, robot, robot0,
                    command_bits, encode_seconds, lang, raw, initial_grids, previous_grids,
                )
                last_command = command_from_bits(command_bits[-1])
                block = {
                    "t_phys": t_phys,
                    "t_det": t_det,
                    "command_bits": command_bits,
                    "tcp_pos": [float(x) for x in robot[:3]],
                    "delta_tcp_pos_prev_m": None if not blocks else [float(x) for x in (robot[:3] - np.asarray(blocks[-1]["tcp_pos"]))],
                    "delta_tcp_orn_prev_rad": None if not blocks else [float(x) for x in (robot[3:6] - np.asarray(blocks[-1]["tcp_orn"]))],
                    "tcp_orn": [float(x) for x in robot[3:6]],
                    "gripper_cmd_last": float(last_command[-1]),
                    "rgb_static_sha256": raw["rgb_sha256"]["rgb_static"],
                    "rgb_gripper_sha256": raw["rgb_sha256"]["rgb_gripper"],
                    "block_wall_seconds": time.perf_counter() - block_started,
                }
                g1.add_grid_fields(block, initial_grids, previous_grids, current_grids)
                prediction = detector.step(feature)
                block["detector_score"] = float(prediction["score"])
                block["detector_first_trigger"] = bool(prediction["first_trigger"])
                block["decision_used_oracle"] = False
                blocks.append(block)
                pub = public_block(block, t_det, first=not public_blocks)
                public_blocks.append(pub)
                record = build_feature_record(task, subtask_idx, subtask_idx == len(chain["sequence"]) - 1, public_blocks)
                observation = BoundaryObservation(
                    task_name=task,
                    subtask_idx=subtask_idx,
                    is_last_subtask=subtask_idx == len(chain["sequence"]) - 1,
                    t_phys=t_phys,
                    remaining_steps=EP_LEN - t_phys,
                    detector_score=float(prediction["score"]),
                    is_stalled=stall_flag(public_blocks),
                    trigger_reason="detector_boundary",
                    interventions_used=fsm.interventions_used,
                    repairs_used=fsm.repairs_used,
                    prefix_blocks=public_blocks,
                    feature_record=record,
                    flower_valid_token_mean=np.asarray(feat, dtype=np.float16),
                    rgb_static=raw["rgb"]["rgb_static"],
                    rgb_gripper=raw["rgb"]["rgb_gripper"],
                    lang_cur=lang,
                    lang_next=lang_next,
                )
                decision = fsm.decide(observation)
                decisions.append({
                    "t_phys": t_phys, "t_det": t_det, "score": float(prediction["score"]),
                    "kind": decision.kind, "arm": decision.arm, "priority": decision.priority,
                    "queried": decision.queried, "returned_to_default_088": decision.returned_to_default_088,
                    "reason": decision.reason, "interventions_used": decision.interventions_used,
                    "repairs_used": decision.repairs_used, "scores": decision.scores,
                })
                if decision.queried and dump_snapshots:
                    dump_query_snapshot(arm_name, chain["chain_id"], subtask_idx, t_phys, observation, decision)
                if fsm.deferred_high_score:
                    deferred_high = True
                if decision.kind == "handoff":
                    handoff = {"t": t_phys, "t_det": t_det, "score": float(prediction["score"]), "reason": decision.reason}
                    break
                if decision.kind == "timeout" or t_phys >= EP_LEN:
                    break
                if decision.kind == "repair":
                    gripper_sign = float(block["gripper_cmd_last"])
                    repair_events.append({"t_phys": t_phys, "t_det": t_det, "score": float(prediction["score"])})
                    for _ in range(REPAIR_RETREAT_STEPS):
                        if t_phys >= EP_LEN:
                            break
                        command = make_relative(session, REPAIR_DELTA_XYZ, gripper_sign)
                        raw = session.step(command, include_images=True, timeout=300)
                        t_phys += 1
                    previous_feat = feat
                    previous_grids = current_grids
                    detector.triggered = False
                    fsm.trigger_armed = True
                    clear_flower_cache(policy)
                    raw = session.observe(True)
                    obs_img = policy.preprocess(raw, official)
                    features, feat = policy.encode(obs_img, goal)
                    actions, _chunk = policy.sample(slot, features)
                    recovered = False
                    recover_left = REPAIR_RECOVER_BUDGET
                    while recover_left >= 10 and t_phys + 10 <= EP_LEN:
                        raw, command_bits = execute_n(10)
                        recover_left -= 10
                        t_det += 10
                        obs_img = policy.preprocess(raw, official)
                        next_features, feat = policy.encode(obs_img, goal)
                        robot = g1.robot_from_raw(raw)
                        current_grids = g1.grids(raw)
                        feature = g1.boundary_feature(
                            subtask_idx, t_det, feat, feat0, previous_feat, robot, robot0,
                            command_bits, 0.0, lang, raw, initial_grids, previous_grids,
                        )
                        last_command = command_from_bits(command_bits[-1])
                        block = {
                            "t_phys": t_phys, "t_det": t_det, "command_bits": command_bits,
                            "tcp_pos": [float(x) for x in robot[:3]],
                            "delta_tcp_pos_prev_m": [float(x) for x in (robot[:3] - np.asarray(blocks[-1]["tcp_pos"]))],
                            "delta_tcp_orn_prev_rad": [float(x) for x in (robot[3:6] - np.asarray(blocks[-1]["tcp_orn"]))],
                            "tcp_orn": [float(x) for x in robot[3:6]],
                            "gripper_cmd_last": float(last_command[-1]),
                            "rgb_static_sha256": raw["rgb_sha256"]["rgb_static"],
                            "rgb_gripper_sha256": raw["rgb_sha256"]["rgb_gripper"],
                            "repair_recovery": True,
                        }
                        g1.add_grid_fields(block, initial_grids, previous_grids, current_grids)
                        prediction = detector.step(feature)
                        block["detector_score"] = float(prediction["score"])
                        block["detector_first_trigger"] = bool(prediction["first_trigger"])
                        block["decision_used_oracle"] = False
                        blocks.append(block)
                        public_blocks.append(public_block(block, t_det, first=False))
                        score = float(prediction["score"])
                        if score >= 0.88:
                            handoff = {"t": t_phys, "t_det": t_det, "score": score, "reason": "repair_recovery"}
                            recovered = True
                            break
                        previous_feat = feat
                        previous_grids = current_grids
                        features = next_features
                        if recover_left >= 10 and t_phys + 10 <= EP_LEN:
                            actions, _chunk = policy.sample(slot, features)
                    if recovered:
                        break
                    fsm.on_repair_finished(False)
                    if t_phys >= EP_LEN:
                        break
                    previous_feat = feat
                    previous_grids = current_grids
                    features = next_features
                    if t_phys + 10 <= EP_LEN:
                        actions, _chunk = policy.sample(slot, features)
                    continue
                previous_feat = feat
                previous_grids = current_grids
                features = next_features
                actions, _chunk = policy.sample(slot, features)

            with eval_only_oracle_context():
                oracle_steps = session.oracle_tail(max(0, len(session._oracle) - oracle_cursor))
                oracle_steps = [bool(x) for x in oracle_steps if x is not None]
                oracle_at_handoff = bool(handoff) and bool(oracle_steps[-1]) if oracle_steps else False
                # Handoff oracle is the last physical step of the deciding block, not a later retreat.
                if handoff is not None:
                    # Recompute from the deciding boundary: last oracle sample at handoff time.
                    # oracle_steps includes retreat/recovery; use the sample aligned to handoff t.
                    oracle_at_handoff = bool(oracle_steps[handoff["t"] - 1]) if handoff["t"] <= len(oracle_steps) else bool(oracle_steps[-1])
                for event in repair_events:
                    idx = int(event["t_phys"]) - 1
                    event["oracle_at_trigger"] = bool(oracle_steps[idx]) if 0 <= idx < len(oracle_steps) else False
                completed_ok_final = bool(handoff) and oracle_at_handoff
            item = {
                "index": subtask_idx,
                "name": task,
                "lang": lang,
                "blocks": blocks,
                "handoff": handoff,
                "oracle_any": bool(any(oracle_steps)),
                "oracle_at_handoff": oracle_at_handoff,
                "completed_ok_final": completed_ok_final,
                "t_phys": t_phys,
                "t_det": t_det,
                "detector_rows": len(detector.rows),
                "state_machine": "Handoff" if handoff else "Timeout",
                "deferred_high_score": deferred_high,
                "repair_events": repair_events,
                "decisions": decisions,
                "default_088_returns": fsm.default_088_returns,
                "interventions_used": fsm.interventions_used,
                "repairs_used": fsm.repairs_used,
            }
            subtasks.append(item)
            if handoff is None:
                break

        prefix_handoff = 0
        for item in subtasks:
            if item["handoff"] and item["oracle_at_handoff"] and prefix_handoff == item["index"]:
                prefix_handoff += 1
            else:
                break
        elapsed = time.perf_counter() - started
        record = {
            "protocol": "gate3-fold0-closedloop-v1",
            "arm": arm_name,
            "chain_id": chain["chain_id"],
            "chain_index": chain_index,
            "sequence": chain["sequence"],
            "category": g1.category(chain["chain_id"], natural, directed, chain),
            "worker_exit": 0,
            "subtasks": subtasks,
            "true_completed_prefix_at_handoff": prefix_handoff,
            "env_steps": sum(int(x["t_phys"]) for x in subtasks),
            "rollout_seconds": elapsed,
            "attribution": attribute_chain(subtasks),
            "oracle_online_reads": oracle_guard.ONLINE_READS - online_oracle_reads_before,
            "decision_contract": {"oracle_used_for_decision": False, "model_reset_each_subtask": True},
            "sealed": True,
        }
        if record["oracle_online_reads"] != 0:
            raise RuntimeError("online oracle reads were recorded")
        return record
    finally:
        process = raw_session.proc
        raw_session.close()
        if process is not None and process.returncode not in (None, 0):
            raise RuntimeError(f"worker exit {process.returncode}: {raw_session.stderr_tail()}")


def compare_alignment(record: dict, archived: dict, tol: float = 1e-6) -> dict:
    diffs = []
    if record["true_completed_prefix_at_handoff"] != archived["true_completed_prefix_at_handoff"]:
        diffs.append("prefix")
    if len(record["subtasks"]) != len(archived["subtasks"]):
        diffs.append("n_subtasks")
    for got, ref in zip(record["subtasks"], archived["subtasks"]):
        if int(got["t_phys"]) != int(ref["t_phys"]):
            diffs.append(f"steps_s{got['index']}")
        if len(got["blocks"]) != len(ref["blocks"]):
            diffs.append(f"n_blocks_s{got['index']}")
            continue
        for gb, rb in zip(got["blocks"], ref["blocks"]):
            if abs(float(gb["detector_score"]) - float(rb["detector_score"])) > tol:
                diffs.append(f"score_s{got['index']}_t{rb['t_phys']}")
            for key in ("delta_tcp_pos_prev_m", "delta_tcp_orn_prev_rad"):
                if rb[key] is None:
                    if gb[key] is not None:
                        diffs.append(f"{key}_null_t{rb['t_phys']}")
                else:
                    delta = np.max(np.abs(np.asarray(gb[key], dtype=np.float64) - np.asarray(rb[key], dtype=np.float64)))
                    if float(delta) > tol:
                        diffs.append(f"{key}_t{rb['t_phys']}")
            for key in ("static_grid_l1_prev", "gripper_grid_l1_prev", "static_grid_l1_start", "gripper_grid_l1_start"):
                if rb[key] is None:
                    if gb[key] is not None:
                        diffs.append(f"{key}_null")
                elif abs(float(gb[key]) - float(rb[key])) > tol:
                    diffs.append(f"{key}_t{rb['t_phys']}")
    return {"passed": not diffs, "diffs": diffs[:20], "n_diffs": len(diffs)}


class Pool:
    def __init__(self, n):
        self.n = n
        self.errors = []
        self.lock = threading.Lock()

    def run(self, jobs, fn):
        queue = list(jobs)
        qlock = threading.Lock()

        def worker():
            while True:
                with qlock:
                    if not queue:
                        return
                    job = queue.pop()
                try:
                    fn(job)
                except Exception:
                    with self.lock:
                        self.errors.append(traceback.format_exc())
                    print(self.errors[-1], flush=True)

        threads = [threading.Thread(target=worker) for _ in range(self.n)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return list(self.errors)
