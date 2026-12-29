"""Independent frozen Gate 1A first-trigger loop on the designated hardware.

The original entry point writes to the historical chain store and reads a label
after every step. This path uses its sampling and detector implementations but
evaluates labels only in finish_subtask. No arbiter, scorer or archived actions.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from gate3_closedloop.attribution import attribute_chain
from gate3_closedloop.isolation import assert_fold0
from gate3_closedloop.oracle_guard import eval_only_oracle_context, online_reads
from gate3_closedloop.threshold_audit import initial_trace, sample_trace


def run_reference(ctx, cid, arm, render_all, cancel):
    import gate1a_287 as g1
    from gate3_closedloop.runtime import GuardedSession
    from pilot_mesa_concurrency_2 import _assert_boot
    from skill_handoff_3d.env_action import env_command, command_sha256, command_from_bits
    from skill_handoff_3d import worker_session

    assert_fold0(cid)
    chain = ctx["train"][cid]
    if (len(chain["sequence"]) != 5 or g1.EP_LEN != 360 or
            worker_session.WORKER != Path(__file__).with_name("deferred_worker.py")):
        raise RuntimeError("invalid reference context")
    policy, official = ctx["policy"], ctx["official"]
    detector = ctx["shared"].new_state()
    slot = g1.Slot(cid)
    started = time.perf_counter()
    raw = worker_session.WorkerSession("mesa_surfaceless_egl", exclusive=False, extra_env={
        "SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": g1.LP})
    proc = raw.proc
    subtasks = []
    try:
        session = GuardedSession(raw)
        _assert_boot(session.boot, g1.LP)
        session.reset(*ctx["reset_states"][cid][:2])
        boot = time.perf_counter() - started
        for index, task in enumerate(chain["sequence"]):
            lang = ctx["annotations"][task][0]
            policy.reset_model()
            slot.begin(index)
            session.begin_task(task, lang)
            state = session.observe(True)
            if state["public_obs"]["lang_text"] != lang:
                raise RuntimeError("reference language drift")
            detector.reset()
            first_grids, robot0 = g1.grids(state), g1.robot_from_raw(state)
            goal = {"lang_text": lang}
            features, feat0 = policy.encode(policy.preprocess(state, official), goal)
            start_trace = initial_trace(state, feat0)
            previous_feat = previous_grids = handoff = None
            blocks = []
            for t in range(10, g1.EP_LEN + 1, 10):
                if cancel.is_set():
                    raise RuntimeError("peer stopped")
                actions, chunk = policy.sample(slot, features)
                bits = []
                for j, action in enumerate(actions):
                    command = env_command(action)
                    state = session.step(command, image=render_all or j == 9)
                    if state["command"]["sha256"] != command_sha256(command):
                        raise RuntimeError("reference command drift")
                    bits.append([int(v) for v in state["command"]["bits"]])
                if len(bits) != 10:
                    raise RuntimeError("incomplete reference chunk")
                obs = policy.preprocess(state, official)
                tic = time.perf_counter()
                features, feat = policy.encode(obs, goal)
                encode_s = time.perf_counter() - tic
                robot, grids = g1.robot_from_raw(state), g1.grids(state)
                row = g1.boundary_feature(index, t, feat, feat0, previous_feat, robot, robot0, bits,
                                          encode_s, lang, state, first_grids, previous_grids)
                block = dict(t_phys=t, t_det=t, command_bits=bits, tcp_pos=robot[:3].tolist(),
                    tcp_orn=robot[3:6].tolist(), gripper_cmd_last=float(command_from_bits(bits[-1])[-1]),
                    delta_tcp_pos_prev_m=None if not blocks else (robot[:3] - blocks[-1]["tcp_pos"]).tolist(),
                    delta_tcp_orn_prev_rad=None if not blocks else (robot[3:6] - blocks[-1]["tcp_orn"]).tolist(),
                    rgb_static_sha256=state["rgb_sha256"]["rgb_static"],
                    rgb_gripper_sha256=state["rgb_sha256"]["rgb_gripper"],
                    sample=sample_trace(chunk), encode_seconds=encode_s, decision_used_oracle=False)
                g1.add_grid_fields(block, first_grids, previous_grids, grids)
                pred = detector.step(row)
                block.update(detector_score=float(pred["score"]), detector_first_trigger=bool(pred["first_trigger"]))
                blocks.append(block)
                if pred["first_trigger"]:
                    handoff = dict(t=t, score=float(pred["score"]))
                    break
                previous_grids, previous_feat = grids, feat
            with eval_only_oracle_context():
                truth = session.finish_subtask(t, "handoff" if handoff else "timeout")
                for b in blocks:
                    b["oracle_last"] = truth[b["t_phys"] - 1]
                ok = bool(handoff and truth[-1])
                subtasks.append(dict(index=index, name=task, lang=lang, initial=start_trace,
                    t_phys=t, t_det=t, blocks=blocks, handoff=handoff, oracle_any=any(truth),
                    oracle_at_handoff=ok, oracle_at_final_step=truth[-1], completed_ok_final=ok,
                    detector_rows=len(detector.rows), repair_events=[], deferred_high_score=False))
            if handoff is None:
                break
        timing = session.timing
    finally:
        raw.close()
        if proc is None or proc.returncode != 0:
            raise RuntimeError(f"reference worker exit: {raw.stderr_tail()}")
    prefix = next((s["index"] for s in subtasks if not s["completed_ok_final"]), len(subtasks))
    steps = sum(s["t_phys"] for s in subtasks)
    if online_reads() or timing["n_render"] != (steps if render_all else steps // 10):
        raise RuntimeError("reference render schedule or evaluation violation")
    return dict(protocol="gate3-independent-gate1a-v1", arm=arm, chain_id=cid, chain_index=ctx["chain_index"][cid],
        sequence=chain["sequence"], category=g1.category(cid, ctx["natural"], ctx["directed"], chain),
        worker_exit=proc.returncode, subtasks=subtasks, true_completed_prefix_at_handoff=prefix,
        env_steps=steps, rollout_seconds=time.perf_counter()-started, boot_reset_seconds=boot,
        worker_timing=timing, snapshots_verified=0, attribution=attribute_chain(subtasks),
        oracle_online_reads=online_reads(), render_all=render_all, sealed=True,
        decision_contract=dict(oracle_used_for_decision=False, deferred_worker=True, model_reset_each_subtask=True))
