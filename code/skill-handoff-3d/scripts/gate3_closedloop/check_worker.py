"""CPU integration: replay the first archived subtask of the two fixed smoke chains.

Exercises the exact child RPC, renderer, deferred evaluation and shutdown.
Does not construct FLOWER, rank arms, or substitute for the GPU alignment gate.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]


def check_worker():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("worker integration must run on CPU")
    from gate3_closedloop.isolation import load_fold_plan, smoke_ids
    from gate3_closedloop.oracle_guard import eval_only_oracle_context
    from gate3_closedloop.runtime import GuardedSession, LP
    from skill_handoff_3d import worker_session
    from skill_handoff_3d.env_action import command_from_bits
    from smoke_flower_calvin import _official_state
    from pilot_mesa_concurrency_2 import _assert_boot
    from gate1a_287 import load_sets, load_sealed_chain, CHAINS
    _, train, _, _, _ = load_sets()
    worker_session.WORKER = Path(__file__).with_name("deferred_worker.py").resolve()
    results = []
    for cid in smoke_ids(load_fold_plan()):
        sealed = load_sealed_chain(CHAINS / (cid + ".json"), cid)
        sub = sealed["subtasks"][0]
        initial = _official_state(train[cid])
        t = time.perf_counter()
        raw = worker_session.WorkerSession("mesa_surfaceless_egl", exclusive=False,
            extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP})
        proc = raw.proc
        try:
            sess = GuardedSession(raw)
            _assert_boot(sess.boot, LP)
            sess.reset(*initial[:2])
            boot_s = time.perf_counter() - t
            sess.begin_task(sub["name"], sub["lang"])
            if sess.observe(True)["public_obs"]["lang_text"] != sub["lang"]:
                raise RuntimeError("language")
            tic = time.perf_counter()
            for block in sub["blocks"]:
                for j, bits in enumerate(block["command_bits"]):
                    frame = sess.step(command_from_bits(bits), image=j == 9)
                    if frame["command"]["bits"] != bits:
                        raise RuntimeError("changed command")
                for view in ("rgb_static", "rgb_gripper"):
                    if frame["rgb_sha256"][view] != block[view + "_sha256"]:
                        raise RuntimeError(f"RGB mismatch {cid} {view} at {block['t_phys']}")
            elapsed = time.perf_counter() - tic
            with eval_only_oracle_context():
                truth = sess.finish_subtask(sub["t_phys"], "handoff" if sub["handoff"] else "timeout")
                if truth != [v for b in sub["blocks"] for v in b["oracle_steps"]]:
                    raise RuntimeError("deferred evaluation disagrees with archived steps")
        finally:
            raw.close()
            if proc is None or proc.returncode != 0:
                raise RuntimeError(f"CPU worker failed to close: {raw.stderr_tail()}")
        results.append(dict(chain_id=cid, subtask=0, steps=len(truth), blocks=len(sub["blocks"]),
                            boot_s=boot_s, ipc_and_steps_s=elapsed, worker_timing=sess.timing,
                            exit=proc.returncode, rgb_match=True, oracle_match=True))
    return dict(passed=True, cpu_only=True, results=results)


if __name__ == "__main__":
    print(json.dumps(check_worker(), sort_keys=True))
