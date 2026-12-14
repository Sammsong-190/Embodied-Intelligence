#!/usr/bin/env python3
"""Pure-CPU spatial RGB backfill for frozen Train-Calib chains 0..79 ONLY.

Never reads chains 80..99 or 100..199. Never touches GPU 2 or hold_gpu2.
Replays exact saved float32[7] command bit-patterns in independent Mesa OS
subprocesses (cid=0, passthrough, LP_NUM_THREADS=4), verifying robot_obs,
oracle_steps, and probe RGB hashes bit-for-bit at every boundary.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
FLOWER_ROOT = Path("/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
OUT_DIR = ROOT / "outputs" / "calib_100" / "spatial_rgb_80"
CHAINS_OUT = OUT_DIR / "chains"
PRECHECK_PATH = OUT_DIR / "precheck.json"
SUMMARY_PATH = OUT_DIR / "backfill_summary.json"
ORDER_HASH = "09baa9643028b06687c396cde3f65d9dc70ee5ecffd7e80aa9d0a12039b2cab5"
BACKFILL_VERSION = "spatial-rgb-80-v1"
N_BACKFILL = 80
LP_DEFAULT = "4"
MAX_WORKERS = 8


def _dumps(payload) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_complete_backfill(chain_id: str) -> bool:
    path = CHAINS_OUT / f"{chain_id}.json"
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("chain_id") != chain_id or data.get("backfill_version") != BACKFILL_VERSION:
            return False
        if not data.get("verified") or not data.get("rows"):
            return False
        return True
    except Exception:
        return False


def _open_mesa(lp_threads: str):
    from pilot_mesa_concurrency_2 import _assert_boot
    from skill_handoff_3d.worker_session import WorkerSession

    session = WorkerSession(
        "mesa_surfaceless_egl",
        extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": str(lp_threads)},
        exclusive=False,
    )
    _assert_boot(session.boot, str(lp_threads))
    return session


def _close_mesa(session) -> None:
    from pilot_mesa_concurrency_2 import _shutdown

    _shutdown(session)


def _pack_spatial_row(
    row_id: str,
    subtask_idx: int,
    t: int,
    source: str,
    st: np.ndarray,
    s0: np.ndarray,
    sp: np.ndarray | None,
    gt: np.ndarray,
    g0: np.ndarray,
    gp: np.ndarray | None,
    has_prev: bool,
    rgb_sha: dict,
    robot_sha: str,
    provenance: str,
) -> dict:
    from skill_handoff_3d.completion_features import pack_array
    from skill_handoff_3d.spatial_rgb_features import SPATIAL_FEATURE_VERSION, grid_sha256

    return {
        "id": row_id,
        "subtask_idx": int(subtask_idx),
        "t": int(t),
        "source": source,
        "spatial_feature_version": SPATIAL_FEATURE_VERSION,
        "has_prev_boundary_delta": bool(has_prev),
        "static_grid_t": pack_array(st, np.float32),
        "static_grid_0": pack_array(s0, np.float32),
        "static_grid_prev": None if (not has_prev or sp is None) else pack_array(sp, np.float32),
        "gripper_grid_t": pack_array(gt, np.float32),
        "gripper_grid_0": pack_array(g0, np.float32),
        "gripper_grid_prev": None if (not has_prev or gp is None) else pack_array(gp, np.float32),
        "static_grid_t_sha256": grid_sha256(st),
        "gripper_grid_t_sha256": grid_sha256(gt),
        "rgb_static_sha256": str(rgb_sha["rgb_static"]),
        "rgb_gripper_sha256": str(rgb_sha["rgb_gripper"]),
        "robot_obs_sha256": str(robot_sha),
        "rgb_provenance": provenance,
    }


def replay_chain_spatial(chain_entry: dict, lp_threads: str = LP_DEFAULT) -> dict:
    from collect_train_calib_100 import chain_dir, read_complete
    from skill_handoff_3d.completion_features import unpack_array
    from skill_handoff_3d.spatial_rgb_features import compute_gripper_grid, compute_static_grid
    from smoke_flower_calvin import _official_state

    chain_id = chain_entry["chain_id"]
    cdir = chain_dir(chain_id)
    if read_complete(cdir, chain_id) is None:
        raise RuntimeError(f"source chain {chain_id} is not complete")

    main = json.loads((cdir / "main.json").read_text(encoding="utf-8"))
    features = json.loads((cdir / "features.json").read_text(encoding="utf-8"))
    labels = json.loads((cdir / "labels.json").read_text(encoding="utf-8"))
    feat_by_id = {r["id"]: r for r in features["rows"]}
    label_by_id = {r["id"]: r for r in labels["rows"]}

    robot_b64, scene_b64, _ = _official_state(chain_entry)
    rows_out = {}
    probe_rgb_verified = 0
    main_t_b1_rgb_verified = 0
    worker_cids = []

    # 1. Replay main chain in one fresh Mesa subprocess (plus last_task_probe in-process if present)
    prefix_groups = []
    subtask_anchors = {}
    session = _open_mesa(lp_threads)
    try:
        worker_cids.append(int(session.boot.get("cid", -1)))
        session.reset(robot_b64, scene_b64)
        for st_info in main["subtasks"]:
            sidx = int(st_info["index"])
            name = st_info["name"]
            lang = st_info["lang"]
            cmds = st_info["commands"]
            kind = st_info["second_boundary"]

            session.begin_task(name, lang)
            raw0 = session.observe(True)
            s0 = compute_static_grid(raw0["rgb"]["rgb_static"])
            g0 = compute_gripper_grid(raw0["rgb"]["rgb_gripper"])
            robot0_sha = raw0["public_obs"]["robot_obs_sha256"]

            prev_s = None
            prev_g = None
            last_s = None
            last_g = None
            group_cmds = []
            for start in range(0, len(cmds), 10):
                block = cmds[start : start + 10]
                if len(block) != 10:
                    raise RuntimeError(f"non-10 chunk in {chain_id} subtask {sidx}")
                oracle_steps = []
                last = None
                for bits in block:
                    last = session.step_bits(bits, include_images=True, timeout=300)
                    oracle_steps.append(bool(last["oracle"]))
                    group_cmds.append([int(x) for x in bits])
                step_t = start + 10
                row_id = f"{sidx}:{step_t}:main"
                orig_f = feat_by_id[row_id]
                orig_l = label_by_id[row_id]
                if last["public_obs"]["robot_obs_sha256"] != orig_f["robot_obs"]["sha256"]:
                    raise RuntimeError(f"robot_obs mismatch at {chain_id} {row_id}")
                if robot0_sha != orig_f["robot_obs_0"]["sha256"]:
                    raise RuntimeError(f"robot_obs_0 mismatch at {chain_id} {row_id}")
                if oracle_steps != list(orig_l["oracle_steps"]):
                    raise RuntimeError(f"oracle_steps mismatch at {chain_id} {row_id}")

                st_grid = compute_static_grid(last["rgb"]["rgb_static"])
                gt_grid = compute_gripper_grid(last["rgb"]["rgb_gripper"])
                has_prev = bool(orig_f["has_prev_boundary_delta"])
                prov = "replayed_main"

                # Cross-check RGB hash against probe_k.json if this is t_b1 of an external probe
                if kind == "probe" and st_info["t_b1"] is not None and step_t == int(st_info["t_b1"]):
                    pjson = json.loads((cdir / f"probe_{sidx}.json").read_text(encoding="utf-8"))
                    checks = pjson["checks"]
                    if last["rgb_sha256"]["rgb_static"] != checks["rgb_static_sha256"]:
                        raise RuntimeError(f"main t_b1 rgb_static mismatch vs probe_{sidx}")
                    if last["rgb_sha256"]["rgb_gripper"] != checks["rgb_gripper_sha256"]:
                        raise RuntimeError(f"main t_b1 rgb_gripper mismatch vs probe_{sidx}")
                    prov = "replayed_main_t_b1_verified_against_probe"
                    main_t_b1_rgb_verified += 1

                rows_out[row_id] = _pack_spatial_row(
                    row_id, sidx, step_t, "main",
                    st_grid, s0, prev_s, gt_grid, g0, prev_g,
                    has_prev, last["rgb_sha256"], last["public_obs"]["robot_obs_sha256"], prov,
                )
                prev_s, prev_g = st_grid, gt_grid
                last_s, last_g = st_grid, gt_grid

            prefix_groups.append({"name": name, "lang": lang, "commands": list(group_cmds)})
            subtask_anchors[sidx] = {
                "s0": s0,
                "g0": g0,
                "s_b1": last_s,
                "g_b1": last_g,
                "prefix_snapshot": [dict(g) for g in prefix_groups],
            }

            if kind == "last_task_probe":
                pjson = json.loads((cdir / f"probe_{sidx}.json").read_text(encoding="utf-8"))
                probe_actions = unpack_array(pjson["feature"]["actions"])
                probe_bits = np.ascontiguousarray(probe_actions, dtype=np.float32).view(np.uint32).tolist()
                oracle_steps = []
                last_p = None
                for bits in probe_bits:
                    last_p = session.step_bits(bits, include_images=True, timeout=300)
                    oracle_steps.append(bool(last_p["oracle"]))
                prow_id = pjson["feature"]["id"]
                orig_pf = feat_by_id[prow_id]
                orig_pl = label_by_id[prow_id]
                if last_p["public_obs"]["robot_obs_sha256"] != orig_pf["robot_obs"]["sha256"]:
                    raise RuntimeError(f"last_task_probe robot_obs mismatch at {chain_id} {prow_id}")
                if oracle_steps != list(orig_pl["oracle_steps"]):
                    raise RuntimeError(f"last_task_probe oracle_steps mismatch at {chain_id} {prow_id}")
                sp_grid = compute_static_grid(last_p["rgb"]["rgb_static"])
                gp_grid = compute_gripper_grid(last_p["rgb"]["rgb_gripper"])
                rows_out[prow_id] = _pack_spatial_row(
                    prow_id, sidx, int(pjson["t_b2"]), "probe",
                    sp_grid, s0, last_s, gp_grid, g0, last_g,
                    True, last_p["rgb_sha256"], last_p["public_obs"]["robot_obs_sha256"], "replayed_last_task_probe",
                )
        _close_mesa(session)
        session = None
    finally:
        if session is not None:
            session.close()

    # 2. Replay each external probe in its own fresh Mesa subprocess
    for st_info in main["subtasks"]:
        if st_info["second_boundary"] != "probe":
            continue
        sidx = int(st_info["index"])
        pjson = json.loads((cdir / f"probe_{sidx}.json").read_text(encoding="utf-8"))
        checks = pjson["checks"]
        anchor = subtask_anchors[sidx]
        probe_actions = unpack_array(pjson["feature"]["actions"])
        probe_bits = np.ascontiguousarray(probe_actions, dtype=np.float32).view(np.uint32).tolist()

        psess = _open_mesa(lp_threads)
        try:
            worker_cids.append(int(psess.boot.get("cid", -1)))
            psess.reset(robot_b64, scene_b64)
            last = None
            for grp in anchor["prefix_snapshot"]:
                psess.begin_task(grp["name"], grp["lang"])
                for bits in grp["commands"]:
                    last = psess.step_bits(bits, include_images=True, timeout=300)
            if last["public_obs"]["robot_obs_sha256"] != checks["robot_obs_sha256"]:
                raise RuntimeError(f"probe_{sidx} prefix robot_obs mismatch")
            if last["privileged"]["scene_obs_sha256"] != checks["scene_obs_sha256"]:
                raise RuntimeError(f"probe_{sidx} prefix scene_obs mismatch")
            if last["rgb_sha256"]["rgb_static"] != checks["rgb_static_sha256"]:
                raise RuntimeError(f"probe_{sidx} prefix rgb_static mismatch")
            if last["rgb_sha256"]["rgb_gripper"] != checks["rgb_gripper_sha256"]:
                raise RuntimeError(f"probe_{sidx} prefix rgb_gripper mismatch")
            probe_rgb_verified += 1

            oracle_steps = []
            last_p = None
            for bits in probe_bits:
                last_p = psess.step_bits(bits, include_images=True, timeout=300)
                oracle_steps.append(bool(last_p["oracle"]))
            prow_id = pjson["feature"]["id"]
            orig_pf = feat_by_id[prow_id]
            orig_pl = label_by_id[prow_id]
            if last_p["public_obs"]["robot_obs_sha256"] != orig_pf["robot_obs"]["sha256"]:
                raise RuntimeError(f"probe_{sidx} endpoint robot_obs mismatch")
            if oracle_steps != list(orig_pl["oracle_steps"]):
                raise RuntimeError(f"probe_{sidx} endpoint oracle_steps mismatch")
            sp_grid = compute_static_grid(last_p["rgb"]["rgb_static"])
            gp_grid = compute_gripper_grid(last_p["rgb"]["rgb_gripper"])
            rows_out[prow_id] = _pack_spatial_row(
                prow_id, sidx, int(pjson["t_b2"]), "probe",
                sp_grid, anchor["s0"], anchor["s_b1"], gp_grid, anchor["g0"], anchor["g_b1"],
                True, last_p["rgb_sha256"], last_p["public_obs"]["robot_obs_sha256"], "verified_probe_replay",
            )
            _close_mesa(psess)
            psess = None
        finally:
            if psess is not None:
                psess.close()

    expected_ids = [r["id"] for r in features["rows"]]
    if sorted(rows_out.keys()) != sorted(expected_ids):
        raise RuntimeError(f"row id mismatch for {chain_id}")
    ordered_rows = [rows_out[rid] for rid in expected_ids]
    return {
        "chain_id": chain_id,
        "chain_index": int(chain_entry["chain_index"]),
        "backfill_version": BACKFILL_VERSION,
        "lp_num_threads": str(lp_threads),
        "worker_cids": worker_cids,
        "all_cid_zero": all(c == 0 for c in worker_cids),
        "n_rows": len(ordered_rows),
        "probe_rgb_verified": probe_rgb_verified,
        "main_t_b1_rgb_verified": main_t_b1_rgb_verified,
        "verified": True,
        "rows": ordered_rows,
    }


def _load_first_80():
    from collect_train_calib_100 import calib_ids
    from pilot_mesa_concurrency_2 import TRAIN_MANIFEST

    sel, ids_100 = calib_ids()
    if sel["ordered_ids_sha256"] != ORDER_HASH:
        raise RuntimeError("order hash mismatch")
    ids_80 = ids_100[:N_BACKFILL]
    train = json.loads(TRAIN_MANIFEST.read_text(encoding="utf-8"))
    by_id = {c["chain_id"]: c for c in train["chains"]}
    entries = []
    for idx, cid in enumerate(ids_80):
        c = dict(by_id[cid])
        c["chain_index"] = idx
        entries.append(c)
    return entries


def run_precheck() -> int:
    from smoke_flower_calvin import _holder_pids

    before = list(_holder_pids())
    entries = _load_first_80()
    chain0 = entries[0]
    t0 = time.perf_counter()
    res4 = replay_chain_spatial(chain0, lp_threads="4")
    t4 = time.perf_counter() - t0
    t1 = time.perf_counter()
    res8 = replay_chain_spatial(chain0, lp_threads="8")
    t8 = time.perf_counter() - t1

    mismatches = []
    for r4, r8 in zip(res4["rows"], res8["rows"]):
        for key in ("id", "rgb_static_sha256", "rgb_gripper_sha256", "static_grid_t_sha256", "gripper_grid_t_sha256", "robot_obs_sha256"):
            if r4[key] != r8[key]:
                mismatches.append((r4["id"], key))
    after = list(_holder_pids())
    passed = (len(mismatches) == 0) and (before == after) and res4["all_cid_zero"] and res8["all_cid_zero"]
    report = {
        "passed": passed,
        "chain0_id": chain0["chain_id"],
        "n_rows": res4["n_rows"],
        "probe_rgb_verified": res4["probe_rgb_verified"],
        "main_t_b1_rgb_verified": res4["main_t_b1_rgb_verified"],
        "lp4_vs_lp8_mismatches": mismatches,
        "lp4_seconds": round(t4, 2),
        "lp8_seconds": round(t8, 2),
        "holders_before": before,
        "holders_after": after,
        "holder_unchanged": before == after,
    }
    _atomic_write(PRECHECK_PATH, _dumps(report))
    print(json.dumps(report, indent=2), flush=True)
    return 0 if passed else 1


def run_backfill() -> int:
    from smoke_flower_calvin import _holder_pids

    before = list(_holder_pids())
    entries = _load_first_80()
    pending = [e for e in entries if not _verify_complete_backfill(e["chain_id"])]
    print(f"spatial_backfill_80 start pending={len(pending)} done={N_BACKFILL - len(pending)} workers={MAX_WORKERS} lp={LP_DEFAULT}", flush=True)
    t0 = time.perf_counter()
    done_count = N_BACKFILL - len(pending)
    errors = []
    lock = threading.Lock()

    def _work(entry):
        res = replay_chain_spatial(entry, lp_threads=LP_DEFAULT)
        _atomic_write(CHAINS_OUT / f"{entry['chain_id']}.json", _dumps(res))
        return entry["chain_index"], entry["chain_id"], res["n_rows"], res["probe_rgb_verified"]

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_work, e): e for e in pending}
        for fut in as_completed(futs):
            e = futs[fut]
            try:
                idx, cid, nrows, pver = fut.result()
                with lock:
                    done_count += 1
                    elapsed = time.perf_counter() - t0
                    print(f"backfill_done {done_count:2d}/{N_BACKFILL} idx={idx:2d} {cid[:12]} rows={nrows} probes_verified={pver} elapsed={elapsed:.1f}s", flush=True)
            except Exception:
                err = f"idx={e['chain_index']} {e['chain_id']}:\n" + traceback.format_exc()
                errors.append(err)
                print(err, flush=True)

    after = list(_holder_pids())
    complete = [e["chain_id"] for e in entries if _verify_complete_backfill(e["chain_id"])]
    total_rows = 0
    total_probe_ver = 0
    for cid in complete:
        d = json.loads((CHAINS_OUT / f"{cid}.json").read_text(encoding="utf-8"))
        total_rows += int(d["n_rows"])
        total_probe_ver += int(d["probe_rgb_verified"])

    summary = {
        "passed": (len(complete) == N_BACKFILL) and (not errors) and (before == after),
        "backfill_version": BACKFILL_VERSION,
        "n_requested": N_BACKFILL,
        "n_complete": len(complete),
        "total_rows": total_rows,
        "total_probe_rgb_verified": total_probe_ver,
        "max_workers": MAX_WORKERS,
        "lp_num_threads": LP_DEFAULT,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "holders_before": before,
        "holders_after": after,
        "holder_unchanged": before == after,
        "errors": errors,
        "chains_80_99_touched": False,
    }
    _atomic_write(SUMMARY_PATH, _dumps(summary))
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["passed"] else 1


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(FLOWER_ROOT))
    if len(sys.argv) != 2 or sys.argv[1] not in ("--precheck", "--run"):
        raise SystemExit("pass --precheck or --run")
    if sys.argv[1] == "--precheck":
        return run_precheck()
    return run_backfill()


if __name__ == "__main__":
    raise SystemExit(main())
