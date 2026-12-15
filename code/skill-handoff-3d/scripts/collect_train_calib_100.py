#!/usr/bin/env python3
"""Collect 100 Train-Calib chains at 4x4 and leave Gate 1 unstarted.

The main chain and each t_b2 probe share one 4-slot pool. A main chain enqueues
its probe and keeps moving; it does not wait for that probe while it holds a
Mesa worker. A chain directory is marked complete only after every required
piece has been fsynced.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import traceback

import numpy as np
from collections import deque
from contextlib import contextmanager
from pathlib import Path

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
FLOWER_ROOT = Path("/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
OUT_DIR = ROOT / "outputs" / "calib_100"
CHAINS = OUT_DIR / "chains"
PRECHECK_PATH = OUT_DIR / "cpu_precheck.json"
SUMMARY_PATH = OUT_DIR / "collection_summary.json"
EQUIV_PATH = OUT_DIR / "encode_equivalence.json"
ORDER_HASH = "09baa9643028b06687c396cde3f65d9dc70ee5ecffd7e80aa9d0a12039b2cab5"
PROTOCOL_VERSION = "train-calib-4x4-v1"
START_INDEX = 0
N_CHAINS = 100
EP_LEN = 360
MAX_WORKERS = 4
LP = "4"
MESA_LOCK = threading.Lock()
MESA_OPEN = 0
SEALED_COLLECTION = False


def use_spatial_extension():
    """Select the independent extension before starting any workers."""
    global START_INDEX, OUT_DIR, CHAINS, PRECHECK_PATH, SUMMARY_PATH, EQUIV_PATH, PROTOCOL_VERSION
    START_INDEX = 100
    OUT_DIR = ROOT / "outputs" / "calib_100_199"
    CHAINS = OUT_DIR / "chains"
    PRECHECK_PATH = OUT_DIR / "cpu_precheck.json"
    SUMMARY_PATH = OUT_DIR / "collection_summary.json"
    EQUIV_PATH = OUT_DIR / "encode_equivalence.json"
    PROTOCOL_VERSION = "train-calib-100-199-spatial-v1"


def configure_collection(start_index: int, n_chains: int, out_dir: Path, protocol_version: str) -> None:
    """Explicit new batches only. Historical defaults remain available unchanged."""
    global START_INDEX, N_CHAINS, OUT_DIR, CHAINS, PRECHECK_PATH, SUMMARY_PATH, EQUIV_PATH, PROTOCOL_VERSION, SEALED_COLLECTION
    from skill_handoff_3d.spatial_split_protocol import load_expanded_split_protocol
    protocol, _ = load_expanded_split_protocol()
    out_dir = out_dir.resolve()
    matching = [role for role, cfg in protocol["collection"].items() if
                (start_index, n_chains, out_dir, protocol_version) ==
                (cfg["start_index"], cfg["n_chains"], (ROOT / cfg["out_dir"]).resolve(), cfg["protocol_version"])]
    if len(matching) != 1:
        raise RuntimeError("collection range/directory/version must match expanded protocol exactly")
    START_INDEX, N_CHAINS, OUT_DIR = start_index, n_chains, out_dir
    PROTOCOL_VERSION = protocol_version
    SEALED_COLLECTION = matching[0] == "acceptance"
    CHAINS, PRECHECK_PATH = OUT_DIR / "chains", OUT_DIR / "cpu_precheck.json"
    SUMMARY_PATH, EQUIV_PATH = OUT_DIR / "collection_summary.json", OUT_DIR / "encode_equivalence.json"


def _dumps(payload) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def chain_dir(chain_id: str) -> Path:
    if len(chain_id) != 64 or any(character not in "0123456789abcdef" for character in chain_id):
        raise RuntimeError(f"refusing to touch a non-id path: {chain_id!r}")
    return CHAINS / chain_id


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def required_names(main: dict) -> list:
    names = ["main.json", "features.json", "labels.json"]
    for subtask in main["subtasks"]:
        kind = subtask["second_boundary"]
        index = int(subtask["index"])
        if kind in ("probe", "last_task_probe"):
            names.append(f"probe_{index}.json")
        elif kind in ("timeout", "truncated_360"):
            names.append(f"marker_{index}.json")
        else:
            raise RuntimeError(f"unknown second boundary {kind}")
    return names


def write_complete(directory: Path, chain_id: str, files: dict, engineering: dict | None = None) -> dict:
    """Fsync every payload, then the completion marker. The marker is last."""
    directory.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, payload in files.items():
        text = payload if isinstance(payload, str) else _dumps(payload)
        _atomic_write(directory / name, text)
        written[name] = _sha_text(text)
    _fsync_dir(directory)
    marker = {
        "chain_id": chain_id,
        "protocol_version": PROTOCOL_VERSION,
        "complete": True,
        "files": written,
    }
    if engineering is not None:
        marker["engineering"] = engineering
    _atomic_write(directory / "COMPLETE", _dumps(marker))
    _fsync_dir(directory)
    return marker


def read_complete(directory: Path, chain_id: str):
    marker_path = directory / "COMPLETE"
    if not marker_path.is_file():
        return None
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("chain_id") != chain_id or marker.get("protocol_version") != PROTOCOL_VERSION:
            return None
        if marker.get("complete") is not True:
            return None
        files = marker.get("files") or {}
        if SEALED_COLLECTION:
            # Collection/resume checks hashes only. No label or task payload is parsed.
            required = {"main.json", "features.json", "labels.json"}
            if not required.issubset(files) or not marker.get("engineering", {}).get("passed"):
                return None
            for name, digest in files.items():
                if Path(name).name != name or not (directory / name).is_file() or _file_sha(directory / name) != digest:
                    return None
            return marker
        main = json.loads((directory / "main.json").read_text(encoding="utf-8"))
        expected = required_names(main)
        if sorted(files) != sorted(expected):
            return None
        for name, digest in files.items():
            path = directory / name
            if not path.is_file() or _file_sha(path) != digest:
                return None
        features = json.loads((directory / "features.json").read_text(encoding="utf-8"))
        labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
        feature_ids = [row["id"] for row in features["rows"]]
        label_ids = [row["id"] for row in labels["rows"]]
        if feature_ids != label_ids or not feature_ids:
            return None
        privileged = ("oracle", "scene_obs", "events", "physics", "contacts", "y", "oracle_steps")
        for row in features["rows"]:
            if any(key in row for key in privileged):
                return None
        return marker
    except (OSError, json.JSONDecodeError, KeyError, RuntimeError):
        return None


def chains_to_collect(chain_ids) -> list:
    pending = []
    for chain_id in chain_ids:
        directory = chain_dir(chain_id)
        if read_complete(directory, chain_id) is not None:
            continue
        if directory.exists():
            shutil.rmtree(directory)
        pending.append(chain_id)
    return pending


class DynamicJobPool:
    """Four slots pull the next job. A running job may enqueue another and return."""

    def __init__(self, max_workers: int):
        if int(max_workers) < 1:
            raise RuntimeError("max_workers must be positive")
        self.max_workers = int(max_workers)
        self._cv = threading.Condition()
        self._pending = deque()
        self._inflight = 0
        self._active = 0
        self.max_active = 0
        self._stop = False
        self.errors = []

    def submit(self, job) -> None:
        with self._cv:
            if self._stop:
                raise RuntimeError("pool is closed")
            if START_INDEX and job["kind"] == "probe":
                self._pending.appendleft(job)
            else:
                self._pending.append(job)
            self._cv.notify()

    def _claim(self):
        with self._cv:
            while not self._pending and not self._stop:
                self._cv.wait()
            if not self._pending:
                return None
            self._inflight += 1
            self._active += 1
            self.max_active = max(self.max_active, self._active)
            if self._active > self.max_workers:
                raise RuntimeError(f"active jobs {self._active} exceed {self.max_workers}")
            return self._pending.popleft()

    def _release(self) -> None:
        with self._cv:
            self._active -= 1
            self._inflight -= 1
            if self._inflight == 0 and not self._pending:
                self._stop = True
                self._cv.notify_all()

    def _worker(self, slot_id: int, run_job) -> None:
        while True:
            job = self._claim()
            if job is None:
                return
            try:
                run_job(slot_id, job, self.submit)
            except Exception:
                self.errors.append(traceback.format_exc())
                print(self.errors[-1], flush=True)
            finally:
                self._release()

    def run(self, jobs, run_job, timeout=None) -> None:
        for job in jobs:
            self.submit(job)
        if not jobs:
            with self._cv:
                self._stop = True
                self._cv.notify_all()
        threads = [
            threading.Thread(target=self._worker, args=(slot_id, run_job), name=f"calib-pool-{slot_id}")
            for slot_id in range(self.max_workers)
        ]
        for thread in threads:
            thread.start()
        deadline = None if timeout is None else time.perf_counter() + float(timeout)
        for thread in threads:
            remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
            thread.join(remaining)
            if thread.is_alive():
                raise RuntimeError("dynamic pool timed out before every slot exited")
        if self.max_active > self.max_workers:
            raise RuntimeError(f"pool exceeded its slot cap: {self.max_active}")


def _mock_pool() -> dict:
    starts = []
    finishes = []
    guard = threading.Lock()
    active = {"n": 0, "max": 0}

    def run_job(slot_id, job, submit):
        with guard:
            active["n"] += 1
            active["max"] = max(active["max"], active["n"])
            starts.append((job["kind"], job["id"], time.perf_counter()))
        try:
            if job["kind"] == "main":
                time.sleep(0.08)
                submit({"kind": "probe", "id": job["id"]})
                time.sleep(0.02)
            else:
                time.sleep(0.05)
        finally:
            with guard:
                active["n"] -= 1
                finishes.append((job["kind"], job["id"], time.perf_counter()))

    pool = DynamicJobPool(MAX_WORKERS)
    jobs = [{"kind": "main", "id": index} for index in range(4)]
    pool.run(jobs, run_job, timeout=3.0)
    if pool.errors:
        raise RuntimeError(f"mock pool raised: {pool.errors}")
    if active["max"] > MAX_WORKERS:
        raise RuntimeError(f"mock pool overlapped {active['max']} jobs")
    main_finish = {item[1]: item[2] for item in finishes if item[0] == "main"}
    probe_start = {item[1]: item[2] for item in starts if item[0] == "probe"}
    if len(main_finish) != 4 or len(probe_start) != 4:
        raise RuntimeError(f"mock pool dropped a job: {finishes}")
    for index in range(4):
        duration = main_finish[index] - next(item[2] for item in starts if item[0] == "main" and item[1] == index)
        if duration > 0.25:
            raise RuntimeError("a main chain waited for its probe")
    return {"max_active": active["max"], "mains": 4, "probes": 4, "passed": True}


def _mock_resume(root: Path) -> dict:
    global CHAINS, SEALED_COLLECTION
    original, original_sealed = CHAINS, SEALED_COLLECTION
    SEALED_COLLECTION = False
    CHAINS = root / "chains"
    try:
        done = "a" * 64
        partial = "b" * 64
        main = {
            "chain_id": done,
            "protocol_version": PROTOCOL_VERSION,
            "subtasks": [{"index": 0, "second_boundary": "timeout"}],
        }
        features = {
            "chain_id": done,
            "protocol_version": PROTOCOL_VERSION,
            "rows": [{"id": "0:360:main", "feat": "public"}],
        }
        labels = {
            "chain_id": done,
            "protocol_version": PROTOCOL_VERSION,
            "rows": [{"id": "0:360:main", "y": 0}],
        }
        marker = {
            "chain_id": done,
            "protocol_version": PROTOCOL_VERSION,
            "subtask_idx": 0,
            "kind": "timeout",
        }
        write_complete(
            chain_dir(done),
            done,
            {
                "main.json": main,
                "features.json": features,
                "labels.json": labels,
                "marker_0.json": marker,
            },
        )
        chain_dir(partial).mkdir(parents=True)
        _atomic_write(chain_dir(partial) / "main.json", _dumps({"chain_id": partial, "partial": True}))
        pending = chains_to_collect([done, partial])
        if pending != [partial]:
            raise RuntimeError(f"resume did not keep the complete chain: {pending}")
        if chain_dir(partial).exists():
            raise RuntimeError("incomplete chain directory was left in place")
        text = (chain_dir(done) / "main.json").read_text(encoding="utf-8")
        _atomic_write(chain_dir(done) / "main.json", text.replace("timeout", "mutated"))
        pending = chains_to_collect([done])
        if pending != [done]:
            raise RuntimeError("a mutated complete chain was not recollected")
        if chain_dir(done).exists():
            raise RuntimeError("mutated chain directory was left in place")
    finally:
        CHAINS, SEALED_COLLECTION = original, original_sealed
    return {"passed": True}


def _stub_equivalence() -> dict:
    import torch
    from skill_handoff_3d.flower_split import assert_split_matches_forward, observation_batch

    class _Stub:
        act_window_size = 10
        action_dim = 7

        def eval(self):
            return self

        def encode_observations(self, batch):
            image = batch["rgb_obs"]["rgb_static"]
            value = image.detach().float().sum() + float(len(batch["lang_text"][0]))
            hidden = torch.ones(1, 5, 4) * value
            return {"features": hidden, "attention_mask": torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]])}

        def sample_actions(self, noise, cond, inference=True):
            return noise + cond["features"].sum()

        def forward(self, obs, goal):
            features = self.encode_observations(observation_batch(obs, goal))
            noise = torch.randn(
                len(features["features"]),
                self.act_window_size,
                self.action_dim,
                device=features["features"].device,
            )
            return self.sample_actions(noise, features, inference=True)

    obs = {"rgb_obs": {"rgb_static": torch.ones(1, 1, 3, 8, 8), "rgb_gripper": torch.zeros(1, 1, 3, 8, 8)}}
    return assert_split_matches_forward(_Stub(), obs, {"lang_text": "lift the red block"}, torch_seed=0)


def _real_equivalence(model, device: str) -> dict:
    import torch
    from skill_handoff_3d.flower_split import assert_split_matches_forward

    generator = torch.Generator(device="cpu")
    generator.manual_seed(0)
    obs = {
        "rgb_obs": {
            "rgb_static": torch.rand(1, 1, 3, 224, 224, generator=generator).to(device),
            "rgb_gripper": torch.rand(1, 1, 3, 224, 224, generator=generator).to(device),
        }
    }
    goal = {"lang_text": "lift the red block"}
    model.eval()
    return assert_split_matches_forward(model, obs, goal, torch_seed=0)


def _invariance_fixture() -> dict:
    from skill_handoff_3d.completion_features import pack_array, privileged_invariance, public_feature_vector

    feat = pack_array([0.25, -0.5, 1.0], np.float32)
    feat0 = pack_array([0.0, 0.0, 0.5], np.float32)
    robot = pack_array([0.1, -0.2, 0.3], np.float64)
    robot0 = pack_array([0.0, 0.0, 0.0], np.float64)
    actions = pack_array([[0.1, 0, 0, 0, 0, 0, 1]] * 10, np.float32)
    first = {
        "feat": feat,
        "feat0": feat0,
        "feat_prev": None,
        "has_prev_boundary_delta": False,
        "robot_obs": robot,
        "robot_obs_0": robot0,
        "actions": actions,
        "t": 10,
        "lang_text": "lift the red block",
    }
    second = dict(first)
    second["t"] = 20
    second["has_prev_boundary_delta"] = True
    second["feat_prev"] = feat
    vector = public_feature_vector(first)
    if int(vector.shape[0]) != 3 + 3 + 1 + 3 + 3 + 3 + 7 + 7 + 7 + 5 + 2:
        raise RuntimeError(f"feature width drifted: {vector.shape}")
    if float(vector[6]) != 0.0 or not np.all(vector[7:10] == 0.0):
        raise RuntimeError("the first boundary stored a non-zero previous-boundary delta")
    mean = np.zeros(vector.shape[0], dtype=np.float64)
    scale = np.ones(vector.shape[0], dtype=np.float64)
    coef = np.linspace(-0.5, 0.5, vector.shape[0])
    report = privileged_invariance([first, second], mean, scale, coef, 0.125)
    if not report["passed"] or report["max_abs_diff"] != 0.0:
        raise RuntimeError(f"privileged columns changed the detector: {report}")
    return report


def calib_ids():
    from pilot_mesa_concurrency_2 import train_calib_selection

    selection = train_calib_selection()
    if selection["ordered_ids_sha256"] != ORDER_HASH:
        raise RuntimeError(f"Train-Calib order hash is {selection['ordered_ids_sha256']}")
    ids = list(selection["chain_ids"][START_INDEX:START_INDEX + N_CHAINS])
    if len(ids) != N_CHAINS:
        raise RuntimeError(f"Train-Calib prefix has {len(ids)} chains")
    prefixes = ("64650e773c03", "681ea6dd99e9", "93326b67cae9", "ab474278e4c8")
    for chain_id, prefix in zip(selection["chain_ids"], prefixes):
        if not chain_id.startswith(prefix):
            raise RuntimeError(f"{chain_id} does not start with {prefix}")
    return selection, ids


def run_cpu_precheck() -> int:
    import subprocess

    import numpy as np
    from skill_handoff_3d.completion_features import self_check_metrics
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from smoke_flower_calvin import _holder_pids
    from transformers import AutoModelForCausalLM, AutoProcessor

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    before = _holder_pids()
    reasons = []
    report = {
        "passed": False,
        "protocol": PROTOCOL_VERSION,
        "parent_cuda_visible_devices": "",
        "holders_before": list(before),
    }
    model = None
    try:
        if "pybullet" in sys.modules:
            raise RuntimeError("parent imported pybullet")
        versions = _pinned_versions()
        report["versions"] = versions
        child = os.environ.copy()
        child["CUDA_VISIBLE_DEVICES"] = "99"
        subprocess.check_call([sys.executable, str(ROOT / "scripts" / "test_cuda_visible_unchanged.py")], env=child)
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
            raise RuntimeError("import test changed the parent CUDA_VISIBLE_DEVICES")
        selection, ids = calib_ids()
        report["ordered_ids_sha256"] = selection["ordered_ids_sha256"]
        report["selected_chain_ids_sha256"] = _sha_text("\n".join(ids))
        report["start_index"], report["n_chains"] = START_INDEX, N_CHAINS
        if START_INDEX >= 200:
            from skill_handoff_3d.spatial_split_protocol import load_expanded_split_protocol, validate_order
            expanded, split_sha = load_expanded_split_protocol()
            validate_order(selection["chain_ids"], expanded)
            report["expanded_split_sha256"] = split_sha
        report["chain_ids"] = ids
        report["metrics"] = self_check_metrics()
        report["sklearn_head"] = _sklearn_smoke()
        report["invariance"] = _invariance_fixture()
        report["stub_equivalence"] = _stub_equivalence()
        report["pool"] = _mock_pool()
        report["resume"] = _mock_resume(OUT_DIR / "cpu_precheck_scratch")
        shutil.rmtree(OUT_DIR / "cpu_precheck_scratch", ignore_errors=True)
        print("cpu_precheck loading FLOWER on CPU for the split-equivalence check", flush=True)
        calls = []
        paths = load_local_paths()
        _force_local_from_pretrained(AutoProcessor, calls)
        _force_local_from_pretrained(AutoModelForCausalLM, calls)
        model, _captured = build_cpu_flower(paths, calls)
        report["flower_equivalence"] = _real_equivalence(model, "cpu")
        report["passed"] = True
    except Exception as exc:
        reasons.append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], flush=True)
    finally:
        if model is not None:
            del model
    after = _holder_pids()
    report["holders_after"] = list(after)
    report["holder_unchanged"] = list(before) == list(after)
    report["reasons"] = reasons
    if not report["holder_unchanged"]:
        report["passed"] = False
        report["reasons"].append("hold_gpu2_pid_changed")
    if "pybullet" in sys.modules:
        report["passed"] = False
        report["reasons"].append("parent_imported_pybullet")
    _atomic_write(PRECHECK_PATH, _dumps(report))
    print(json.dumps({"passed": report["passed"], "reasons": report["reasons"], "path": str(PRECHECK_PATH)}), flush=True)
    return 0 if report["passed"] else 1


def _sklearn_smoke() -> dict:
    from sklearn.linear_model import LogisticRegression
    from skill_handoff_3d.completion_features import linear_scores, weighted_mean_scale

    generator = np.random.default_rng(0)
    values = generator.normal(size=(40, 6))
    targets = (values[:, 0] + values[:, 1] > 0.0).astype(int)
    weights = np.ones(40, dtype=np.float64)
    mean, scale, _var = weighted_mean_scale(values, weights)
    scaled = (values - mean) / scale
    classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500, random_state=0)
    classifier.fit(scaled, targets, sample_weight=weights)
    coef = np.ascontiguousarray(classifier.coef_.reshape(-1), dtype=np.float64)
    intercept = float(classifier.intercept_.reshape(-1)[0])
    ours = 1.0 / (1.0 + np.exp(-linear_scores(values, mean, scale, coef, intercept)))
    theirs = classifier.predict_proba(scaled)[:, 1]
    diff = float(np.max(np.abs(ours - theirs)))
    if diff > 1e-6:
        raise RuntimeError(f"expit head drifted from sklearn: {diff}")
    return {"max_abs_diff": diff, "passed": True}


def _collection_stats(chain_ids) -> dict:
    if SEALED_COLLECTION:
        markers = [read_complete(chain_dir(cid), cid) for cid in chain_ids]
        engineering = [m["engineering"] for m in markers if m is not None]
        return {
            "n_complete": len(engineering),
            "worker_exit_ok": bool(engineering) and all(x["worker_exit_ok"] for x in engineering),
            "passthrough_llvmpipe_chains": sum(x["renderer_ok"] for x in engineering),
            "probes_checked": sum(x["probes_checked"] for x in engineering),
            "probe_checks_ok": bool(engineering) and all(x["probe_checks_ok"] for x in engineering),
            "sealed_payloads_parsed": False,
        }
    reencode = []
    probe_endpoints = []
    kinds = []
    exits = []
    passthrough = 0
    for chain_id in chain_ids:
        directory = chain_dir(chain_id)
        if read_complete(directory, chain_id) is None:
            continue
        main = json.loads((directory / "main.json").read_text(encoding="utf-8"))
        features = json.loads((directory / "features.json").read_text(encoding="utf-8"))
        exits.append(int(main["worker_exit"]))
        boot = main.get("boot") or {}
        renderer = str((boot.get("gl") or {}).get("GL_RENDERER") or "")
        image_path = boot.get("image_path") or {}
        plugins = [item.get("return") for item in boot.get("plugins") or []]
        if (
            image_path.get("mode") == "passthrough"
            and "llvmpipe" in renderer.lower()
            and int(main.get("worker_cid", -1)) == 0
            and str(main.get("lp_num_threads")) == LP
            and 4 in plugins
        ):
            passthrough += 1
        for subtask in main["subtasks"]:
            reencode.append(float(subtask["reencode_seconds"]))
            kinds.append(subtask["second_boundary"])
        for row in features["rows"]:
            if row.get("encode_kind") == "probe_endpoint":
                probe_endpoints.append(float(row["encode_seconds"]))
    def _mean(values):
        return float(sum(values) / len(values)) if values else None

    return {
        "n_complete": len(exits),
        "worker_exits": exits,
        "worker_exit_ok": all(code == 0 for code in exits) if exits else False,
        "passthrough_llvmpipe_chains": passthrough,
        "reencode_seconds_mean": _mean(reencode),
        "reencode_seconds_n": len(reencode),
        "probe_endpoint_seconds_mean": _mean(probe_endpoints),
        "probe_endpoint_seconds_n": len(probe_endpoints),
        "second_boundary_counts": {kind: kinds.count(kind) for kind in sorted(set(kinds))},
    }


def _pinned_versions() -> dict:
    import lightning
    import numpy
    import sklearn
    import torch
    import torchvision

    versions = {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": numpy.__version__,
        "lightning": lightning.__version__,
        "sklearn": sklearn.__version__,
    }
    expected = {
        "torch": "2.2.2+cu121",
        "torchvision": "0.17.2+cu121",
        "numpy": "1.26.4",
        "lightning": "2.0.8",
    }
    for name, version in expected.items():
        if versions[name] != version:
            raise RuntimeError(f"{name} {versions[name]} != {version}")
    return versions


def _sync(torch) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class CalibPolicy:
    def __init__(self, model):
        import torch

        self.model = model
        self.torch = torch
        self.lock = threading.Lock()
        self.preprocess_lock = threading.Lock()
        self.real_randn = torch.randn
        if int(model.multistep) != 10 or int(model.act_window_size) != 10:
            raise RuntimeError(f"expected a 10-step chunk, got {model.multistep} {model.act_window_size}")

    def preprocess(self, raw, official):
        from smoke_flower_calvin import official_preprocess

        with self.preprocess_lock:
            return official_preprocess(
                {"rgb_static": raw["rgb"]["rgb_static"], "rgb_gripper": raw["rgb"]["rgb_gripper"]},
                official,
            )

    def encode_then_sample(self, slot, obs, goal, sample: bool):
        import numpy as np
        from skill_handoff_3d.flower_split import observation_batch, valid_token_mean

        torch = self.torch
        queued = time.perf_counter()
        with self.lock:
            wait = time.perf_counter() - queued
            slot.queue_waits.append(wait)
            batch_obs = obs
            _sync(torch)
            started = time.perf_counter()
            with torch.inference_mode():
                features = self.model.encode_observations(observation_batch(batch_obs, goal))
            _sync(torch)
            encode_seconds = time.perf_counter() - started
            feat = np.ascontiguousarray(valid_token_mean(features).detach().cpu().numpy(), dtype=np.float32)
            actions = None
            chunk_record = None
            if sample:
                if int(slot.rollout_step_counter) != 0:
                    raise RuntimeError("a new chunk was sampled away from a K=10 boundary")
                from smoke_flower_calvin import seed_chunk

                seeded = seed_chunk(0, slot.chain_id, slot.subtask_idx, slot.chunk_idx)
                captured = []

                def hooked(*args, **kwargs):
                    tensor = self.real_randn(*args, **kwargs)
                    captured.append(np.array(tensor.detach().contiguous().cpu().numpy(), copy=True))
                    return tensor

                self.torch.randn = hooked
                try:
                    _sync(torch)
                    sampled_at = time.perf_counter()
                    with torch.inference_mode():
                        sequence = self.model.sample_actions(
                            torch.randn(
                                len(features["features"]),
                                int(self.model.act_window_size),
                                int(self.model.action_dim),
                                device=features["features"].device,
                            ),
                            features,
                            inference=True,
                        )
                    _sync(torch)
                    slot.forward_times.append(time.perf_counter() - sampled_at)
                finally:
                    self.torch.randn = self.real_randn
                if len(captured) != 1:
                    raise RuntimeError(f"chunk sample drew torch.randn {len(captured)} times")
                blob = b""
                calls = []
                for array in captured:
                    raw = np.ascontiguousarray(array).tobytes()
                    blob += len(raw).to_bytes(8, "little") + raw
                    calls.append({"shape": list(array.shape), "dtype": str(array.dtype), "sha256": hashlib.sha256(raw).hexdigest()})
                values = np.ascontiguousarray(sequence.detach().float().cpu().numpy(), dtype=np.float32).reshape(1, 10, 7)
                chunk = values[0]
                chunk_record = {
                    "subtask_idx": int(slot.subtask_idx),
                    "chunk_idx": int(slot.chunk_idx),
                    "seed": seeded,
                    "noise_sha256": hashlib.sha256(blob).hexdigest(),
                    "noise_calls": calls,
                    "action_chunk_sha256": hashlib.sha256(chunk.tobytes()).hexdigest(),
                    "action_chunk_shape": [10, 7],
                    "action_chunk_dtype": "float32",
                }
                actions = chunk
                slot.chunk_idx += 1
                slot.rollout_step_counter = 0
            return feat, actions, chunk_record, encode_seconds


class ChainSlot:
    def __init__(self, chain_id: str):
        self.chain_id = chain_id
        self.rollout_step_counter = 0
        self.subtask_idx = 0
        self.chunk_idx = 0
        self.queue_waits = []
        self.forward_times = []

    def begin_subtask(self, subtask_idx: int) -> None:
        self.subtask_idx = int(subtask_idx)
        self.chunk_idx = 0
        self.rollout_step_counter = 0


def _acquire_mesa() -> None:
    global MESA_OPEN
    with MESA_LOCK:
        if MESA_OPEN >= MAX_WORKERS:
            raise RuntimeError(f"refusing a fifth Mesa worker ({MESA_OPEN} already open)")
        MESA_OPEN += 1


def _release_mesa() -> None:
    global MESA_OPEN
    with MESA_LOCK:
        MESA_OPEN -= 1


@contextmanager
def mesa_session():
    from pilot_mesa_concurrency_2 import _assert_boot, _shutdown
    from skill_handoff_3d.worker_session import WorkerSession

    _acquire_mesa()
    session = None
    try:
        session = WorkerSession(
            "mesa_surfaceless_egl",
            extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP},
            exclusive=False,
        )
        _assert_boot(session.boot, LP)
        yield session
        _shutdown(session)
        session = None
    finally:
        if session is not None:
            session.close()
        _release_mesa()


def _robot(raw):
    from skill_handoff_3d.completion_features import unpack_array
    from skill_handoff_3d.env_action import pack_f64

    public = raw["public_obs"]
    array = unpack_array(
        {
            "dtype": "float64",
            "shape": public["robot_obs_shape"],
            "sha256": public["robot_obs_sha256"],
            "b64": public["robot_obs_b64"],
        }
    )
    if pack_f64(array) != public["robot_obs_b64"]:
        raise RuntimeError("public robot_obs bytes do not round-trip")
    return array


def _execute_chunk(session, actions, oracle_steps, command_bits):
    from skill_handoff_3d.env_action import command_sha256, env_command

    if not np.isfinite(np.asarray(actions, dtype=np.float32)).all():
        raise RuntimeError("action chunk is not finite")
    last = None
    for row in actions:
        command = env_command(row)
        last = session.step(command, include_images=True, timeout=300)
        if last["command"]["sha256"] != command_sha256(command):
            raise RuntimeError("environment command bytes changed")
        oracle_steps.append(bool(last["oracle"]))
        command_bits.append([int(item) for item in last["command"]["bits"]])
    return last


def _camera_grids(raw):
    from skill_handoff_3d.spatial_rgb_features import compute_static_grid, compute_gripper_grid

    rgb = raw["rgb"]
    return compute_static_grid(rgb["rgb_static"]), compute_gripper_grid(rgb["rgb_gripper"])


def _add_grids(feature, raw, initial, previous):
    from backfill_spatial_rgb_80 import _pack_spatial_row

    current = _camera_grids(raw)
    if feature["has_prev_boundary_delta"] != (previous is not None):
        raise RuntimeError("RGB and encoder histories disagree")
    prev_static, prev_gripper = previous if previous is not None else (None, None)
    feature.update(_pack_spatial_row(
        feature["id"], feature["subtask_idx"], feature["t"], feature["source"],
        current[0], initial[0], prev_static, current[1], initial[1], prev_gripper,
        previous is not None, raw["rgb_sha256"], raw["public_obs"]["robot_obs_sha256"], "live_mesa",
    ))
    return current


def _boundary_feature(subtask_idx, step_t, source, feat, feat0, feat_prev, robot, robot0, command_bits, encode_seconds, encode_kind, lang):
    from skill_handoff_3d.completion_features import pack_array
    from skill_handoff_3d.env_action import command_from_bits

    actions = np.stack([command_from_bits(bits) for bits in command_bits]).astype(np.float32)
    has_prev = feat_prev is not None
    return {
        "id": f"{int(subtask_idx)}:{int(step_t)}:{source}",
        "subtask_idx": int(subtask_idx),
        "t": int(step_t),
        "source": source,
        "feat": pack_array(feat, np.float32),
        "feat0": pack_array(feat0, np.float32),
        "feat_prev": None if feat_prev is None else pack_array(feat_prev, np.float32),
        "has_prev_boundary_delta": bool(has_prev),
        "robot_obs": pack_array(robot, np.float64),
        "robot_obs_0": pack_array(robot0, np.float64),
        "actions": pack_array(actions, np.float32),
        "lang_text": lang,
        "encode_seconds": float(encode_seconds),
        "encode_kind": encode_kind,
    }


def _label(feature, oracle_steps):
    y_value = 1 if oracle_steps and oracle_steps[-1] else 0
    return {
        "id": feature["id"],
        "subtask_idx": feature["subtask_idx"],
        "t": feature["t"],
        "source": feature["source"],
        "y": y_value,
        "oracle_steps": [bool(item) for item in oracle_steps],
        "intra_success_reverted": bool(any(oracle_steps[:-1]) and y_value == 0),
    }


def _snapshot(chain, subtask_idx, name, lang, step_t, slot, raw, feat, feat0, robot0, replay_groups):
    return {
        "chain_index": chain["chain_index"],
        "chain_id": chain["chain_id"],
        "sequence": list(chain["sequence"]),
        "initial_condition": chain["initial_condition"],
        "reset_state": chain["reset_state"],
        "subtask_idx": int(subtask_idx),
        "name": name,
        "lang": lang,
        "t_b1": int(step_t),
        "chunk_idx": int(slot.chunk_idx),
        "robot_sha": raw["public_obs"]["robot_obs_sha256"],
        "rgb_static_sha": raw["rgb_sha256"]["rgb_static"],
        "rgb_gripper_sha": raw["rgb_sha256"]["rgb_gripper"],
        "scene_sha": raw["privileged"]["scene_obs_sha256"],
        "feat_sha": hashlib.sha256(np.ascontiguousarray(feat, dtype=np.float32).tobytes()).hexdigest(),
        "feat": np.ascontiguousarray(feat, dtype=np.float32),
        "feat0": np.ascontiguousarray(feat0, dtype=np.float32),
        "robot0": np.ascontiguousarray(robot0, dtype=np.float64),
        "replay": copy.deepcopy(replay_groups),
    }


def _run_subtask(session, service, official, chain, slot, subtask_idx, name, lang, replay_groups, chunks):
    from skill_handoff_3d.env_action import command_from_bits

    session.begin_task(name, lang)
    raw = session.observe(True)
    if raw["public_obs"]["lang_text"] != lang:
        raise RuntimeError("worker public language does not match the source instruction")
    slot.begin_subtask(subtask_idx)
    obs = service.preprocess(raw, official)
    goal = {"lang_text": lang}
    feat0, actions, chunk, encode_seconds = service.encode_then_sample(slot, obs, goal, sample=True)
    if chunk is not None:
        chunk["phase"] = "anchor"
        chunks.append(chunk)
    robot0 = _robot(raw)
    initial_grids = _camera_grids(raw) if START_INDEX else None
    previous_grids = None
    group = {"name": name, "lang": lang, "commands": []}
    replay_groups.append(group)
    features = []
    labels = []
    oracle_all = []
    prev_feat = None
    step_t = 0
    reencode_seconds = float(encode_seconds)
    probe = None
    kind = None
    t_b1 = None
    sealed = None
    while step_t < EP_LEN:
        block_oracle = []
        block_bits = []
        raw = _execute_chunk(session, actions, block_oracle, block_bits)
        group["commands"].extend(block_bits)
        oracle_all.extend(block_oracle)
        step_t += len(block_bits)
        if len(block_bits) != 10 or step_t % 10 != 0:
            raise RuntimeError(f"chunk did not land on a boundary at t={step_t}")
        y_value = 1 if block_oracle[-1] else 0
        at_horizon = step_t == EP_LEN
        is_last = subtask_idx == len(chain["sequence"]) - 1
        switch = y_value == 1
        sample = (not switch and not at_horizon) or (switch and is_last and not at_horizon)
        encode_kind = "boundary"
        obs = service.preprocess(raw, official)
        chunk_idx_before = int(slot.chunk_idx)
        feat, next_actions, chunk, boundary_seconds = service.encode_then_sample(slot, obs, goal, sample=sample)
        if sample and int(slot.chunk_idx) != chunk_idx_before + 1:
            raise RuntimeError("continuation chunk index did not advance")
        if not sample and int(slot.chunk_idx) != chunk_idx_before:
            raise RuntimeError("a feature-only encode advanced the chunk index")
        if chunk is not None:
            chunk["phase"] = "continue"
            chunks.append(chunk)
        feature = _boundary_feature(
            subtask_idx,
            step_t,
            "main",
            feat,
            feat0,
            prev_feat,
            _robot(raw),
            robot0,
            block_bits,
            boundary_seconds,
            encode_kind,
            lang,
        )
        if START_INDEX:
            previous_grids = _add_grids(feature, raw, initial_grids, previous_grids)
        label = _label(feature, block_oracle)
        if int(label["y"]) != y_value:
            raise RuntimeError("boundary label drifted from the live oracle")
        features.append(feature)
        labels.append(label)
        prev_feat = feat
        if switch or at_horizon:
            t_b1 = step_t if switch else None
            if switch and not is_last and step_t < EP_LEN:
                kind = "probe"
                probe = _snapshot(chain, subtask_idx, name, lang, step_t, slot, raw, feat, feat0, robot0, replay_groups)
                if START_INDEX:
                    probe["initial_grids"] = initial_grids
                if probe["chunk_idx"] != step_t // 10:
                    raise RuntimeError("probe chunk index does not match t_b1")
            elif switch and step_t == EP_LEN:
                kind = "truncated_360"
            elif switch and is_last:
                kind = "last_task_probe"
                sealed = _seal(chain, subtask_idx, step_t, 1, replay_groups, "t_b1")
                cont_oracle = []
                cont_bits = []
                end_raw = _execute_chunk(session, next_actions, cont_oracle, cont_bits)
                end_obs = service.preprocess(end_raw, official)
                end_feat, _unused, _chunk, end_seconds = service.encode_then_sample(slot, end_obs, goal, sample=False)
                probe = {
                    "in_process": True,
                    "subtask_idx": subtask_idx,
                    "t_b1": step_t,
                    "t_b2": step_t + 10,
                    "feature": _boundary_feature(
                        subtask_idx,
                        step_t + 10,
                        "probe",
                        end_feat,
                        feat0,
                        feat,
                        _robot(end_raw),
                        robot0,
                        cont_bits,
                        end_seconds,
                        "probe_endpoint",
                        lang,
                    ),
                    "oracle_steps": cont_oracle,
                    "checks": {"state": "same_process", "chunk_idx": chunk_idx_before},
                    "encode_seconds": float(end_seconds),
                }
                if START_INDEX:
                    _add_grids(probe["feature"], end_raw, initial_grids, previous_grids)
                probe["label"] = _label(probe["feature"], cont_oracle)
            else:
                kind = "timeout"
            break
        actions = next_actions
    if kind is None:
        raise RuntimeError("subtask ended without a boundary decision")
    summary = {
        "index": int(subtask_idx),
        "name": name,
        "lang": lang,
        "second_boundary": kind,
        "t_b1": t_b1,
        "steps": int(step_t if kind != "last_task_probe" else step_t),
        "commands": list(group["commands"]),
        "reencode_seconds": reencode_seconds,
        "intra_any": any(label["intra_success_reverted"] for label in labels),
    }
    if kind == "timeout":
        sealed = _seal(chain, subtask_idx, step_t, 0, replay_groups, "timeout")
    elif kind == "truncated_360":
        sealed = _seal(chain, subtask_idx, step_t, 1, replay_groups, "truncated_360")
    return {
        "summary": summary,
        "features": features,
        "labels": labels,
        "probe": probe,
        "sealed": sealed,
        "success": kind in ("probe", "last_task_probe", "truncated_360"),
    }


def _seal(chain, subtask_idx, step_t, stop_y, replay_groups, reason):
    prefix = sum(len(group["commands"]) for group in replay_groups)
    completed = int(subtask_idx) + (1 if int(stop_y) == 1 else 0)
    return {
        "completed_prefix": completed,
        "subtask_idx": int(subtask_idx),
        "t_stop": int(step_t),
        "stop_reference_y": int(stop_y),
        "prefix_commands": int(prefix),
        "sequence_length": len(chain["sequence"]),
        "reason": reason,
    }


def _check_replay_state(raw, snapshot) -> None:
    public = raw["public_obs"]
    if public["robot_obs_sha256"] != snapshot["robot_sha"]:
        raise RuntimeError("replay robot_obs diverged")
    if public["lang_text"] != snapshot["lang"]:
        raise RuntimeError("replay language diverged")
    rgb = raw["rgb_sha256"]
    if rgb["rgb_static"] != snapshot["rgb_static_sha"] or rgb["rgb_gripper"] != snapshot["rgb_gripper_sha"]:
        raise RuntimeError("replay RGB diverged")
    if raw["privileged"]["scene_obs_sha256"] != snapshot["scene_sha"]:
        raise RuntimeError("replay scene hash diverged")


def run_probe(service, official, snapshot) -> dict:
    with mesa_session() as session:
        robot_b64, scene_b64, _order = snapshot["reset_state"]
        session.reset(robot_b64, scene_b64)
        last = None
        for group in snapshot["replay"]:
            session.begin_task(group["name"], group["lang"])
            session.observe(True)
            for bits in group["commands"]:
                last = session.step_bits(bits, include_images=True, timeout=300)
        if last is None:
            raise RuntimeError("probe prefix is empty")
        try:
            _check_replay_state(last, snapshot)
        except RuntimeError as exc:
            raise RuntimeError(
                f"chain {snapshot['chain_index']} task {snapshot['subtask_idx']} "
                f"at {snapshot['t_b1']}: {exc}"
            ) from exc
        slot = ChainSlot(snapshot["chain_id"])
        slot.subtask_idx = int(snapshot["subtask_idx"])
        slot.chunk_idx = int(snapshot["chunk_idx"])
        slot.rollout_step_counter = 0
        if slot.chunk_idx != int(snapshot["t_b1"]) // 10:
            raise RuntimeError("replay policy chunk index does not match t_b1")
        obs = service.preprocess(last, official)
        goal = {"lang_text": snapshot["lang"]}
        feat, actions, chunk, _seconds = service.encode_then_sample(slot, obs, goal, sample=True)
        feat_sha = hashlib.sha256(np.ascontiguousarray(feat, dtype=np.float32).tobytes()).hexdigest()
        if feat_sha != snapshot["feat_sha"]:
            raise RuntimeError("replay feat_t diverged from the main chain")
        if chunk is None:
            raise RuntimeError("probe continuation did not sample a chunk")
        oracle_steps = []
        command_bits = []
        end_raw = _execute_chunk(session, actions, oracle_steps, command_bits)
        end_obs = service.preprocess(end_raw, official)
        end_feat, _unused, _end_chunk, end_seconds = service.encode_then_sample(slot, end_obs, goal, sample=False)
        feature = _boundary_feature(
            snapshot["subtask_idx"],
            int(snapshot["t_b1"]) + 10,
            "probe",
            end_feat,
            snapshot["feat0"],
            feat,
            _robot(end_raw),
            snapshot["robot0"],
            command_bits,
            end_seconds,
            "probe_endpoint",
            snapshot["lang"],
        )
        if START_INDEX:
            _add_grids(feature, end_raw, snapshot["initial_grids"], _camera_grids(last))
        return {
            "in_process": False,
            "subtask_idx": int(snapshot["subtask_idx"]),
            "t_b1": int(snapshot["t_b1"]),
            "t_b2": int(snapshot["t_b1"]) + 10,
            "feature": feature,
            "label": _label(feature, oracle_steps),
            "chunk": chunk,
            "checks": {
                "robot_obs_sha256": snapshot["robot_sha"],
                "rgb_static_sha256": snapshot["rgb_static_sha"],
                "rgb_gripper_sha256": snapshot["rgb_gripper_sha"],
                "scene_obs_sha256": snapshot["scene_sha"],
                "feat_sha256": feat_sha,
                "chunk_idx": int(snapshot["chunk_idx"]),
                "matched": True,
            },
            "encode_seconds": float(end_seconds),
            "worker_exit": 0,
            "worker_cid": session.boot.get("cid"),
            "lp_num_threads": LP,
        }


def run_main(service, official, annotations, chain) -> dict:
    from pilot_mesa_concurrency_2 import _slim_boot
    with mesa_session() as session:
        robot_b64, scene_b64, key_order = chain["reset_state"]
        session.reset(robot_b64, scene_b64)
        slot = ChainSlot(chain["chain_id"])
        replay_groups = []
        chunks = []
        subtasks = []
        features = []
        labels = []
        probes = []
        sealed = None
        for subtask_idx, name in enumerate(chain["sequence"]):
            lang = annotations[name][0]
            if not SEALED_COLLECTION:
                print(f"chain {chain['chain_index']} subtask_start {subtask_idx} {name}", flush=True)
            result = _run_subtask(
                session, service, official, chain, slot, subtask_idx, name, lang, replay_groups, chunks
            )
            subtasks.append(result["summary"])
            features.extend(result["features"])
            labels.extend(result["labels"])
            if not SEALED_COLLECTION:
                print(
                    f"chain {chain['chain_index']} subtask_end {subtask_idx} {name} "
                    f"kind={result['summary']['second_boundary']} t_b1={result['summary']['t_b1']}",
                    flush=True,
                )
            if result["probe"] is not None and result["summary"]["second_boundary"] == "probe":
                probes.append(result["probe"])
            if result["probe"] is not None and result["summary"]["second_boundary"] == "last_task_probe":
                probes.append({"in_process_record": result["probe"]})
            if result["sealed"] is not None:
                sealed = result["sealed"]
            if not result["success"]:
                break
        if sealed is None:
            raise RuntimeError("chain ended without a sealed terminal")
        return {
            "chain_id": chain["chain_id"],
            "chain_index": int(chain["chain_index"]),
            "sequence": list(chain["sequence"]),
            "initial_condition_key_order": key_order,
            "reset_state": chain["reset_state"],
            "protocol_version": PROTOCOL_VERSION,
            "policy_seed": 0,
            "lp_num_threads": LP,
            "worker_exit": 0,
            "worker_cid": session.boot.get("cid"),
            "boot": _slim_boot(session.boot),
            "subtasks": subtasks,
            "features": features,
            "labels": labels,
            "chunks": chunks,
            "probes": probes,
            "sealed_terminal": sealed,
            "queue_wait_seconds": [float(value) for value in slot.queue_waits],
            "forward_seconds": [float(value) for value in slot.forward_times],
        }


def _jsonable_probe(probe: dict) -> dict:
    payload = dict(probe)
    payload.pop("in_process_record", None)
    return payload


def _marker(chain_id: str, subtask: dict) -> dict:
    return {
        "chain_id": chain_id,
        "protocol_version": PROTOCOL_VERSION,
        "subtask_idx": int(subtask["index"]),
        "kind": subtask["second_boundary"],
        "t_b1": subtask["t_b1"],
        "intra_any": bool(subtask["intra_any"]),
    }


def finalize_chain(main: dict, probe_records: dict) -> None:
    features = list(main["features"])
    labels = list(main["labels"])
    files = {}
    probe_files = {}
    for subtask in main["subtasks"]:
        kind = subtask["second_boundary"]
        index = int(subtask["index"])
        if kind == "probe":
            probe = probe_records[index]
            features.append(probe["feature"])
            labels.append(probe["label"])
            probe_files[f"probe_{index}.json"] = _jsonable_probe(probe)
        elif kind == "last_task_probe":
            probe = probe_records[index]
            features.append(probe["feature"])
            labels.append(probe["label"])
            probe_files[f"probe_{index}.json"] = _jsonable_probe(probe)
        elif kind in ("timeout", "truncated_360"):
            files[f"marker_{index}.json"] = _marker(main["chain_id"], subtask)
        else:
            raise RuntimeError(f"cannot finalize {kind}")
    order = {row["id"]: position for position, row in enumerate(features)}
    if sorted(order) != sorted(row["id"] for row in labels):
        raise RuntimeError("feature ids and label ids diverged")
    features = sorted(features, key=lambda row: (row["subtask_idx"], row["t"], row["source"] != "probe"))
    labels = sorted(labels, key=lambda row: (row["subtask_idx"], row["t"], row["source"] != "probe"))
    if [row["id"] for row in features] != [row["id"] for row in labels]:
        raise RuntimeError("sorted feature ids and label ids diverged")
    main_payload = {
        key: value
        for key, value in main.items()
        if key not in ("features", "labels", "probes")
    }
    if START_INDEX:
        from skill_handoff_3d.spatial_rgb_features import extract_spatial_blocks

        for row in features:
            blocks = extract_spatial_blocks(row)
            if not all(np.isfinite(value).all() for value in blocks.values()):
                raise RuntimeError(f"non-finite public input {row['id']}")
    files["main.json"] = main_payload
    files["features.json"] = {
        "chain_id": main["chain_id"],
        "protocol_version": PROTOCOL_VERSION,
        "feature_version": "public-v2-spatial-v1" if START_INDEX else "public-v1",
        "rows": features,
    }
    files["labels.json"] = {
        "chain_id": main["chain_id"],
        "protocol_version": PROTOCOL_VERSION,
        "rows": labels,
    }
    files.update(probe_files)
    boot = main.get("boot") or {}
    renderer = str((boot.get("gl") or {}).get("GL_RENDERER") or "")
    renderer_ok = ((boot.get("image_path") or {}).get("mode") == "passthrough"
                   and "llvmpipe" in renderer.lower() and main.get("worker_cid") == 0
                   and str(main.get("lp_num_threads")) == LP
                   and 4 in [x.get("return") for x in boot.get("plugins") or []])
    probe_ok = all(
        p.get("checks", {}).get("state") == "same_process" or
        (p.get("checks", {}).get("matched") is True and p.get("worker_exit") == 0
         and p.get("worker_cid") == 0 and str(p.get("lp_num_threads")) == LP)
        for p in probe_records.values())
    engineering = {"worker_exit_ok": main.get("worker_exit") == 0,
                   "renderer_ok": renderer_ok, "probes_checked": len(probe_records),
                   "probe_checks_ok": probe_ok}
    engineering["passed"] = all(engineering[k] for k in ("worker_exit_ok", "renderer_ok", "probe_checks_ok"))
    if not engineering["passed"]:
        raise RuntimeError("chain engineering integrity check failed")
    write_complete(chain_dir(main["chain_id"]), main["chain_id"], files, engineering)


class Assembly:
    def __init__(self):
        self.lock = threading.Lock()
        self.mains = {}
        self.probes = {}
        self.done = set()

    def add_main(self, main: dict) -> None:
        with self.lock:
            self.mains[main["chain_id"]] = main
            self.probes.setdefault(main["chain_id"], {})

    def add_probe(self, chain_id: str, probe: dict) -> None:
        with self.lock:
            self.probes.setdefault(chain_id, {})[int(probe["subtask_idx"])] = probe

    def maybe_finalize(self, chain_id: str) -> None:
        with self.lock:
            if chain_id in self.done or chain_id not in self.mains:
                return
            main = self.mains[chain_id]
            needed = [
                int(subtask["index"])
                for subtask in main["subtasks"]
                if subtask["second_boundary"] in ("probe", "last_task_probe")
            ]
            have = self.probes.get(chain_id, {})
            if any(index not in have for index in needed):
                return
            finalize_chain(main, have)
            self.done.add(chain_id)


def run_gpu() -> int:
    import torch
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from smoke_flower_calvin import (
        _enable_deterministic,
        code_dirty,
        compare_preprocess_and_actions,
        git_revision,
        load_annotations,
        nvml_snapshot,
        val_transforms,
    )
    from transformers import AutoModelForCausalLM, AutoProcessor

    from pilot_mesa_concurrency_2 import TRAIN_MANIFEST

    expected_gpu = os.environ.get("SKILL3D_GPU_INDEX", "2")
    if expected_gpu not in ("2", "3") or os.environ.get("CUDA_VISIBLE_DEVICES") != expected_gpu:
        raise RuntimeError(f"Train-Calib collection must see only physical GPU {expected_gpu}")
    if "pybullet" in sys.modules:
        raise RuntimeError("parent imported pybullet")
    revision, dirty = code_dirty()
    if dirty:
        raise RuntimeError(f"working tree is dirty: {dirty[:12]}")
    precheck = json.loads(PRECHECK_PATH.read_text(encoding="utf-8"))
    if not precheck.get("passed") or precheck.get("protocol") != PROTOCOL_VERSION:
        raise RuntimeError("Train-Calib CPU precheck did not pass")
    selection, ids = calib_ids()
    if precheck["chain_ids"] != ids:
        raise RuntimeError("CPU and GPU chain selections differ")
    _enable_deterministic()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("cuda:0 is not the single visible device")
    from prescreen_pytorch_nested_140 import _gpu_identity_check
    gpu_info = _gpu_identity_check()
    identity = {
        "uuid": gpu_info["physical_gpu_uuid"],
        "pci_bus_id": gpu_info["physical_gpu_pci"],
        "cuda_visible_devices": gpu_info["cuda_visible_devices"],
    }
    calls = []
    paths = load_local_paths()
    _force_local_from_pretrained(AutoProcessor, calls)
    _force_local_from_pretrained(AutoModelForCausalLM, calls)
    model, _captured = build_cpu_flower(paths, calls)
    torch.cuda.reset_peak_memory_stats()
    model = model.to("cuda:0")
    torch.cuda.synchronize()
    model.eval()
    equivalence = _real_equivalence(model, "cuda:0")
    _atomic_write(EQUIV_PATH, _dumps({"git_revision": revision, "device": "cuda:0", **equivalence}))
    generator = np.random.default_rng(0)
    synthetic = {
        "rgb_static": generator.integers(0, 256, size=(200, 200, 3), dtype=np.uint8),
        "rgb_gripper": generator.integers(0, 256, size=(84, 84, 3), dtype=np.uint8),
    }
    alignment = compare_preprocess_and_actions(model, synthetic)
    model.reset()
    official, _slim = val_transforms()
    annotations = load_annotations()
    train = json.loads(TRAIN_MANIFEST.read_text(encoding="utf-8"))
    by_id = {item["chain_id"]: item for item in train["chains"]}
    # FLOWER temp_seed changes global NumPy RNG. Build each reset once, before threads start.
    from smoke_flower_calvin import _official_state

    selected = []
    for index, chain_id in enumerate(ids):
        chain = dict(by_id[chain_id])
        chain["chain_index"] = START_INDEX + index
        chain["reset_state"] = _official_state(chain)
        selected.append(chain)
    pending_ids = chains_to_collect(ids)
    pending = [chain for chain in selected if chain["chain_id"] in set(pending_ids)]
    print(f"collect_start pending={len(pending)} complete={N_CHAINS - len(pending)}", flush=True)
    service = CalibPolicy(model)
    assembly = Assembly()
    started = time.perf_counter()

    def run_job(slot_id, job, submit):
        if job["kind"] == "main":
            main = run_main(service, official, annotations, job["chain"])
            in_process = []
            external = []
            for probe in main["probes"]:
                if "in_process_record" in probe:
                    in_process.append(probe["in_process_record"])
                else:
                    external.append(probe)
            main["probes"] = []
            assembly.add_main(main)
            for probe in in_process:
                assembly.add_probe(main["chain_id"], probe)
            for probe in external:
                submit(
                    {
                        "kind": "probe",
                        "chain_id": main["chain_id"],
                        "snapshot": probe,
                    }
                )
            assembly.maybe_finalize(main["chain_id"])
            print(f"chain_main_done {main['chain_index']} {main['chain_id'][:12]} probes={len(external) + len(in_process)}", flush=True)
        else:
            probe = run_probe(service, official, job["snapshot"])
            assembly.add_probe(job["chain_id"], probe)
            assembly.maybe_finalize(job["chain_id"])
            print(f"chain_probe_done {job['snapshot']['chain_index']} subtask {probe['subtask_idx']}", flush=True)

    pool = DynamicJobPool(MAX_WORKERS)
    pool.run([{"kind": "main", "chain": chain} for chain in pending], run_job, timeout=None)
    elapsed = time.perf_counter() - started
    complete = [chain_id for chain_id in ids if read_complete(chain_dir(chain_id), chain_id)]
    stats = _collection_stats(ids)
    summary = {
        "passed": (len(complete) == N_CHAINS and not pool.errors and stats["worker_exit_ok"]
                   and stats["passthrough_llvmpipe_chains"] == N_CHAINS
                   and stats.get("probe_checks_ok", True)),
        "protocol_version": PROTOCOL_VERSION,
        "git_revision": revision,
        "git_dirty": False,
        "ordered_ids_sha256": selection["ordered_ids_sha256"],
        "start_index": START_INDEX,
        "n_requested": N_CHAINS,
        "sealed_collection": SEALED_COLLECTION,
        "gate1_started": False,
        "n_complete": len(complete),
        "stats": stats,
        "n_pending_at_start": len(pending),
        "max_workers": MAX_WORKERS,
        "lp_num_threads": LP,
        "pool_max_active": pool.max_active,
        "errors": pool.errors,
        "elapsed_seconds": elapsed,
        "alignment_action_equal": alignment["action_equal"],
        "encode_equivalence": equivalence,
        "physical_gpu_uuid": identity["uuid"],
        "physical_gpu_pci": identity["pci_bus_id"],
        "torch_max_memory_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "torch_max_memory_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
    }
    _atomic_write(SUMMARY_PATH, _dumps(summary))
    print(json.dumps({"passed": summary["passed"], "n_complete": len(complete), "elapsed_seconds": elapsed}, indent=2), flush=True)
    return 0 if summary["passed"] else 1


def main():
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(FLOWER_ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-precheck", action="store_true")
    mode.add_argument("--gpu", action="store_true")
    parser.add_argument("--start-index", type=int)
    parser.add_argument("--n-chains", type=int)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--protocol-version")
    args = parser.parse_args()
    explicit = (args.start_index, args.n_chains, args.out_dir, args.protocol_version)
    if any(x is not None for x in explicit):
        if any(x is None for x in explicit):
            parser.error("all four collection selection arguments are required together")
        configure_collection(*explicit)
    if args.cpu_precheck:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        raise SystemExit(run_cpu_precheck())
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    raise SystemExit(run_gpu())


if __name__ == "__main__":
    main()
