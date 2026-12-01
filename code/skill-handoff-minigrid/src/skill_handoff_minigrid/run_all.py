"""Run the headless check, the encoding probe, and the three experiments."""

from __future__ import annotations

import importlib.metadata as metadata
import json
import os
import platform
import sys
import traceback
from pathlib import Path

PROJECT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-minigrid")
OUT = PROJECT / "outputs"
EXPECTED_PREFIX = "/gluster/envs/users/songhaoxuan/skillnav39"
PREINSTALL = {
    "ai2thor": "4.2.0",
    "numpy": "1.24.4",
    "pandas": "2.3.3",
    "pillow": "11.3.0",
    "matplotlib": "3.9.4",
    "scikit-learn": "1.6.1",
    "scipy": "1.13.1",
    "opencv-python": "4.11.0.86",
    "setuptools": "69.5.1",
    "pip": "24.3.1",
    "typing_extensions": "4.16.0",
    "gymnasium": None,
    "minigrid": None,
    "pygame": None,
    "cloudpickle": None,
    "farama-notifications": None,
}


def assert_interpreter():
    prefix = os.path.realpath(sys.prefix)
    version = sys.version.split()[0]
    if not prefix.startswith(EXPECTED_PREFIX):
        raise SystemExit(f"interpreter prefix is {prefix}, expected {EXPECTED_PREFIX}")
    if not version.startswith("3.9"):
        raise SystemExit(f"interpreter version is {version}, expected 3.9")
    return {"executable": os.path.realpath(sys.executable), "prefix": prefix, "version": version}


def package_versions(names):
    found = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def write_cleanup_manifest():
    moved = [
        {
            "original": "/gluster/envs/users/songhaoxuan/skillnav39/vulkan-user",
            "moved_to": "/gluster/envs/users/songhaoxuan/quarantine-ai2thor-vulkan-20261130T092508+0000/vulkan-user",
            "bytes_measured": 51267686,
            "reason": "User-owned lavapipe/Vulkan extract created 2026-11-30 01:58 UTC. Not part of the conda package set. No process had it open.",
        },
        {
            "original": "/tmp/skillnav-vkdebs",
            "moved_to": "/tmp/songhaoxuan-quarantine-ai2thor-vulkan-20261130T092508+0000/skillnav-vkdebs",
            "bytes_measured": 10876752,
            "reason": "User-owned libvulkan1 and mesa-vulkan-drivers deb packages downloaded for that test.",
        },
        {
            "original": "/home/songhaoxuan/.ai2thor",
            "moved_to": "/home/songhaoxuan/embodied-nav/quarantine-ai2thor-vulkan-20261130T092508+0000/ai2thor-cache",
            "bytes_measured": 767308092,
            "reason": "User-owned AI2-THOR CloudRendering build cache created by the failed remote-render test.",
        },
        {
            "original": "/home/songhaoxuan/.config/unity3d",
            "moved_to": "/home/songhaoxuan/embodied-nav/quarantine-ai2thor-vulkan-20261130T092508+0000/unity3d-config",
            "bytes_measured": 16755,
            "reason": "User-owned Unity player log from the lavapipe segfault.",
        },
    ]
    recheck = []
    for item in moved:
        recheck.append(
            {
                "original_absent": not os.path.exists(item["original"]),
                "quarantine_present": os.path.exists(item["moved_to"]),
                "original": item["original"],
                "moved_to": item["moved_to"],
            }
        )
    protected = {}
    for path in (
        "/gluster/envs/users/songhaoxuan/vlnce",
        "/home/songhaoxuan/embodied-nav/code/VLN-CE",
        "/home/songhaoxuan/embodied-nav/code/habitat-lab",
    ):
        stat = os.stat(path)
        protected[path] = {"present": True, "mtime": stat.st_mtime}
    payload = {
        "timestamp": "20261130T092508+0000",
        "method": "mv on the same filesystem; no delete",
        "moved": moved,
        "recheck_when_experiments_started": recheck,
        "rescan": "A filename search for vulkan, lavapipe, lvp_icd, and skillnav-vk under the home directory, /tmp, and the user env root found only these quarantine directories.",
        "not_moved": [
            {
                "path": "/home/songhaoxuan/embodied-nav/skill-handoff-nav",
                "action": "left_in_place",
                "reason": "Previous experiment project, not an installer, extracted runtime, temporary script, or crash log.",
            },
            {
                "path": EXPECTED_PREFIX,
                "action": "left_in_place",
                "reason": "Experiment environment retained. ai2thor remains installed.",
            },
        ],
        "protected_recheck": protected,
        "unchanged_packages": "ai2thor was not uninstalled. No sudo, no shared-cache wipe, no driver change.",
    }
    path = OUT / "cleanup_manifest.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    missing = [item for item in recheck if not item["original_absent"] or not item["quarantine_present"]]
    if missing:
        raise RuntimeError(f"cleanup recheck failed: {missing}")
    return payload


def smoke(interpreter):
    from .env import LEFT, FORWARD, RIGHT, clone_env, make_env, pose_of

    layout = {
        "mode": "room",
        "width": 7,
        "height": 5,
        "view": 3,
        "door_color": "red",
        "door_pos": [3, 1],
        "door_locked": True,
        "keys": [{"color": "red", "pos": [1, 1]}, {"color": "blue", "pos": [5, 1]}],
        "balls": [],
        "agent_pos": [3, 3],
        "agent_dir": 3,
        "carrying": None,
        "mission": "open the locked door",
        "seed": 0,
    }
    env = make_env(layout)
    obs, _info = env.reset(seed=0, options=layout)
    obs2, reward, terminated, truncated, _info = env.step(LEFT)
    clone = clone_env(env)
    before = pose_of(env)
    clone.step(RIGHT)
    after_original = pose_of(env)
    if after_original != before:
        raise RuntimeError("clone.step changed the original environment")
    env.step(FORWARD)
    env.step(RIGHT)
    env.step(FORWARD)
    report = {
        "interpreter": interpreter,
        "reset_image_shape": list(obs["image"].shape),
        "reset_direction": int(obs["direction"]),
        "step_image_shape": list(obs2["image"].shape),
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "render_mode": None,
        "device": "cpu",
        "observation": "structured image, direction, mission",
        "final_pose_after_more_steps": list(pose_of(env)),
    }
    if tuple(obs["image"].shape) != (3, 3, 3):
        raise RuntimeError(f"unexpected image shape {obs['image'].shape}")
    with (OUT / "smoke_reset_step.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    try:
        interpreter = assert_interpreter()
        names = list(PREINSTALL) + ["gymnasium", "minigrid", "pygame", "cloudpickle", "farama-notifications"]
        # Preserve order while dropping duplicates.
        seen = []
        for name in names:
            if name not in seen:
                seen.append(name)
        post = package_versions(seen)
        if post.get("numpy") != "1.24.4":
            raise RuntimeError(f"numpy changed: {post.get('numpy')}")
        if post.get("ai2thor") != "4.2.0":
            raise RuntimeError(f"ai2thor changed: {post.get('ai2thor')}")
        if post.get("minigrid") != "2.3.1" or post.get("gymnasium") != "0.29.1":
            raise RuntimeError(f"minigrid/gymnasium versions: {post.get('minigrid')}, {post.get('gymnasium')}")
        versions = {
            "preinstall": PREINSTALL,
            "postinstall": post,
            "install": {
                "command": (
                    "skillnav39/bin/python -m pip install --constraint constraints-preinstall.txt "
                    "-i https://pypi.tuna.tsinghua.edu.cn/simple "
                    "minigrid==2.3.1 gymnasium==0.29.1 pygame==2.6.1 cloudpickle==3.1.3 farama-notifications==0.0.6"
                ),
                "index": "https://pypi.tuna.tsinghua.edu.cn/simple",
                "reason_for_index": "files.pythonhosted.org timed out during the dry-run download of pygame; the resolver had already kept numpy 1.24.4.",
                "constraint_prevented_core_upgrades": True,
                "newly_installed": ["minigrid==2.3.1", "gymnasium==0.29.1", "pygame==2.6.1", "cloudpickle==3.1.3", "farama-notifications==0.0.6"],
            },
            "host": platform.node(),
            "user": os.environ.get("USER"),
        }
        with (OUT / "dependency_versions.json").open("w", encoding="utf-8") as handle:
            json.dump(versions, handle, ensure_ascii=False, indent=2)
        write_cleanup_manifest()
        smoke_report = smoke(interpreter)
        print("smoke", json.dumps(smoke_report), flush=True)

        from .audit import run_audit, write_audit
        from .encoding import run_probe
        from .experiment import run_experiment
        from .partial_obs import run_partial, write_partial

        probe = run_probe()
        with (OUT / "encoding_probe.json").open("w", encoding="utf-8") as handle:
            json.dump(probe, handle, ensure_ascii=False, indent=2)
        print(
            "probe",
            "front",
            probe["front_index"],
            "carry",
            probe["carry_index"],
            "locked",
            probe["locked_state_measured"],
            flush=True,
        )
        if not probe["locked_state_matches_constant"] or not probe["front_matches_source"] or not probe["carry_matches_source"]:
            raise RuntimeError(f"installed encoding does not match the measured MiniGrid 2.3.1 layout: {probe['front_index']}, {probe['carry_index']}, {probe['locked_state_measured']}")
        audit = run_audit(probe)
        write_audit(
            OUT / "exp1_native_audit_table.csv",
            OUT / "exp1_native_audit.json",
            OUT / "exp1_disagreement_examples.json",
            audit,
        )
        print("audit", json.dumps(audit["totals"], ensure_ascii=False), flush=True)
        print(audit["explanation"], flush=True)
        partial = run_partial(probe)
        write_partial(OUT / "exp2_same_frame_different_outcome.json", partial)
        print("partial reproduced", partial["reproduced"], "failed", partial["failed_conditions"], flush=True)
        metrics = run_experiment(probe, OUT)
        print("requests", json.dumps(metrics["request_summary"], ensure_ascii=False), flush=True)
        print("conclusion", metrics["conclusion"]["text"], flush=True)
        reproduce = OUT / "REPRODUCE.md"
        reproduce.write_text(
            "\n".join(
                [
                    "# Reproduce",
                    "",
                    "Remote user `songhaoxuan`, interpreter below. Vulkan variables are cleared only inside this process.",
                    "",
                    "```bash",
                    "cd /home/songhaoxuan/embodied-nav/code/skill-handoff-minigrid",
                    "bash run_experiments.sh",
                    "```",
                    "",
                    f"Executable: `{interpreter['executable']}`",
                    f"Version: `{interpreter['version']}`",
                    "",
                    "The script runs the headless reset/step check, the native audit, the masked same-frame pair, and the boundary comparison.",
                    "Protocol file `outputs/exp3_protocol.json` is written before any classifier is fit.",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        print("done", flush=True)
    except Exception:
        (OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
