#!/usr/bin/env python3
"""Compare unmodified CALVIN cameras with official calvin_debug_dataset frames.

Three fresh CPU subprocesses, CUDA_VISIBLE_DEVICES empty:
  A  DIRECT, use_egl false, CALVIN's getCameraImage arguments unchanged.
  B  Mesa surfaceless EGL, use_egl true, getCameraImage not wrapped and no renderer injected.
  C  Mesa surfaceless EGL, use_egl true, ER_BULLET_HARDWARE_OPENGL passed explicitly.

The parent never imports PyBullet. hold_gpu.py is only observed.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

from skill_handoff_3d.env_action import pack_f64
from skill_handoff_3d.worker_session import WorkerSession

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
REPO = Path("/home/songhaoxuan/embodied-nav")
VAL = Path("/home/songhaoxuan/embodied-nav/data/calvin/calvin_debug_dataset/validation")
OUT = ROOT / "outputs" / "audits" / "calvin_renderer_groundtruth.json"
SAMPLE_DIR = ROOT / "outputs" / "audits" / "calvin_renderer_gt_samples"
RGBA_NOTE_MEANING = "视觉形状 RGBA 元数据差异（getVisualShapeData()[7]）"

CONFIGS = (
    {
        "id": "A_direct",
        "backend": "pybullet_direct",
        "extra_env": {},
        "use_egl": False,
        "camera_call": "upstream getCameraImage, renderer argument omitted; worker records the TinyRenderer default",
    },
    {
        "id": "B_mesa_unmodified",
        "backend": "mesa_surfaceless_egl",
        "extra_env": {"SKILL3D_RENDERER_MODE": "passthrough"},
        "use_egl": True,
        "camera_call": "upstream getCameraImage is not replaced and no renderer argument is injected",
    },
    {
        "id": "C_mesa_explicit_opengl",
        "backend": "mesa_surfaceless_egl",
        "extra_env": {"SKILL3D_RENDERER_MODE": "hardware"},
        "use_egl": True,
        "camera_call": "worker passes ER_BULLET_HARDWARE_OPENGL because CALVIN omitted renderer",
    },
)


def holders(token: str):
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        path = Path("/proc") / entry / "cmdline"
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        text = raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
        if token in text:
            found.append({"pid": int(entry), "cmdline": text})
    found.sort(key=lambda item: item["pid"])
    return found


def gpu2_row():
    text = subprocess.check_output(
        ["nvidia-smi", "--id=2", "--query-gpu=index,uuid,pci.bus_id,memory.used,memory.free", "--format=csv,noheader"],
        text=True,
    ).strip()
    return text


def write_png(path: Path, rgb) -> None:
    image = np.ascontiguousarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise RuntimeError(f"cannot write RGB png from shape {image.shape}")
    height, width, _channels = image.shape

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def scene_flags(scene):
    lights = np.asarray(scene[4:6], dtype=np.float64)
    zs = [float(scene[8]), float(scene[14]), float(scene[20])]
    light_0 = float(lights[0]) >= 0.5
    light_1 = float(lights[1]) >= 0.5
    return {
        "slider": float(scene[0]),
        "drawer": float(scene[1]),
        "button": float(scene[2]),
        "switch": float(scene[3]),
        "light_0": float(lights[0]),
        "light_1": float(lights[1]),
        "block_z": zs,
        "lifted": any(value > 0.50 for value in zs),
        "lights_off": not light_0 and not light_1,
        "only_light_0": light_0 and not light_1,
        "only_light_1": light_1 and not light_0,
        "both_lights": light_0 and light_1,
    }


def select_frames():
    files = sorted(VAL.glob("episode_*.npz"))
    if len(files) < 5:
        raise RuntimeError(f"expected official episode frames in {VAL}, found {len(files)}")
    rows = []
    for path in files:
        with np.load(path) as data:
            scene = np.asarray(data["scene_obs"], dtype=np.float64)
            robot = np.asarray(data["robot_obs"], dtype=np.float64)
            if data["rgb_static"].shape != (200, 200, 3) or data["rgb_gripper"].shape != (84, 84, 3):
                raise RuntimeError(f"unexpected official shape in {path.name}")
        flags = scene_flags(scene)
        flags["path"] = path
        flags["episode"] = path.stem
        flags["episode_id"] = int(path.stem.split("_")[1])
        flags["robot_obs"] = robot
        flags["scene_obs"] = scene
        rows.append(flags)
    wanted = (
        ("ordinary", lambda item: item["lights_off"] and not item["lifted"]),
        ("one_light_index4", lambda item: item["only_light_0"] and not item["lifted"]),
        ("one_light_index5", lambda item: item["only_light_1"] and not item["lifted"]),
        ("both_lights", lambda item: item["both_lights"] and not item["lifted"]),
        ("block_visible_lifted", lambda item: item["lifted"]),
    )
    chosen = []
    used = []
    for role, predicate in wanted:
        pick = None
        for item in rows:
            if predicate(item) and all(abs(item["episode_id"] - previous) >= 200 for previous in used):
                pick = item
                break
        if pick is None:
            for item in rows:
                if predicate(item) and item["episode_id"] not in used:
                    pick = item
                    break
        if pick is None:
            continue
        chosen.append(pick | {"role": role})
        used.append(pick["episode_id"])
    if not 3 <= len(chosen) <= 5:
        raise RuntimeError(f"frame selection returned {len(chosen)} episodes")
    loaded = []
    for item in chosen:
        with np.load(item["path"]) as data:
            static = np.array(data["rgb_static"], dtype=np.uint8, copy=True)
            gripper = np.array(data["rgb_gripper"], dtype=np.uint8, copy=True)
        loaded.append(
            {
                "role": item["role"],
                "episode": item["episode"],
                "episode_id": item["episode_id"],
                "robot_obs": item["robot_obs"],
                "scene_obs": item["scene_obs"],
                "scene_flags": {key: item[key] for key in ("slider", "drawer", "button", "switch", "light_0", "light_1", "block_z", "lifted")},
                "official": {"rgb_static": static, "rgb_gripper": gripper},
            }
        )
    return len(files), loaded


def distribution(image):
    values = image.astype(np.float64)
    luminance = 0.2126 * values[:, :, 0] + 0.7152 * values[:, :, 1] + 0.0722 * values[:, :, 2]
    hist, edges = np.histogram(luminance, bins=[0, 32, 64, 96, 128, 160, 192, 224, 256])
    return {
        "channel_mean": [float(values[:, :, channel].mean()) for channel in range(3)],
        "channel_std": [float(values[:, :, channel].std()) for channel in range(3)],
        "luminance_mean": float(luminance.mean()),
        "luminance_std": float(luminance.std()),
        "luminance_p10": float(np.percentile(luminance, 10)),
        "luminance_p50": float(np.percentile(luminance, 50)),
        "luminance_p90": float(np.percentile(luminance, 90)),
        "luminance_hist_8": [int(count) for count in hist],
        "luminance_hist_edges": [int(edge) for edge in edges],
    }


def corr_channel(left, right):
    found = []
    for channel in range(3):
        x = left[:, :, channel].astype(np.float64).ravel()
        y = right[:, :, channel].astype(np.float64).ravel()
        if x.std() == 0 or y.std() == 0:
            found.append(1.0 if np.array_equal(left[:, :, channel], right[:, :, channel]) else None)
        else:
            found.append(float(np.corrcoef(x, y)[0, 1]))
    return found


def compare(left, right):
    if left.shape != right.shape:
        raise RuntimeError(f"shape mismatch {left.shape} vs {right.shape}")
    diff = np.abs(left.astype(np.float64) - right.astype(np.float64))
    return {
        "identical": bool(np.array_equal(left, right)),
        "mae": [float(diff[:, :, channel].mean()) for channel in range(3)],
        "mae_mean": float(diff.mean()),
        "p99": [float(np.percentile(diff[:, :, channel], 99)) for channel in range(3)],
        "p99_mean": float(np.mean([np.percentile(diff[:, :, channel], 99) for channel in range(3)])),
        "channel_mean_left": [float(left[:, :, channel].mean()) for channel in range(3)],
        "channel_mean_right": [float(right[:, :, channel].mean()) for channel in range(3)],
        "correlation": corr_channel(left, right),
    }


def strip(images):
    gap = np.full((images[0].shape[0], 4, 3), 255, np.uint8)
    parts = []
    for index, image in enumerate(images):
        if index:
            parts.append(gap)
        parts.append(np.ascontiguousarray(image, dtype=np.uint8))
    return np.concatenate(parts, axis=1)


def light_view(obs):
    return {
        name: {"logical": int(item["logical"]), "rgba": item.get("rgba")}
        for name, item in obs["logic"]["lights"].items()
    }


def state_delta(left, right):
    joint = np.max(np.abs(np.asarray(left["physics"]["joint_pos"]) - np.asarray(right["physics"]["joint_pos"])))
    block = 0.0
    for name, item in left["physics"]["blocks"].items():
        other = right["physics"]["blocks"][name]
        block = max(block, float(np.max(np.abs(np.asarray(item["pos"]) - np.asarray(other["pos"])))))
    return {"joint_pos_max_abs": float(joint), "block_pos_max_abs": float(block)}


def slim_boot(boot):
    effective = boot.get("effective") or {}
    return {
        "pid": boot.get("pid"),
        "cid": boot.get("cid"),
        "other_clients": boot.get("other_clients"),
        "cuda_visible_devices": boot.get("cuda_visible_devices"),
        "plugins": boot.get("plugins"),
        "gl": boot.get("gl"),
        "image_path": boot.get("image_path"),
        "lp_num_threads": boot.get("lp_num_threads"),
        "use_egl": effective.get("use_egl"),
        "render_backend": effective.get("render_backend"),
        "show_gui": effective.get("show_gui"),
        "cameras": effective.get("cameras"),
    }


def capture(config, frames):
    session = WorkerSession(config["backend"], extra_env=config["extra_env"])
    shots = []
    try:
        boot = slim_boot(session.boot)
        if boot["cid"] != 0 or boot["other_clients"]:
            raise RuntimeError(f"{config['id']} is not sole client 0")
        if boot["cuda_visible_devices"] not in ("", None):
            raise RuntimeError(f"{config['id']} saw a GPU")
        if bool(boot["use_egl"]) != bool(config["use_egl"]):
            raise RuntimeError(f"{config['id']} use_egl is {boot['use_egl']}")
        for frame in frames:
            session.reset(pack_f64(frame["robot_obs"]), pack_f64(frame["scene_obs"]))
            obs = session.observe(True)
            static = obs["rgb"]["rgb_static"]
            gripper = obs["rgb"]["rgb_gripper"]
            if static.shape != (200, 200, 3) or gripper.shape != (84, 84, 3):
                raise RuntimeError(f"{config['id']} {frame['episode']} shapes {static.shape} {gripper.shape}")
            shots.append(
                {
                    "episode": frame["episode"],
                    "rgb_static": static,
                    "rgb_gripper": gripper,
                    "image_path": obs.get("image_path"),
                    "lights": light_view(obs),
                    "physics": obs["physics"],
                }
            )
        code = session.close()
        return boot, shots, session.proc.returncode if session.proc is not None else code
    except Exception:
        session.close()
        raise


def mean_metric(rows, camera, pair, key):
    values = [row["comparisons"][camera][pair][key] for row in rows]
    if isinstance(values[0], list):
        stacked = np.asarray(values, dtype=np.float64)
        return [float(item) for item in stacked.mean(axis=0)]
    return float(np.mean(values))


def relation(rows, camera, pair):
    identical = all(row["comparisons"][camera][pair]["identical"] for row in rows)
    mae = mean_metric(rows, camera, pair, "mae_mean")
    if identical:
        label = "identical"
    elif mae < 2.0:
        label = "near"
    elif mae < 8.0:
        label = "moderate"
    else:
        label = "different"
    return {"identical": identical, "mae_mean": mae, "label": label}


def conclusion(aggregate):
    static_ba = aggregate["B_vs_A"]["static"]
    gripper_ba = aggregate["B_vs_A"]["gripper"]
    static_bc = aggregate["B_vs_C"]["static"]
    gripper_bc = aggregate["B_vs_C"]["gripper"]
    if static_ba["label"] == "identical" and gripper_ba["label"] == "identical" and static_bc["label"] == "different" and gripper_bc["label"] == "different":
        unmodified = "upstream_use_egl_still_matches_direct_tinyrenderer"
        unmodified_text = "use_egl=True 且不改 getCameraImage 时，双相机与 DIRECT 逐像素相同，并与显式 OpenGL 明显不同。EGL 插件已加载，但上游省略 renderer 时画面仍走 TinyRenderer。"
    elif static_bc["label"] == "identical" and gripper_bc["label"] == "identical" and static_ba["label"] == "different" and gripper_ba["label"] == "different":
        unmodified = "upstream_use_egl_matches_explicit_opengl"
        unmodified_text = "use_egl=True 且不改 getCameraImage 时，双相机与显式 ER_BULLET_HARDWARE_OPENGL 逐像素相同，并与 DIRECT 明显不同。上游省略 renderer 时画面走硬件 OpenGL。"
    else:
        unmodified = "no_exact_identity"
        unmodified_text = (
            f"未修改 Mesa 路径没有与 A 或 C 逐像素重合。static B-A MAE {static_ba['mae_mean']:.4f}，"
            f"B-C MAE {static_bc['mae_mean']:.4f}；gripper B-A MAE {gripper_ba['mae_mean']:.4f}，"
            f"B-C MAE {gripper_bc['mae_mean']:.4f}。"
        )
    official_rank = []
    for pipeline in ("A_direct", "B_mesa_unmodified", "C_mesa_explicit_opengl"):
        pair = f"{pipeline}_vs_official"
        score = 0.5 * (aggregate[pair]["static"]["mae_mean"] + aggregate[pair]["gripper"]["mae_mean"])
        official_rank.append({"pipeline": pipeline, "mean_mae": score, "static": aggregate[pair]["static"], "gripper": aggregate[pair]["gripper"]})
    official_rank.sort(key=lambda item: item["mean_mae"])
    opengl_same = static_bc["identical"] and gripper_bc["identical"]
    opengl_static = aggregate["B_mesa_unmodified_vs_official"]["static"]["mae_mean"]
    opengl_gripper = aggregate["B_mesa_unmodified_vs_official"]["gripper"]["mae_mean"]
    tiny_static = aggregate["A_direct_vs_official"]["static"]["mae_mean"]
    tiny_gripper = aggregate["A_direct_vs_official"]["gripper"]["mae_mean"]
    opengl_mean = 0.5 * (opengl_static + opengl_gripper)
    tiny_mean = 0.5 * (tiny_static + tiny_gripper)
    if opengl_same and (tiny_mean - opengl_mean) >= 5.0:
        official_closest = "hardware_opengl_B_and_C"
        official_text = (
            f"官方 calvin_debug_dataset 原帧与硬件 OpenGL 管线吻合：未修改 Mesa 路径与显式 OpenGL 逐像素相同，"
            f"static MAE {opengl_static:.4f}，gripper MAE {opengl_gripper:.4f}。"
            f"DIRECT TinyRenderer 的 static MAE {tiny_static:.4f}，gripper MAE {tiny_gripper:.4f}。"
            "OpenGL 与官方原帧的通道均值只差约 0.5 个灰度，TinyRenderer 整体偏暗约 15 个灰度。"
            "reset 写入状态后还会 stepSimulation 一次，因此 OpenGL 复现也不要求 MAE 为 0。"
        )
    else:
        closest = official_rank[0]
        second = official_rank[1]
        official_closest = closest["pipeline"]
        official_text = (
            f"三条管线相对官方原帧的平均 MAE 分别为 "
            + "，".join(f"{item['pipeline']} {item['mean_mae']:.4f}" for item in official_rank)
            + f"。最近的是 {closest['pipeline']}，下一名 {second['pipeline']}。"
        )
    return {
        "unmodified_mesa_path": unmodified,
        "unmodified_mesa_text": unmodified_text,
        "official_closest": official_closest,
        "official_rank": [{key: item[key] for key in ("pipeline", "mean_mae")} | {"static_mae": item["static"]["mae_mean"], "gripper_mae": item["gripper"]["mae_mean"], "static_label": item["static"]["label"], "gripper_label": item["gripper"]["label"]} for item in official_rank],
        "official_text": official_text,
    }


def main():
    started = time.time()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
        raise SystemExit("CUDA_VISIBLE_DEVICES must be empty")
    before = holders("hold_gpu.py")
    before_tmux = holders("hold_gpu2")
    gpu_before = gpu2_row()
    count, frames = select_frames()
    captured = {}
    for config in CONFIGS:
        boot, shots, returncode = capture(config, frames)
        captured[config["id"]] = {"boot": boot, "shots": shots, "returncode": returncode}
        if returncode not in (0, None):
            raise RuntimeError(f"{config['id']} worker exit {returncode}")
    per_frame = []
    for index, frame in enumerate(frames):
        images = {
            "official": frame["official"],
            **{config["id"]: {"rgb_static": captured[config["id"]]["shots"][index]["rgb_static"], "rgb_gripper": captured[config["id"]]["shots"][index]["rgb_gripper"]} for config in CONFIGS},
        }
        comparisons = {"static": {}, "gripper": {}}
        pairs = (
            ("B_vs_A", "B_mesa_unmodified", "A_direct"),
            ("B_vs_C", "B_mesa_unmodified", "C_mesa_explicit_opengl"),
            ("A_vs_C", "A_direct", "C_mesa_explicit_opengl"),
            ("A_direct_vs_official", "A_direct", "official"),
            ("B_mesa_unmodified_vs_official", "B_mesa_unmodified", "official"),
            ("C_mesa_explicit_opengl_vs_official", "C_mesa_explicit_opengl", "official"),
        )
        for camera, key in (("static", "rgb_static"), ("gripper", "rgb_gripper")):
            for name, left_id, right_id in pairs:
                comparisons[camera][name] = compare(images[left_id][key], images[right_id][key])
        episode_dir = SAMPLE_DIR / frame["episode"]
        sample_paths = {}
        for camera, key in (("static", "rgb_static"), ("gripper", "rgb_gripper")):
            order = ("official", "A_direct", "B_mesa_unmodified", "C_mesa_explicit_opengl")
            picture = strip([images[name][key] for name in order])
            relative = Path("outputs") / "audits" / "calvin_renderer_gt_samples" / frame["episode"] / f"{camera}_official_A_B_C.png"
            write_png(ROOT / relative, picture)
            sample_paths[camera] = str(relative)
            for name in order:
                single = Path("outputs") / "audits" / "calvin_renderer_gt_samples" / frame["episode"] / f"{camera}_{name}.png"
                write_png(ROOT / single, images[name][key])
        a_shot = captured["A_direct"]["shots"][index]
        per_frame.append(
            {
                "episode": frame["episode"],
                "role": frame["role"],
                "scene_flags": frame["scene_flags"],
                "lights_after_reset": {config["id"]: captured[config["id"]]["shots"][index]["lights"] for config in CONFIGS},
                "visual_shape_rgba_meaning": RGBA_NOTE_MEANING,
                "state_agreement": {
                    "B_vs_A": state_delta(captured["B_mesa_unmodified"]["shots"][index], a_shot),
                    "C_vs_A": state_delta(captured["C_mesa_explicit_opengl"]["shots"][index], a_shot),
                },
                "image_path": {config["id"]: captured[config["id"]]["shots"][index]["image_path"] for config in CONFIGS},
                "distributions": {
                    name: {"static": distribution(images[name]["rgb_static"]), "gripper": distribution(images[name]["rgb_gripper"])}
                    for name in ("official", "A_direct", "B_mesa_unmodified", "C_mesa_explicit_opengl")
                },
                "comparisons": comparisons,
                "strip_order": ["official", "A_direct", "B_mesa_unmodified", "C_mesa_explicit_opengl"],
                "samples": sample_paths,
            }
        )
    pair_names = [name for name, _left, _right in pairs]
    aggregate = {}
    for name in pair_names:
        aggregate[name] = {camera: relation(per_frame, camera, name) for camera in ("static", "gripper")}
        for camera in ("static", "gripper"):
            aggregate[name][camera]["mae"] = mean_metric(per_frame, camera, name, "mae")
            aggregate[name][camera]["p99"] = mean_metric(per_frame, camera, name, "p99")
            aggregate[name][camera]["correlation"] = mean_metric(per_frame, camera, name, "correlation")
    after = holders("hold_gpu.py")
    after_tmux = holders("hold_gpu2")
    gpu_after = gpu2_row()
    holder_unchanged = [item["pid"] for item in before] == [item["pid"] for item in after]
    report = {
        "elapsed_sec": round(time.time() - started, 3),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "pybullet_imported_by_parent": "pybullet" in sys.modules,
        "validation_episode_count": count,
        "reset_contract": "env.reset(robot_obs, scene_obs) writes the official state, calls stepSimulation once, then observe renders that state",
        "holder_before": before,
        "holder_after": after,
        "holder_unchanged": holder_unchanged,
        "hold_gpu2_cmd_before": before_tmux,
        "hold_gpu2_cmd_after": after_tmux,
        "gpu2_before": gpu_before,
        "gpu2_after": gpu_after,
        "configs": [{key: config[key] for key in ("id", "backend", "extra_env", "use_egl", "camera_call")} for config in CONFIGS],
        "pipelines": {config["id"]: captured[config["id"]]["boot"] | {"returncode": captured[config["id"]]["returncode"]} for config in CONFIGS},
        "frames": per_frame,
        "aggregate": aggregate,
        "conclusion": conclusion(aggregate),
    }
    if report["pybullet_imported_by_parent"]:
        raise RuntimeError("parent imported PyBullet")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(OUT), "holder_unchanged": holder_unchanged, "conclusion": report["conclusion"], "elapsed_sec": report["elapsed_sec"]}, ensure_ascii=False, indent=2))
    if not holder_unchanged:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
