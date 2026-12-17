"""Parent-side handle for one PlayTableSimEnv subprocess.

The parent must not import PyBullet. A second session cannot be opened until
the first process has exited, so a discovery world and a replay world never
share an OS process.
"""

from __future__ import annotations

import json
import os
import select
import struct
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from skill_handoff_3d.env_action import command_bits, command_sha256, env_command

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
WORKER = ROOT / "scripts" / "bullet_worker.py"
MAGIC = b"S3D1"


def _read_exact(stream, count: int, timeout: float) -> bytes:
    deadline = time.monotonic() + timeout
    chunks = []
    remaining = count
    fd = stream.fileno()
    while remaining:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError(f"worker frame timed out with {remaining} bytes unread")
        ready, _, _ = select.select([fd], [], [], left)
        if not ready:
            raise TimeoutError("worker frame timed out")
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError("worker closed the protocol stream")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_frame(stream, timeout: float) -> dict:
    magic = _read_exact(stream, 4, timeout)
    if magic != MAGIC:
        raise RuntimeError(f"bad worker frame magic {magic!r}")
    header_n = struct.unpack("<I", _read_exact(stream, 4, timeout))[0]
    header = json.loads(_read_exact(stream, header_n, timeout).decode("utf-8"))
    payload_n = struct.unpack("<I", _read_exact(stream, 4, timeout))[0]
    payload = _read_exact(stream, payload_n, timeout) if payload_n else b""
    header["_payload"] = payload
    return header


def _attach_images(header: dict) -> dict:
    payload = header.pop("_payload", b"")
    rgb = None
    if header.get("include_images"):
        static_n = int(header["static_nbytes"])
        static_shape = tuple(int(dim) for dim in header["static_shape"])
        gripper_shape = tuple(int(dim) for dim in header["gripper_shape"])
        static = np.frombuffer(payload[:static_n], dtype=np.uint8).reshape(static_shape).copy()
        gripper = np.frombuffer(payload[static_n:], dtype=np.uint8).reshape(gripper_shape).copy()
        rgb = {"rgb_static": static, "rgb_gripper": gripper}
    header["rgb"] = rgb
    return header


class WorkerSession:
    _active = None
    _live = set()
    _guard = threading.Lock()

    def __init__(self, backend: str = "pybullet_direct", mesa: bool = False, extra_env=None, exclusive: bool = True):
        if backend not in ("pybullet_direct", "mesa_surfaceless_egl"):
            raise RuntimeError(f"unknown backend {backend}")
        self.backend = backend
        self.exclusive = bool(exclusive)
        self.extra_env = {str(key): str(value) for key, value in (extra_env or {}).items()}
        self.proc = None
        self.stderr_path = None
        self.boot = None
        self._stderr = None
        with WorkerSession._guard:
            if self.exclusive and (WorkerSession._active is not None or WorkerSession._live):
                raise RuntimeError("a play-table worker is already running in this process")
            if not self.exclusive and WorkerSession._active is not None:
                raise RuntimeError("an exclusive play-table worker is already running")
            WorkerSession._live.add(self)
            if self.exclusive:
                WorkerSession._active = self
        try:
            self._spawn(mesa or backend == "mesa_surfaceless_egl")
            self.boot = self.request({"op": "boot", "backend": backend}, timeout=240)
            if int(self.boot.get("cid", -1)) != 0 or self.boot.get("other_clients"):
                raise RuntimeError(f"worker is not the only client 0: {self.boot.get('cid')} {self.boot.get('other_clients')}")
            if self.boot.get("cuda_visible_devices") not in ("", None):
                raise RuntimeError(f"worker saw CUDA_VISIBLE_DEVICES={self.boot.get('cuda_visible_devices')!r}")
        except Exception:
            self.close()
            raise

    def _spawn(self, mesa: bool) -> None:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONUNBUFFERED"] = "1"
        if mesa:
            env["EGL_PLATFORM"] = "surfaceless"
            env["LIBGL_ALWAYS_SOFTWARE"] = "1"
            env["PYOPENGL_PLATFORM"] = "egl"
            env["GALLIUM_DRIVER"] = "llvmpipe"
        env.update(self.extra_env)
        log_dir = ROOT / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.stderr_path = log_dir / f"bullet_worker_{self.backend}_{os.getpid()}_{time.time_ns()}.log"
        self._stderr = self.stderr_path.open("wb")
        self.proc = subprocess.Popen(
            [os.environ.get("SKILL3D_PYTHON", "") or _python(), str(WORKER), self.backend],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            env=env,
            cwd=str(ROOT),
            bufsize=0,
        )

    def request(self, cmd: dict, timeout: float = 120) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            code = None if self.proc is None else self.proc.returncode
            raise RuntimeError(f"worker is not running (exit {code})")
        payload = (json.dumps(cmd, separators=(",", ":")) + "\n").encode("utf-8")
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        header = _read_frame(self.proc.stdout, timeout)
        if not header.get("ok", False):
            raise RuntimeError(header.get("error", "worker error") + "\n" + header.get("trace", ""))
        return _attach_images(header)

    def reset(self, robot_b64: str, scene_b64: str) -> dict:
        return self.request({"op": "reset", "robot_b64": robot_b64, "scene_b64": scene_b64}, timeout=180)

    def place_red(self) -> dict:
        return self.request({"op": "place_red"})

    def begin_task(self, task: str, lang_text: str | None = None) -> dict:
        cmd = {"op": "begin_task", "task": task}
        if lang_text is not None:
            cmd["lang_text"] = str(lang_text)
        return self.request(cmd)

    def observe(self, include_images: bool = True, timeout: float = 180) -> dict:
        return self.request({"op": "observe", "include_images": include_images}, timeout=timeout)

    def rng(self) -> dict:
        return self.request({"op": "rng"})

    def restore_rng(self, env_rng, scene_rng) -> dict:
        return self.request({"op": "restore_rng", "env": env_rng, "scene": scene_rng})

    def step(self, action, include_images: bool = True, timeout: float = 180, skip_render: bool = False) -> dict:
        command = env_command(action)
        bits = command_bits(command)
        header = self.request(
            {
                "op": "step",
                "bits": bits,
                "include_images": bool(include_images) and not bool(skip_render),
                "skip_render": bool(skip_render),
            },
            timeout=timeout,
        )
        if header["command"]["dtype"] != "float32" or header["command"]["bits"] != bits:
            raise RuntimeError("worker did not step the float32 command")
        if header["command"]["sha256"] != command_sha256(command):
            raise RuntimeError("worker command hash does not match the float32 entry")
        return header

    def step_bits(self, bits, include_images: bool = True, timeout: float = 180, skip_render: bool = False) -> dict:
        header = self.request(
            {
                "op": "step",
                "bits": [int(item) for item in bits],
                "include_images": bool(include_images) and not bool(skip_render),
                "skip_render": bool(skip_render),
            },
            timeout=timeout,
        )
        if header["command"]["dtype"] != "float32" or header["command"]["bits"] != [int(item) for item in bits]:
            raise RuntimeError("replay changed the float32 command bits")
        return header

    def close(self) -> None:
        proc = self.proc
        try:
            if proc is not None and proc.poll() is None:
                try:
                    self.request({"op": "shutdown"}, timeout=30)
                except Exception:
                    proc.kill()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
        finally:
            if self._stderr is not None:
                self._stderr.close()
                self._stderr = None
            with WorkerSession._guard:
                WorkerSession._live.discard(self)
                if WorkerSession._active is self:
                    WorkerSession._active = None

    def stderr_tail(self, limit: int = 80) -> str:
        if self.stderr_path is None or not self.stderr_path.exists():
            return ""
        lines = self.stderr_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-limit:])


def _python() -> str:
    return os.environ.get("FLOWER_PYTHON") or __import__("sys").executable
