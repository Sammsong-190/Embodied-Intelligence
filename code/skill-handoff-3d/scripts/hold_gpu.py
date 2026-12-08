#!/usr/bin/env python3
"""Hold the CUDA device selected by CUDA_VISIBLE_DEVICES.

The reserved size is a command-line argument in MiB. This process is the only
GPU work it starts, and it exits on SIGINT or SIGTERM.
"""

from __future__ import annotations

import ctypes
import os
import signal
import sys
import time


def safe_restore_mib(free_mib: int) -> int:
    return min(20480, max(0, int(free_mib) - 4096))


def _exit(signum, frame):
    sys.exit(0)


def reserve(mib: int) -> None:
    if mib <= 0:
        raise SystemExit(f"refusing to reserve {mib} MiB")
    signal.signal(signal.SIGTERM, _exit)
    signal.signal(signal.SIGINT, _exit)
    libcuda = ctypes.CDLL("libcuda.so.1")
    if libcuda.cuInit(0) != 0:
        raise SystemExit("cuInit failed")
    device = ctypes.c_int()
    if libcuda.cuDeviceGet(ctypes.byref(device), 0) != 0:
        raise SystemExit("cuDeviceGet failed")
    context = ctypes.c_void_p()
    libcuda.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    if libcuda.cuCtxCreate_v2(ctypes.byref(context), 0, device) != 0:
        raise SystemExit("cuCtxCreate_v2 failed")
    pointer = ctypes.c_uint64()
    nbytes = mib * 1024 * 1024
    libcuda.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    rc = libcuda.cuMemAlloc_v2(ctypes.byref(pointer), nbytes)
    if rc != 0:
        raise SystemExit(f"cuMemAlloc_v2 failed with rc={rc}")
    print(
        f"PID={os.getpid()} reserved {mib} MiB on cuda device {device.value} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}",
        flush=True,
    )
    while True:
        time.sleep(60)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--restore-mib":
        print(safe_restore_mib(int(sys.argv[2])))
        return
    if len(sys.argv) != 2:
        raise SystemExit("usage: hold_gpu.py MIB")
    reserve(int(sys.argv[1]))


if __name__ == "__main__":
    main()
