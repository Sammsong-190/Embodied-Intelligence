"""Prepare a source-pinned, Fold-0-only execution tree without copying the git object store."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from gate3_closedloop.isolation import load_fold_plan

MANIFEST = ROOT / "logs/gate3_deploy.json"
OUT = "outputs/gate3_fold0_closedloop"
DEVICE = dict(index=3, uuid="GPU-7646ea1a-3080-beee-86fd-8f30f1bec3da", pci="00000000:5A:00.0")


def required_paths(plan):
    paths = {
        ".gitignore", "conf/local_paths.yaml", "env_local_gpu2.sh", "condarc.local",
        "configs/gate1_train_287.json", "outputs/manifests/train.json",
        "outputs/calib_200_299/detector_v2/model_ens3.pt", "outputs/calib_200_299/detector_v2/lock.json",
        "outputs/gate1b_m1_analysis/asset_index.jsonl", f"{OUT}/gate0_parity.json",
        f"{OUT}/models/fold0_no_peek_lr.pkl", f"{OUT}/models/fold0_no_peek_hgb.pkl",
        "scripts/run_gate3_shared_gpu3.sh", "scripts/gate3_fold0_closedloop.py",
    }
    paths.update(f"outputs/gate1a_287/chains/{cid}.json" for cid in plan["fold0"])
    for directory in ("src/skill_handoff_3d", "scripts/gate3_closedloop"):
        paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT / directory).glob("*.py"))
    paths.update("scripts/" + name + ".py" for name in (
        "gate1a_287", "gate1b_real_loop", "gate2_offline_selector", "gate2_stage1_zero_fit",
        "gate2_real_interface_audit", "smoke_flower_calvin", "pilot_mesa_concurrency_2",
        "collect_train_calib_100", "bullet_worker", "backfill_spatial_rgb_80",
        "prescreen_pytorch_nested_140"))
    return sorted(paths)


def sha256(path):
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"missing or symlinked input {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_revision():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()
    dirty = git("status", "--porcelain", "--", "scripts", "src", "tests", "configs",
                "conf/local_paths.yaml", "docs", ".gitignore", "env_local_gpu2.sh", "condarc.local",
                f"{OUT}/gate0_parity.json", "outputs/manifests/train.json",
                "outputs/gate1b_m1_analysis/asset_index.jsonl")
    if dirty:
        raise RuntimeError(f"source or Gate 0 inputs dirty: {dirty}")
    return git("rev-parse", "HEAD")


def prepare():
    rev = clean_revision()
    plan = load_fold_plan()
    files = {p: sha256(ROOT / p) for p in required_paths(plan)}
    if clean_revision() != rev:
        raise RuntimeError("source changed during export")
    gate = json.loads((ROOT / OUT / "gate0_parity.json").read_text())
    for model in gate["models"].values():
        if files[model["path"]] != model["sha256"]:
            raise RuntimeError("unverified model path or hash")
    data = dict(git_revision=rev, code_dirty=False, device=DEVICE, fold0=plan["fold0"], inputs=files)
    MANIFEST.parent.mkdir(exist_ok=True)
    MANIFEST.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    MANIFEST.with_suffix(".files").write_text("\n".join([*files, "logs/gate3_deploy.json"]) + "\n")
    return data


def verify():
    data = json.loads(MANIFEST.read_text())
    plan = load_fold_plan()
    if (data["code_dirty"] is not False or data["device"] != DEVICE or
            not re.fullmatch("[0-9a-f]{40}", data["git_revision"]) or
            data["fold0"] != plan["fold0"] or sorted(data["inputs"]) != required_paths(plan)):
        raise RuntimeError("invalid deployment manifest")
    for name, digest in data["inputs"].items():
        if sha256(ROOT / name) != digest:
            raise RuntimeError(f"deployment drift: {name}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    data = prepare() if args.prepare else verify()
    print(data["git_revision"])
