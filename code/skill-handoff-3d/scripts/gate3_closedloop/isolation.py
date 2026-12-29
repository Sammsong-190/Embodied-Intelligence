"""Fold and split isolation. Fail closed before any fit or rollout."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import gate2_offline_selector as g2  # noqa: E402

CONFIG = ROOT / "configs/gate1_train_287.json"
FORBIDDEN_MARKERS = (
    "gate_dev", "gate-dev", "locked_test", "locked-test",
    "calib_100", "calib_200", "calib_300",
)


def load_fold_plan() -> dict:
    raw = CONFIG.read_bytes()
    if hashlib.sha256(raw).hexdigest() != g2.CONFIG_SHA256:
        raise RuntimeError("Train-287 configuration hash drift")
    cfg = json.loads(raw)["sets"]
    if len(set(cfg["union_ids"])) != 287 or set(cfg["union_ids"]) != set(cfg["natural_ids"]) | set(cfg["directed_ids"]):
        raise RuntimeError("Train-287 union drift")
    outer = g2.build_outer_folds(cfg["natural_ids"], cfg["directed_ids"])
    fold0 = sorted(cid for cid, fold in outer["fold_of"].items() if fold == 0)
    train = sorted(cid for cid, fold in outer["fold_of"].items() if fold != 0)
    if len(fold0) != 59 or len(train) != 228 or len(set(fold0) & set(cfg["natural_ids"])) != 21:
        raise RuntimeError(f"fold0 size {len(fold0)} != 59")
    if set(fold0) & set(train):
        raise RuntimeError("fold0 overlaps training chains")
    natural = set(cfg["natural_ids"])
    directed = set(cfg["directed_ids"])
    return {
        "outer": outer,
        "fold0": fold0,
        "train_chains": train,
        "natural_ids": sorted(natural),
        "directed_ids": sorted(directed),
        "union_ids": sorted(set(cfg["union_ids"])),
        "natural_fold0": sorted(cid for cid in fold0 if cid in natural),
        "directed_nonoverlap_fold0": sorted(cid for cid in fold0 if cid in directed and cid not in natural),
    }


def assert_eval_chains(eval_chains, plan=None) -> dict:
    plan = plan or load_fold_plan()
    got = sorted(eval_chains)
    if got != plan["fold0"]:
        raise RuntimeError("evaluation chain set is not exactly Fold-0")
    return plan


def assert_train_eval_disjoint(train_chains, eval_chains) -> None:
    overlap = set(train_chains) & set(eval_chains)
    if overlap:
        raise RuntimeError(f"train/eval chain overlap: {sorted(overlap)[:3]}")


def assert_allowed_chain(chain_id: str, plan=None) -> None:
    plan = plan or load_fold_plan()
    if chain_id not in set(plan["union_ids"]):
        raise RuntimeError(f"chain outside Train-287 union: {chain_id}")


def assert_allowed_path(path: Path) -> None:
    text = str(path).lower()
    for marker in FORBIDDEN_MARKERS:
        if marker in text:
            raise RuntimeError(f"forbidden asset path: {path}")


def smoke_ids(plan):
    return [plan["natural_fold0"][0], plan["directed_nonoverlap_fold0"][0]]


def assert_fold0(chain_id, plan=None):
    if chain_id not in (plan or load_fold_plan())["fold0"]:
        raise RuntimeError(f"chain outside Fold-0: {chain_id}")
