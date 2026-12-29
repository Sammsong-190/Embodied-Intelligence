"""Refit Fold-0 no-peek LR/HGB on Folds 1-4 and score online records."""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import gate2_offline_selector as g2  # noqa: E402
import gate2_stage1_zero_fit as s1  # noqa: E402
from gate3_closedloop.features import build_feature_record, online_matrix, public_block
from gate3_closedloop.isolation import (  # noqa: E402
    assert_allowed_path,
    assert_train_eval_disjoint,
    load_fold_plan,
)

OUT = ROOT / "outputs/gate3_fold0_closedloop"
MODEL_DIR = OUT / "models"
LABEL_CSV = ROOT / "outputs/gate1b_m1_analysis/candidate_arm_outcomes.csv"
CHAIN_DIR = ROOT / "outputs/gate1a_287/chains"
ASSET_INDEX = ROOT / "outputs/gate1b_m1_analysis/asset_index.jsonl"
PREDS = ROOT / "outputs/gate2_stage2_oof/stage2_oof_predictions.jsonl"


class ModelBundle:
    def __init__(self, family, pipeline, heads, selected, train_chains, eval_chains):
        self.family = family
        self.pipeline = pipeline
        self.heads = heads
        self.selected = selected
        self.train_chains = list(train_chains)
        self.eval_chains = list(eval_chains)
        assert_train_eval_disjoint(self.train_chains, self.eval_chains)

    def predict_record(self, record: dict, t_phys=None) -> dict:
        g2.validate_record(record, "nopeek")
        x = online_matrix(self.pipeline, record, record["t_phys"] if t_phys is None else t_phys)
        return {arm: float(self.heads[arm].predict_proba(x)[0]) for arm in g2.DIRECT_ACTIONS}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_universe(plan) -> dict:
    """Structural Train-287 candidates. Outcome labels are not read here."""
    assert_allowed_path(ASSET_INDEX)
    if _sha256(ASSET_INDEX) != g2.ASSET_INDEX_SHA256:
        raise RuntimeError("candidate index drift")
    candidates = {}
    for line in ASSET_INDEX.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        if raw.get("in_union") is not True:
            continue
        row = {
            "key": raw["key"],
            "chain_id": raw["chain_id"],
            "t_phys": int(raw["t_phys"]),
            "subtask_index": int(raw["subtask_index"]),
            "in_union": True,
            "in_natural": bool(raw["in_natural"]),
            "in_directed_nonoverlap": bool(raw["in_directed_nonoverlap"]),
        }
        if row["chain_id"] not in set(plan["union_ids"]):
            raise RuntimeError(f"candidate chain outside union: {row['chain_id']}")
        candidates[row["key"]] = row
    if len(candidates) != 874:
        raise RuntimeError(f"union candidate count drifted: {len(candidates)}")
    ordered_keys = s1.canonical_key_sort(candidates)
    ordered = [candidates[k] for k in ordered_keys]
    support = g2.support_sets(ordered)
    if support["counts"] != g2.EXPECTED_SUPPORT:
        raise RuntimeError(f"support counts drifted: {support['counts']}")
    main_keys = {r["key"] for r in support["main"]}
    keys_871 = [k for k in ordered_keys if k in main_keys]
    if len(keys_871) != 871:
        raise RuntimeError("main support is not 871")
    return {
        "candidates": candidates,
        "ordered_keys": ordered_keys,
        "keys_871": keys_871,
    }


def build_nopeek_records(keys, universe, plan) -> tuple:
    records, chain_ids = [], []
    cache = {}
    allowed = set(plan["union_ids"])
    for key in keys:
        row = universe["candidates"][key]
        cid = row["chain_id"]
        if cid not in allowed:
            raise RuntimeError(f"candidate chain outside union: {cid}")
        if cid not in cache:
            path = CHAIN_DIR / f"{cid}.json"
            assert_allowed_path(path)
            cache[cid] = json.loads(path.read_text(encoding="utf-8"))
        rec = g2.build_record(cache[cid], int(row["subtask_index"]), int(row["t_phys"]), "nopeek")
        records.append(rec)
        chain_ids.append(cid)
    return records, chain_ids


def load_direct_labels(universe) -> dict:
    """Validate the full six-arm CSV, then keep Direct labels in 871 order.

    The frozen loader requires the complete 874-key universe. Fold-0 rows are
    present only for that integrity check. Outer-fold fitting indexes training
    rows from Folds 1-4 and never uses Fold-0 labels as a fit target.
    """
    assert_allowed_path(LABEL_CSV)
    labels_874 = g2.load_label_csv_universe(
        LABEL_CSV, universe["ordered_keys"], selected_actions=g2.DIRECT_ACTIONS,
    )
    idx = {k: i for i, k in enumerate(universe["ordered_keys"])}
    return {arm: [labels_874[arm][idx[k]] for k in universe["keys_871"]] for arm in g2.DIRECT_ACTIONS}


def fit_fold0_family(family: str, plan=None) -> ModelBundle:
    plan = plan or load_fold_plan()
    universe = load_universe(plan)
    records, chain_ids = build_nopeek_records(universe["keys_871"], universe, plan)
    labels = load_direct_labels(universe)
    fit = g2.fit_predict_outer_fold(
        records, labels, chain_ids, plan["outer"], 0, "no_peek", family, hgb_grid=None,
    )
    train_chains = sorted({cid for cid in chain_ids if plan["outer"]["fold_of"][cid] != 0})
    assert_train_eval_disjoint(train_chains, plan["fold0"])
    bundle = ModelBundle(family, fit["pipeline"], fit["heads"], fit["selected"], train_chains, plan["fold0"])
    bundle.fit_keys = [k for k, cid in zip(universe["keys_871"], chain_ids) if cid in train_chains]
    bundle.fit_chain_ids = [cid for cid in chain_ids if cid in train_chains]
    bundle.validation_rows = list(fit["validation_rows"])
    bundle.validation_probs = {arm: np.asarray(fit["probs"][arm], dtype=np.float64) for arm in g2.DIRECT_ACTIONS}
    bundle.validation_actions = list(fit["actions"])
    return bundle


def save_bundle(bundle: ModelBundle, name: str, directory=None) -> dict:
    model_dir = Path(directory) if directory is not None else MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"{name}.pkl"
    payload = {
        "family": bundle.family,
        "pipeline": bundle.pipeline,
        "heads": bundle.heads,
        "selected": bundle.selected,
        "train_chains": bundle.train_chains,
        "eval_chains": bundle.eval_chains,
    }
    path.write_bytes(pickle.dumps(payload, protocol=4))
    reloaded_payload = pickle.loads(path.read_bytes())
    reloaded = ModelBundle(reloaded_payload["family"], reloaded_payload["pipeline"],
                           reloaded_payload["heads"], reloaded_payload["selected"],
                           reloaded_payload["train_chains"], reloaded_payload["eval_chains"])
    if reloaded.family != bundle.family:
        raise RuntimeError("bundle roundtrip family mismatch")
    try:
        display_path = str(path.relative_to(ROOT))
    except ValueError:
        display_path = str(path)
    return {
        "path": display_path,
        "sha256": _sha256(path),
        "family": bundle.family,
        "selected": bundle.selected,
        "n_train_chains": len(bundle.train_chains),
        "n_eval_chains": len(bundle.eval_chains),
    }


def load_bundle(name: str, expected_sha=None, directory=None) -> ModelBundle:
    if name not in ("fold0_no_peek_lr", "fold0_no_peek_hgb"):
        raise RuntimeError("unknown model")
    path = (MODEL_DIR if directory is None else Path(directory)) / f"{name}.pkl"
    raw = path.read_bytes()
    if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha:
        raise RuntimeError("bundle digest mismatch")
    payload = pickle.loads(raw)
    plan = load_fold_plan()
    assert_train_eval_disjoint(payload["train_chains"], plan["fold0"])
    u = load_universe(plan)
    expected = {u["candidates"][k]["chain_id"] for k in u["keys_871"]} - set(plan["fold0"])
    if (sorted(payload["eval_chains"]) != plan["fold0"] or sorted(payload["train_chains"]) != sorted(expected)
            or payload["family"] != name.rsplit("_", 1)[-1] or payload["pipeline"].n_fit_records != 690):
        raise RuntimeError("model split, family or training support drift")
    return ModelBundle(
        payload["family"], payload["pipeline"], payload["heads"], payload["selected"],
        payload["train_chains"], payload["eval_chains"],
    )


def archived_fold0_predictions() -> dict:
    assert_allowed_path(PREDS)
    out = {}
    for line in PREDS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row["outer_fold"]) != 0:
            continue
        out[row["key"]] = row
    if len(out) != 181:
        raise RuntimeError(f"fold0 archived rows {len(out)} != 181")
    return out


def parity_against_archive(bundle: ModelBundle, plan=None) -> dict:
    plan = plan or load_fold_plan()
    assert_train_eval_disjoint(bundle.train_chains, plan["fold0"])
    universe = load_universe(plan)
    fold0_keys = [k for k in universe["keys_871"] if plan["outer"]["fold_of"][universe["candidates"][k]["chain_id"]] == 0]
    records, _chain_ids = build_nopeek_records(fold0_keys, universe, plan)
    archive = archived_fold0_predictions()
    if set(fold0_keys) != set(archive):
        raise RuntimeError(f"fold0 key mismatch online={len(fold0_keys)} archive={len(archive)}")
    max_abs = 0.0
    action_mismatch = 0
    compared = 0
    last_cid = None
    for ref_rec, key in zip(records, fold0_keys):
        candidate = universe["candidates"][key]
        path = CHAIN_DIR / (candidate["chain_id"] + ".json")
        if candidate["chain_id"] != last_cid:
            source = json.loads(path.read_text())
            last_cid = candidate["chain_id"]
        si = candidate["subtask_index"]
        sub = source["subtasks"][si]
        blocks = [public_block(b, b["t_det"], j == 0) for j, b in enumerate(sub["blocks"])
                  if b["t_phys"] <= candidate["t_phys"]]
        rec = build_feature_record(sub["name"], si, si == 4, blocks)
        if rec != ref_rec:
            raise RuntimeError(f"online/offline feature record differs for {key}")
        pred = bundle.predict_record(rec, candidate["t_phys"])
        archived = archive[key]
        if bundle.family == "lr":
            ref = archived["probs_lr"]["no_peek"]
            for arm in g2.DIRECT_ACTIONS:
                max_abs = max(max_abs, abs(float(pred[arm]) - float(ref[arm])))
        chosen = g2.choose_action(pred, g2.legal_actions(rec["t_phys"], "direct"), "direct")
        archived_action = archived["actions"]["no_peek_lr" if bundle.family == "lr" else "no_peek_hgb_f2"]
        if chosen != archived_action:
            action_mismatch += 1
        compared += 1
    passed = action_mismatch == 0 and (bundle.family != "lr" or max_abs < 1e-6)
    return {
        "family": bundle.family,
        "online_records_equal": True,
        "n_fold0_candidates": compared,
        "max_abs_diff": None if bundle.family != "lr" else max_abs,
        "action_mismatch": action_mismatch,
        "hgb_probabilities_archived": False,
        "train_eval_disjoint": True,
        "passed": passed,
    }
