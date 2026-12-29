"""Select the honest scalar threshold on Folds 1-4 only."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from gate3_closedloop.isolation import assert_allowed_path, load_fold_plan
from gate3_closedloop.models import LABEL_CSV, load_universe

TAUS = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))  # 0.50 .. 0.95
CHAIN_DIR = ROOT / "outputs/gate1a_287/chains"


def _joint_table(keys) -> dict:
    assert_allowed_path(LABEL_CSV)
    wanted = set(keys)
    table = {}
    with LABEL_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = row["key"]
            if key not in wanted:
                continue
            arm = row["arm"]
            if arm not in {"direct_continue", "direct_handoff"}:
                continue
            table.setdefault(key, {})[arm] = row["local_joint_ok"] == "True"
    missing = [k for k in keys if set(table.get(k, {})) != {"direct_continue", "direct_handoff"}]
    if missing:
        raise RuntimeError(f"missing threshold labels: {missing[0]}")
    return table


def select_tau_star(plan=None) -> dict:
    plan = plan or load_fold_plan()
    universe = load_universe(plan)
    fold_of = plan["outer"]["fold_of"]
    keys = []
    for key in universe["keys_871"]:
        cid = universe["candidates"][key]["chain_id"]
        if fold_of[cid] == 0:
            continue
        if cid in set(plan["fold0"]):
            raise RuntimeError("fold0 chain leaked into tau selection")
        keys.append(key)
    if any(fold_of[universe["candidates"][k]["chain_id"]] == 0 for k in keys):
        raise RuntimeError("tau selection touched Fold-0")
    labels = _joint_table(keys)
    scores = {}
    cache = {}
    for key in keys:
        row = universe["candidates"][key]
        cid = row["chain_id"]
        if cid not in cache:
            path = CHAIN_DIR / f"{cid}.json"
            assert_allowed_path(path)
            cache[cid] = json.loads(path.read_text(encoding="utf-8"))
        sub = cache[cid]["subtasks"][int(row["subtask_index"])]
        block = next(b for b in sub["blocks"] if int(b["t_phys"]) == int(row["t_phys"]))
        scores[key] = float(block["detector_score"])
    table = []
    for tau in TAUS:
        hits = 0
        for key in keys:
            arm = "direct_handoff" if scores[key] >= tau else "direct_continue"
            hits += int(labels[key][arm])
        table.append({"tau": tau, "local_joint_ok_sum": hits, "n": len(keys), "rate": hits / len(keys)})
    best = max(row["local_joint_ok_sum"] for row in table)
    tied = [row for row in table if row["local_joint_ok_sum"] == best]
    # Tie break is recorded and does not look at Fold-0: prefer the threshold closest to 0.88, then the smaller tau.
    chosen = min(tied, key=lambda row: (abs(row["tau"] - 0.88), row["tau"]))
    run_arm4 = abs(chosen["tau"] - 0.88) >= 0.02
    return {
        "selection_folds": [1, 2, 3, 4],
        "fold0_labels_used": False,
        "n_candidates": len(keys),
        "criterion": "maximize local_joint_ok of detector threshold policy on main-support candidates",
        "tie_break": "closest to 0.88, then smaller tau",
        "grid": list(TAUS),
        "table": table,
        "tau_star": chosen["tau"],
        "tau_star_local_joint_ok_sum": chosen["local_joint_ok_sum"],
        "run_arm4": run_arm4,
        "skip_reason": None if run_arm4 else "tau_star equals 0.88 or differs by less than 0.02",
    }


def select_first_crossing(plan=None):
    """One observed starting state per archived training subtask.

    Gate 1A stops at the first 0.88 crossing, so higher thresholds are censored.
    This estimates current correctness only, never a counterfactual chain score.
    """
    plan = plan or load_fold_plan()
    if set(plan["train_chains"]) & set(plan["fold0"]) or len(plan["train_chains"]) != 228:
        raise RuntimeError("invalid threshold calibration split")
    grid = [t for t in TAUS if t < .88] + [.88]
    table = {t: dict(tau=t, n=0, correct=0, wrong=0, timeout=0, earlier=0,
                     won=0, lost=0, steps_saved=0) for t in grid}
    for cid in plan["train_chains"]:
        if plan["outer"]["fold_of"][cid] not in (1, 2, 3, 4):
            raise RuntimeError("invalid first-crossing chain")
        path = CHAIN_DIR / f"{cid}.json"
        assert_allowed_path(path)
        rec = json.loads(path.read_text())
        if not rec["sealed"] or rec["chain_id"] != cid:
            raise RuntimeError("invalid calibration record")
        for s in rec["subtasks"]:
            for tau, stats in table.items():
                b = next((x for x in s["blocks"] if x["detector_score"] >= tau), None)
                ok = bool(b and b["oracle_last"])
                old = bool(s["oracle_at_handoff"])
                t = b["t_phys"] if b else 360
                if tau == .88 and (ok != old or t != s["t_phys"] or bool(b) != bool(s["handoff"])):
                    raise RuntimeError("Gate 1A first crossing changed")
                stats["n"] += 1
                stats["correct"] += int(ok)
                stats["wrong"] += int(bool(b) and not ok)
                stats["timeout"] += int(not b)
                stats["won"] += int(ok and not old)
                stats["lost"] += int(old and not ok)
                stats["earlier"] += int(t < s["t_phys"])
                stats["steps_saved"] += s["t_phys"] - t
    tau = min(grid, key=lambda t: (-table[t]["correct"], abs(t - .88), t))
    if tau != .65 or table[tau]["n"] != 1003:
        raise RuntimeError("reviewed first-crossing selection drift")
    return dict(tau_star=tau, table=list(table.values()), selection_folds=[1, 2, 3, 4],
                n_chains=228, fold0_labels_used=False, grid=grid,
                criterion="Maximize correct current handoffs at first crossing per archived subtask",
                tie_break="closest to 0.88, then smaller tau",
                limitation="Gate 1A stops at 0.88. No downstream counterfactual is inferred.")
