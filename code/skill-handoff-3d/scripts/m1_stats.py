"""Chain-clustered bootstrap and omniscient upper bounds for Gate 1B M1 (pure numpy)."""
from __future__ import annotations

import numpy as np

B_DEFAULT = 2000
SEED_DEFAULT = 0
LIMITED_MIN_CHAINS = 10
LIMITED_MIN_ROWS = 30


def resample_weights(n_chains: int, B: int = B_DEFAULT, seed: int = SEED_DEFAULT) -> np.ndarray:
    """B x n multiplicity matrix: chain j drawn k times in replicate b -> W[b, j] = k (never set-deduplicated)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_chains, size=(B, n_chains))
    W = np.zeros((B, n_chains), dtype=np.int64)
    for b in range(B):
        W[b] = np.bincount(idx[b], minlength=n_chains)
    return W


def _ci(vals: np.ndarray) -> list | None:
    if vals.size == 0:
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def ratio_with_ci(num: np.ndarray, den: np.ndarray, W: np.ndarray) -> dict:
    """Candidate-weighted ratio sum(num)/sum(den) with clustered percentile CI."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    tot_n, tot_d = float(num.sum()), float(den.sum())
    bn = W @ num
    bd = W @ den
    valid = bd > 0
    reps = bn[valid] / bd[valid]
    chains_with = int((den > 0).sum())
    return {
        "numerator": tot_n,
        "denominator": tot_d,
        "estimate": (tot_n / tot_d) if tot_d > 0 else None,
        "ci95": _ci(reps),
        "bootstrap_valid": int(valid.sum()),
        "bootstrap_invalid_zero_denominator": int((~valid).sum()),
        "chains_with_rows": chains_with,
        "limited_interval": chains_with < LIMITED_MIN_CHAINS or tot_d < LIMITED_MIN_ROWS,
    }


def chain_equal_with_ci(num: np.ndarray, den: np.ndarray, W: np.ndarray) -> dict:
    """Mean over chains with den>0 of per-chain rates; bootstrap weights chains by multiplicity."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    has = den > 0
    r = np.zeros_like(num)
    r[has] = num[has] / den[has]
    est = float(r[has].mean()) if has.any() else None
    bw = W[:, has]
    tot = bw.sum(axis=1)
    valid = tot > 0
    reps = (bw @ r[has])[valid] / tot[valid]
    return {
        "chains_with_rows": int(has.sum()),
        "estimate": est,
        "ci95": _ci(reps),
        "bootstrap_invalid_zero_denominator": int((~valid).sum()),
        "limited_interval": int(has.sum()) < LIMITED_MIN_CHAINS,
        "scope": "restricted to chains with at least one defined row",
    }


def gap_with_ci(max_num: np.ndarray, arm_nums: np.ndarray, den: np.ndarray, W: np.ndarray) -> dict:
    """mean_c max_a Y  -  max_a mean_c Y on one shared support; arm_nums is (K, n_chains)."""
    max_num = np.asarray(max_num, dtype=float)
    arm_nums = np.asarray(arm_nums, dtype=float)
    den = np.asarray(den, dtype=float)
    D = float(den.sum())
    if D == 0:
        return {"denominator": 0, "estimate": None, "ci95": None}
    ub = float(max_num.sum()) / D
    arm_means = arm_nums.sum(axis=1) / D
    bd = W @ den
    valid = bd > 0
    bub = (W @ max_num)[valid] / bd[valid]
    barm = (W @ arm_nums.T)[valid] / bd[valid][:, None]
    gap_reps = bub - barm.max(axis=1)
    return {
        "denominator": D,
        "upper_bound_mean_of_per_candidate_max": ub,
        "fixed_arm_means": arm_means.tolist(),
        "best_fixed_arm_mean": float(arm_means.max()),
        "estimate": ub - float(arm_means.max()),
        "ci95": _ci(gap_reps),
        "bootstrap_invalid_zero_denominator": int((~valid).sum()),
        "definition": "mean over candidates of max_a Y minus max over arms of mean Y, same rows and weights",
    }


def chain_sums(chain_index: np.ndarray, values: np.ndarray, mask: np.ndarray, n_chains: int) -> tuple[np.ndarray, np.ndarray]:
    m = np.asarray(mask, dtype=bool)
    num = np.bincount(chain_index[m], weights=np.asarray(values, dtype=float)[m], minlength=n_chains)
    den = np.bincount(chain_index[m], minlength=n_chains).astype(float)
    return num, den


def best_of(values: list) -> int | None:
    """Available-action max with unknowns kept: any True -> 1, all known False -> 0, else None."""
    if any(v is True for v in values):
        return 1
    if values and all(v is False for v in values):
        return 0
    return None


def stats_summary(values: list) -> dict:
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return {"n": 0, "mean": None, "median": None, "p90": None, "max": None}
    a = np.asarray(vals)
    return {
        "n": len(vals),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "max": float(a.max()),
    }
