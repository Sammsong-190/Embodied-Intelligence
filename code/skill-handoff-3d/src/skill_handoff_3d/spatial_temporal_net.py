"""Public-only spatial + causal temporal PyTorch completion detector.

Strictly consumes only the public observation whitelist (no Oracle, no scene_obs,
no privileged physics/contacts/events). Output at boundary k depends strictly on
boundaries 0..k (100% causal for online K=10 deployment).
"""

from __future__ import annotations

import copy
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from skill_handoff_3d.completion_features import PRIVILEGED_KEYS, _as_robot
from skill_handoff_3d.completion_features_v2 import ZERO_NORM_EPS
from skill_handoff_3d.spatial_rgb_features import (
    GRIPPER_DIM,
    GRIPPER_GRID_SHAPE,
    STATIC_DIM,
    STATIC_GRID_SHAPE,
    TARGET_COLOR_INDEX,
    _color_maps,
    compute_v3_target_scalars,
    extract_spatial_blocks,
)

PT_FEATURE_VERSION = "public-v3-spatial-temporal-pt1"

PUBLIC_WHITELIST = (
    "feat",
    "feat0",
    "feat_prev",
    "has_prev_boundary_delta",
    "robot_obs",
    "robot_obs_0",
    "actions",
    "t",
    "lang_text",
    "static_grid_t",
    "static_grid_0",
    "static_grid_prev",
    "gripper_grid_t",
    "gripper_grid_0",
    "gripper_grid_prev",
)

DEV_LED_IDX = 19
DEV_BULB_IDX = 20


def _public_only_row(row: dict) -> dict:
    return {k: row[k] for k in PUBLIC_WHITELIST}


def _target_activation_map(lang_vec: np.ndarray, grid_hw3: np.ndarray) -> np.ndarray:
    """Return a single-channel HxW map focused on the instructed visual target."""
    cmaps = _color_maps(grid_hw3)
    for cname, idx in TARGET_COLOR_INDEX.items():
        if float(lang_vec[idx]) > 0.5:
            return cmaps[cname]
    if float(lang_vec[DEV_LED_IDX]) > 0.5:
        return cmaps["green"]
    if float(lang_vec[DEV_BULB_IDX]) > 0.5:
        return cmaps["yellow"]
    # For non-color-specific tasks (drawer, slider, stack/unstack, place), use luminance/saturation proxy
    return np.mean(grid_hw3, axis=-1)


def _gripper_color_scalars(
    g_t: np.ndarray,
    g_0: np.ndarray,
    g_prev: np.ndarray,
    lang_vec: np.ndarray,
    has_prev: bool,
) -> np.ndarray:
    """Extract wrist-camera 4x4 color & center-2x2 occupancy scalars (28 dims)."""
    gt = g_t.astype(np.float64).reshape(GRIPPER_GRID_SHAPE)
    g0 = g_0.astype(np.float64).reshape(GRIPPER_GRID_SHAPE)
    gp = g_prev.astype(np.float64).reshape(GRIPPER_GRID_SHAPE) if has_prev else gt

    cm_t = _color_maps(gt)
    cm_0 = _color_maps(g0)
    cm_p = _color_maps(gp)

    def _summarize(m_t: np.ndarray, m_0: np.ndarray, m_p: np.ndarray) -> list[float]:
        full_t = float(m_t.mean())
        full_0 = float(m_0.mean())
        full_p = float(m_p.mean())
        ctr_t = float(m_t[1:3, 1:3].mean())
        ctr_0 = float(m_0[1:3, 1:3].mean())
        ctr_p = float(m_p[1:3, 1:3].mean())
        ratio_t = ctr_t / (full_t + ZERO_NORM_EPS) if full_t > ZERO_NORM_EPS else 0.0
        return [
            full_t,
            full_t - full_0,
            (full_t - full_p) if has_prev else 0.0,
            ctr_t,
            ctr_t - ctr_0,
            (ctr_t - ctr_p) if has_prev else 0.0,
            ratio_t,
        ]

    vals: list[float] = []
    for cname in ("red", "blue", "pink"):
        vals.extend(_summarize(cm_t[cname], cm_0[cname], cm_p[cname]))

    targ_t = _target_activation_map(lang_vec, gt)
    targ_0 = _target_activation_map(lang_vec, g0)
    targ_p = _target_activation_map(lang_vec, gp)
    vals.extend(_summarize(targ_t, targ_0, targ_p))
    out = np.asarray(vals, dtype=np.float64)
    if out.shape != (28,) or not np.isfinite(out).all():
        raise RuntimeError(f"invalid gripper color scalars: {out.shape}")
    return out


def extract_segment_public_features(rows: list[dict]) -> dict[str, np.ndarray]:
    """Extract strictly causal, strictly public tensors for one subtask segment.

    Returns dict of float32 arrays of leading length L = len(rows):
      - visual:      [L, 3072]
      - static_map:  [L, 12, 8, 8]
      - gripper_map: [L, 12, 4, 4]
      - low_dim:     [L, 174]
      - lang:        [23]
    """
    if not rows:
        raise RuntimeError("empty segment rows")

    vis_list, st_list, gr_list, low_list = [], [], [], []
    prev_robot: np.ndarray | None = None
    lang_ref: np.ndarray | None = None

    for i, raw_row in enumerate(rows):
        row = _public_only_row(raw_row)
        has_prev = bool(row["has_prev_boundary_delta"])
        if has_prev != (i > 0):
            raise RuntimeError(f"causal history flag mismatch at idx {i}: {has_prev}")

        blk = extract_spatial_blocks(row)
        lang_vec = blk["lang_vec"]
        if lang_ref is None:
            lang_ref = lang_vec.copy()

        # Reconstruct exact static & gripper grids from spatial_grid block
        sg = blk["spatial_grid"]
        st = sg[:STATIC_DIM]
        sd0 = sg[STATIC_DIM : 2 * STATIC_DIM]
        sdp = sg[2 * STATIC_DIM : 3 * STATIC_DIM]
        s0 = st - sd0
        sp = (st - sdp) if has_prev else st

        gt = sg[3 * STATIC_DIM : 3 * STATIC_DIM + GRIPPER_DIM]
        gd0 = sg[3 * STATIC_DIM + GRIPPER_DIM : 3 * STATIC_DIM + 2 * GRIPPER_DIM]
        gdp = sg[3 * STATIC_DIM + 2 * GRIPPER_DIM : 3 * STATIC_DIM + 3 * GRIPPER_DIM]
        g0 = gt - gd0
        gp = (gt - gdp) if has_prev else gt

        st_hw = st.reshape(STATIC_GRID_SHAPE)
        s0_hw = s0.reshape(STATIC_GRID_SHAPE)
        sp_hw = sp.reshape(STATIC_GRID_SHAPE)
        sd0_hw = sd0.reshape(STATIC_GRID_SHAPE)
        sdp_hw = sdp.reshape(STATIC_GRID_SHAPE) if has_prev else np.zeros(STATIC_GRID_SHAPE, dtype=np.float64)

        st_targ = _target_activation_map(lang_vec, st_hw)
        s0_targ = _target_activation_map(lang_vec, s0_hw)
        sp_targ = _target_activation_map(lang_vec, sp_hw)
        st_targ_d0 = st_targ - s0_targ
        st_targ_dp = (st_targ - sp_targ) if has_prev else np.zeros((8, 8), dtype=np.float64)

        static_12 = np.concatenate(
            [
                np.transpose(st_hw, (2, 0, 1)),
                np.transpose(sd0_hw, (2, 0, 1)),
                np.transpose(sdp_hw, (2, 0, 1)),
                st_targ[None, :, :],
                st_targ_d0[None, :, :],
                st_targ_dp[None, :, :],
            ],
            axis=0,
        ).astype(np.float32)

        gt_hw = gt.reshape(GRIPPER_GRID_SHAPE)
        g0_hw = g0.reshape(GRIPPER_GRID_SHAPE)
        gp_hw = gp.reshape(GRIPPER_GRID_SHAPE)
        gd0_hw = gd0.reshape(GRIPPER_GRID_SHAPE)
        gdp_hw = gdp.reshape(GRIPPER_GRID_SHAPE) if has_prev else np.zeros(GRIPPER_GRID_SHAPE, dtype=np.float64)

        gt_targ = _target_activation_map(lang_vec, gt_hw)
        g0_targ = _target_activation_map(lang_vec, g0_hw)
        gp_targ = _target_activation_map(lang_vec, gp_hw)
        gt_targ_d0 = gt_targ - g0_targ
        gt_targ_dp = (gt_targ - gp_targ) if has_prev else np.zeros((4, 4), dtype=np.float64)

        gripper_12 = np.concatenate(
            [
                np.transpose(gt_hw, (2, 0, 1)),
                np.transpose(gd0_hw, (2, 0, 1)),
                np.transpose(gdp_hw, (2, 0, 1)),
                gt_targ[None, :, :],
                gt_targ_d0[None, :, :],
                gt_targ_dp[None, :, :],
            ],
            axis=0,
        ).astype(np.float32)

        # Strictly causal robot_delta_prev (zeros at i=0)
        robot_t = _as_robot(row["robot_obs"])
        if has_prev and prev_robot is not None:
            robot_dp = robot_t - prev_robot
            norm_rdp = float(np.linalg.norm(robot_dp))
            norm_eedp = float(np.linalg.norm(robot_dp[:3])) if robot_dp.shape[0] >= 3 else 0.0
        else:
            robot_dp = np.zeros_like(robot_t)
            norm_rdp = 0.0
            norm_eedp = 0.0
        prev_robot = robot_t

        v3_target = compute_v3_target_scalars(st, s0, sp, lang_vec, has_prev)
        grip_col = _gripper_color_scalars(gt, g0, gp, lang_vec, has_prev)

        low_vec = np.concatenate(
            [
                blk["low_dim"],  # 104
                robot_dp,        # 15
                np.asarray([norm_rdp, norm_eedp], dtype=np.float64),  # 2
                v3_target,       # 25
                grip_col,        # 28
            ]
        ).astype(np.float32)

        vis_list.append(blk["visual"].astype(np.float32))
        st_list.append(static_12)
        gr_list.append(gripper_12)
        low_list.append(low_vec)

    out = {
        "visual": np.stack(vis_list, axis=0),
        "static_map": np.stack(st_list, axis=0),
        "gripper_map": np.stack(gr_list, axis=0),
        "low_dim": np.stack(low_list, axis=0),
        "lang": lang_ref.astype(np.float32),
    }
    for k, arr in out.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite public tensor in {k}")
    return out


class FeatureStandardizer:
    """Segment-weighted (1/N_s) per-feature standardizer fitted strictly on training segments."""

    def __init__(self, stats: dict[str, np.ndarray]):
        self.stats = {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}

    @classmethod
    def fit(cls, seg_feats: list[dict[str, np.ndarray]]) -> "FeatureStandardizer":
        weights = np.concatenate([np.full(f["visual"].shape[0], 1.0 / f["visual"].shape[0], dtype=np.float64) for f in seg_feats])
        w_sum = float(weights.sum())

        def _wstat_flat(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            a = arr.astype(np.float64, copy=False)
            mu = (a * weights[:, None]).sum(axis=0) / w_sum
            var = (((a - mu[None, :]) ** 2) * weights[:, None]).sum(axis=0) / w_sum
            sd = np.sqrt(np.maximum(var, 0.0))
            sd = np.where(sd < 1e-6, 1.0, sd)
            return mu.astype(np.float32), sd.astype(np.float32)

        def _wstat_chw(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # arr: [N, C, H, W] -> per-channel mean/std
            a = arr.astype(np.float64, copy=False)
            c_mean = a.mean(axis=(2, 3))  # [N, C]
            c_sq = (a ** 2).mean(axis=(2, 3))
            mu = (c_mean * weights[:, None]).sum(axis=0) / w_sum
            ex2 = (c_sq * weights[:, None]).sum(axis=0) / w_sum
            var = np.maximum(ex2 - mu ** 2, 0.0)
            sd = np.sqrt(var)
            sd = np.where(sd < 1e-6, 1.0, sd)
            return mu.astype(np.float32), sd.astype(np.float32)

        vis_all = np.concatenate([f["visual"] for f in seg_feats], axis=0)
        low_all = np.concatenate([f["low_dim"] for f in seg_feats], axis=0)
        st_all = np.concatenate([f["static_map"] for f in seg_feats], axis=0)
        gr_all = np.concatenate([f["gripper_map"] for f in seg_feats], axis=0)

        vis_m, vis_s = _wstat_flat(vis_all)
        low_m, low_s = _wstat_flat(low_all)
        st_m, st_s = _wstat_chw(st_all)
        gr_m, gr_s = _wstat_chw(gr_all)
        return cls(
            {
                "vis_mean": vis_m,
                "vis_scale": vis_s,
                "low_mean": low_m,
                "low_scale": low_s,
                "st_mean": st_m,
                "st_scale": st_s,
                "gr_mean": gr_m,
                "gr_scale": gr_s,
            }
        )

    def transform_segment(self, feat: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        s = self.stats
        return {
            "visual": (feat["visual"] - s["vis_mean"][None, :]) / s["vis_scale"][None, :],
            "low_dim": (feat["low_dim"] - s["low_mean"][None, :]) / s["low_scale"][None, :],
            "static_map": (feat["static_map"] - s["st_mean"][None, :, None, None]) / s["st_scale"][None, :, None, None],
            "gripper_map": (feat["gripper_map"] - s["gr_mean"][None, :, None, None]) / s["gr_scale"][None, :, None, None],
            "lang": feat["lang"],
        }


class FiLM2d(nn.Module):
    def __init__(self, lang_dim: int, channels: int):
        super().__init__()
        self.proj = nn.Linear(lang_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, lang_emb: torch.Tensor) -> torch.Tensor:
        gb = self.proj(lang_emb)
        gamma, beta = gb.chunk(2, dim=-1)
        return x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


class FiLM1d(nn.Module):
    def __init__(self, lang_dim: int, features: int):
        super().__init__()
        self.proj = nn.Linear(lang_dim, features * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, lang_emb: torch.Tensor) -> torch.Tensor:
        gb = self.proj(lang_emb)
        gamma, beta = gb.chunk(2, dim=-1)
        return x * (1.0 + gamma) + beta


class SpatialTemporalCompletionNet(nn.Module):
    """Language-FiLM Spatial CNN + Bottleneck Florence + Proprioception + Causal GRU/MLP."""

    def __init__(
        self,
        low_dim: int = 174,
        vis_dim: int = 3072,
        lang_dim: int = 23,
        hidden_dim: int = 128,
        dropout: float = 0.25,
        vis_dropout: float = 0.45,
        temporal_mode: str = "gru",
    ):
        super().__init__()
        if temporal_mode not in ("mlp", "gru"):
            raise ValueError(f"unsupported temporal_mode: {temporal_mode}")
        self.temporal_mode = temporal_mode
        self.lang_dim = lang_dim

        d_lang = 48
        self.lang_enc = nn.Sequential(
            nn.Linear(lang_dim, d_lang),
            nn.LayerNorm(d_lang),
            nn.SiLU(),
        )

        # Static 8x8 spatial branch (preserves 2x2 quadrant layout + global max)
        self.st_conv1 = nn.Conv2d(12, 24, kernel_size=3, padding=1)
        self.st_gn1 = nn.GroupNorm(4, 24)
        self.st_film1 = FiLM2d(d_lang, 24)
        self.st_conv2 = nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1)  # 8x8 -> 4x4
        self.st_gn2 = nn.GroupNorm(4, 32)
        self.st_film2 = FiLM2d(d_lang, 32)
        self.st_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(32 * 4 + 32, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )

        # Gripper 4x4 spatial branch (preserves center 2x2 + global avg + global max)
        self.gr_conv1 = nn.Conv2d(12, 24, kernel_size=3, padding=1)
        self.gr_gn1 = nn.GroupNorm(4, 24)
        self.gr_film1 = FiLM2d(d_lang, 24)
        self.gr_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(24 * 4 + 24 + 24, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
        )

        # Florence-2 bottleneck branch (heavy input dropout to prevent memorization)
        self.vis_drop = nn.Dropout(vis_dropout)
        self.vis_proj = nn.Linear(vis_dim, 64)
        self.vis_ln = nn.LayerNorm(64)
        self.vis_film = FiLM1d(d_lang, 64)

        # Low-dim proprioception + action + spatial/gripper/target scalars
        self.low_fc1 = nn.Linear(low_dim, 96)
        self.low_ln1 = nn.LayerNorm(96)
        self.low_film1 = FiLM1d(d_lang, 96)
        self.low_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )

        fused_in = 64 + 48 + 64 + 64 + d_lang
        self.fuse_fc = nn.Linear(fused_in, hidden_dim)
        self.fuse_ln = nn.LayerNorm(hidden_dim)
        self.fuse_film = FiLM1d(d_lang, hidden_dim)
        self.fuse_drop = nn.Dropout(dropout)

        if temporal_mode == "gru":
            self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=False)
            self.post_ln = nn.LayerNorm(hidden_dim)
            self.post_drop = nn.Dropout(dropout)
        else:
            self.mlp_block = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.post_ln = nn.LayerNorm(hidden_dim)

        self.out_head = nn.Linear(hidden_dim, 1)
        self.lang_bias = nn.Linear(lang_dim, 1)
        nn.init.zeros_(self.lang_bias.weight)
        nn.init.zeros_(self.lang_bias.bias)

    def forward(
        self,
        visual: torch.Tensor,       # [B, L, 3072]
        static_map: torch.Tensor,   # [B, L, 12, 8, 8]
        gripper_map: torch.Tensor,  # [B, L, 12, 4, 4]
        low_dim: torch.Tensor,      # [B, L, D_low]
        lang: torch.Tensor,         # [B, 23]
    ) -> torch.Tensor:
        B, L = visual.shape[:2]
        BL = B * L

        lang_rep = lang[:, None, :].expand(B, L, -1).reshape(BL, -1)
        lang_emb = self.lang_enc(lang_rep)

        # Static CNN
        xs = static_map.reshape(BL, 12, 8, 8)
        xs = F.silu(self.st_film1(self.st_gn1(self.st_conv1(xs)), lang_emb))
        xs = F.silu(self.st_film2(self.st_gn2(self.st_conv2(xs)), lang_emb))  # [BL, 32, 4, 4]
        xs_quad = F.avg_pool2d(xs, kernel_size=2, stride=2).reshape(BL, -1)   # [BL, 128]
        xs_max = xs.amax(dim=(2, 3))                                          # [BL, 32]
        h_st = self.st_head(torch.cat([xs_quad, xs_max], dim=-1))

        # Gripper CNN
        xg = gripper_map.reshape(BL, 12, 4, 4)
        xg = F.silu(self.gr_film1(self.gr_gn1(self.gr_conv1(xg)), lang_emb))  # [BL, 24, 4, 4]
        xg_ctr = xg[:, :, 1:3, 1:3].reshape(BL, -1)                           # [BL, 96]
        xg_avg = xg.mean(dim=(2, 3))                                          # [BL, 24]
        xg_max = xg.amax(dim=(2, 3))                                          # [BL, 24]
        h_gr = self.gr_head(torch.cat([xg_ctr, xg_avg, xg_max], dim=-1))

        # Florence visual bottleneck
        xv = self.vis_proj(self.vis_drop(visual.reshape(BL, -1)))
        h_vis = F.silu(self.vis_film(self.vis_ln(xv), lang_emb))

        # Low-dim proprioception + spatial scalars
        xl = self.low_fc1(low_dim.reshape(BL, -1))
        xl = F.silu(self.low_film1(self.low_ln1(xl), lang_emb))
        h_low = self.low_head(xl)

        # Fuse
        fused = torch.cat([h_st, h_gr, h_vis, h_low, lang_emb], dim=-1)
        h = F.silu(self.fuse_film(self.fuse_ln(self.fuse_fc(fused)), lang_emb))
        h = self.fuse_drop(h).reshape(B, L, -1)

        # Strictly causal temporal aggregation (or single-step residual MLP)
        if self.temporal_mode == "gru":
            gru_out, _ = self.gru(h)
            h = self.post_ln(h + self.post_drop(gru_out))
        else:
            h = self.post_ln(h + self.mlp_block(h))

        logits = self.out_head(h).squeeze(-1) + self.lang_bias(lang)  # [B, L]
        return logits


def compute_segment_loss(
    logits: torch.Tensor,   # [B, L]
    targets: torch.Tensor,  # [B, L] float {0, 1}
    mask: torch.Tensor,     # [B, L] bool (True for valid boundaries)
    loss_mode: str = "bce",
    neg_max_weight: float = 0.0,
    pos_max_weight: float = 0.0,
    lse_beta: float = 4.0,
) -> torch.Tensor:
    """Segment-equal-weighted BCE + optional exact segment-level minimax first-trigger terms."""
    # Exact 1/N_s segment-weighted BCE
    per_tok = F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * mask.float()
    lengths = mask.float().sum(dim=1).clamp(min=1.0)
    seg_bce = (per_tok.sum(dim=1) / lengths).mean()

    if loss_mode == "bce" or (neg_max_weight <= 0.0 and pos_max_weight <= 0.0):
        return seg_bce

    total = seg_bce

    # Worst-negative boundary loss per segment: suppresses isolated false-switch spikes before t_b1
    if neg_max_weight > 0.0:
        neg_mask = mask & (targets < 0.5)
        has_neg = neg_mask.any(dim=1)
        if has_neg.any():
            neg_logits = logits[has_neg].masked_fill(~neg_mask[has_neg], -1e4)
            hard_max = neg_logits.max(dim=1).values
            smooth_max = torch.logsumexp(neg_logits * lse_beta, dim=1) / lse_beta
            worst_neg = 0.5 * (hard_max + smooth_max)
            loss_neg = F.binary_cross_entropy_with_logits(worst_neg, torch.zeros_like(worst_neg)).mean()
            total = total + float(neg_max_weight) * loss_neg

    # Best-positive boundary loss per segment: ensures at least one boundary in {t_b1, t_b2} fires cleanly
    if pos_max_weight > 0.0:
        pos_mask = mask & (targets > 0.5)
        has_pos = pos_mask.any(dim=1)
        if has_pos.any():
            pos_logits = logits[has_pos].masked_fill(~pos_mask[has_pos], -1e4)
            best_pos = pos_logits.max(dim=1).values
            loss_pos = F.binary_cross_entropy_with_logits(best_pos, torch.ones_like(best_pos)).mean()
            total = total + float(pos_max_weight) * loss_pos

    return total


def collate_segments(
    seg_feats: list[dict[str, np.ndarray]],
    seg_targets: list[np.ndarray] | None,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Pad variable-length segments into dense batch tensors on target device."""
    B = len(seg_feats)
    max_len = max(f["visual"].shape[0] for f in seg_feats)
    vis_dim = seg_feats[0]["visual"].shape[1]
    low_dim = seg_feats[0]["low_dim"].shape[1]
    lang_dim = seg_feats[0]["lang"].shape[0]

    visual = np.zeros((B, max_len, vis_dim), dtype=np.float32)
    static_map = np.zeros((B, max_len, 12, 8, 8), dtype=np.float32)
    gripper_map = np.zeros((B, max_len, 12, 4, 4), dtype=np.float32)
    low_dim_arr = np.zeros((B, max_len, low_dim), dtype=np.float32)
    lang = np.zeros((B, lang_dim), dtype=np.float32)
    mask = np.zeros((B, max_len), dtype=bool)
    targets = np.zeros((B, max_len), dtype=np.float32)

    for i, f in enumerate(seg_feats):
        L = f["visual"].shape[0]
        visual[i, :L] = f["visual"]
        static_map[i, :L] = f["static_map"]
        gripper_map[i, :L] = f["gripper_map"]
        low_dim_arr[i, :L] = f["low_dim"]
        lang[i] = f["lang"]
        mask[i, :L] = True
        if seg_targets is not None:
            targets[i, :L] = seg_targets[i]

    return {
        "visual": torch.from_numpy(visual).to(device),
        "static_map": torch.from_numpy(static_map).to(device),
        "gripper_map": torch.from_numpy(gripper_map).to(device),
        "low_dim": torch.from_numpy(low_dim_arr).to(device),
        "lang": torch.from_numpy(lang).to(device),
        "mask": torch.from_numpy(mask).to(device),
        "targets": torch.from_numpy(targets).to(device),
    }


def verify_causality_and_invariance(
    model: nn.Module,
    std: FeatureStandardizer,
    sample_segments_rows: list[list[dict]],
    device: torch.device,
) -> dict:
    """Verify (1) privileged-column deletion/shuffle invariance = 0.0 and (2) strict causality = 0.0."""
    model.eval()
    rng = np.random.default_rng(0)

    def _predict_rows(rows_list: list[list[dict]]) -> list[np.ndarray]:
        feats = [std.transform_segment(extract_segment_public_features(r)) for r in rows_list]
        batch = collate_segments(feats, None, device)
        with torch.no_grad():
            probs = torch.sigmoid(
                model(batch["visual"], batch["static_map"], batch["gripper_map"], batch["low_dim"], batch["lang"])
            ).cpu().numpy()
        return [probs[i, : len(r)] for i, r in enumerate(rows_list)]

    # 1. Privileged deletion & shuffling invariance
    orig_segs, del_segs, shuf_segs = [], [], []
    for rows in sample_segments_rows:
        o_rows, d_rows, s_rows = [], [], []
        for row in rows:
            o = dict(row)
            for key in PRIVILEGED_KEYS:
                if key not in o:
                    o[key] = 0 if key == "y" else (False if key == "oracle" else {"marker": key})
            d = {k: v for k, v in o.items() if k not in PRIVILEGED_KEYS}
            s = dict(o)
            s["oracle"] = 1 - int(bool(o.get("oracle")))
            s["scene_obs"] = rng.normal(size=24).tolist()
            s["events"] = {"achieved_tasks": ["fake"], "gripper": 99}
            s["physics"] = {"warmStartingFactor": 0.0}
            s["contacts"] = [{"body_name": "shuffled"}]
            s["privileged"] = {"scene_obs_sha256": "0" * 64}
            s["y"] = 1 - int(o.get("y", 0))
            o_rows.append(o)
            d_rows.append(d)
            s_rows.append(s)
        orig_segs.append(o_rows)
        del_segs.append(d_rows)
        shuf_segs.append(s_rows)

    p_orig = _predict_rows(orig_segs)
    p_del = _predict_rows(del_segs)
    p_shuf = _predict_rows(shuf_segs)
    priv_diff = float(
        max(
            max(float(np.max(np.abs(a - b))) for a, b in zip(p_orig, p_del)),
            max(float(np.max(np.abs(a - c))) for a, c in zip(p_orig, p_shuf)),
        )
    )

    # 2. Strict causality check: truncate & corrupt future steps > k, assert prefix 0..k unchanged
    causal_max_diff = 0.0
    causal_checks = 0
    for rows, ref_p in zip(orig_segs, p_orig):
        L = len(rows)
        if L < 3:
            continue
        cut = L // 2
        # Check prefix-only inference equals full-sequence inference at 0..cut-1
        prefix_p = _predict_rows([rows[:cut]])[0]
        diff_trunc = float(np.max(np.abs(ref_p[:cut] - prefix_p)))
        # Check corrupting future rows [cut:] does not alter 0..cut-1
        corrupted = copy.deepcopy(rows)
        from skill_handoff_3d.completion_features import pack_array
        for j in range(cut, L):
            corrupted[j]["robot_obs"] = pack_array(rng.normal(size=15), np.float32)
            corrupted[j]["actions"] = pack_array(rng.normal(size=(10, 7)), np.float32)
            corrupted[j]["feat"] = pack_array(rng.normal(size=1024), np.float32)
            corrupted[j]["static_grid_t"] = pack_array(rng.uniform(size=STATIC_DIM), np.float32)
            corrupted[j]["gripper_grid_t"] = pack_array(rng.uniform(size=GRIPPER_DIM), np.float32)
        corrupt_p = _predict_rows([corrupted])[0]
        diff_corrupt = float(np.max(np.abs(ref_p[:cut] - corrupt_p[:cut])))
        causal_max_diff = max(causal_max_diff, diff_trunc, diff_corrupt)
        causal_checks += 1

    return {
        "n_segments": len(sample_segments_rows),
        "n_rows": sum(len(r) for r in sample_segments_rows),
        "privileged_max_abs_diff": priv_diff,
        "causal_checks": causal_checks,
        "causal_max_abs_diff": causal_max_diff,
        "passed": bool(priv_diff == 0.0 and causal_checks > 0 and causal_max_diff <= 1e-6),
    }
