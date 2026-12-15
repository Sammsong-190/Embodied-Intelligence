"""Public-only Wide & Deep spatial + causal temporal PyTorch completion detector.

Strictly consumes only the public observation whitelist (no Oracle, no scene_obs,
no privileged physics/contacts/events). Output at boundary k depends strictly on
boundaries 0..k (100% causal for online K=10 deployment).
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from skill_handoff_3d.completion_features import PRIVILEGED_KEYS, _as_robot, pack_array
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

PT_FEATURE_VERSION = "public-v3-widedeep-spatial-temporal-pt2"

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
    """Extract strictly causal, strictly public tensors for one subtask segment."""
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
                blk["low_dim"],
                robot_dp,
                np.asarray([norm_rdp, norm_eedp], dtype=np.float64),
                v3_target,
                grip_col,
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


class TorchFeatureStandardizer:
    """Segment-weighted (1/N_s) per-feature standardizer fitted directly on padded tensors."""

    def __init__(self, stats: dict[str, torch.Tensor]):
        self.stats = stats

    @classmethod
    def fit_from_padded(cls, batch: dict[str, torch.Tensor], idx: torch.Tensor) -> "TorchFeatureStandardizer":
        mask = batch["mask"][idx]
        lengths = mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        w = (mask.float() / lengths).double()
        w_sum = w.sum()

        def _stat_flat(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x = t[idx].double()
            w3 = w.unsqueeze(-1)
            mu = (x * w3).sum(dim=(0, 1)) / w_sum
            var = (((x - mu[None, None, :]) ** 2) * w3).sum(dim=(0, 1)) / w_sum
            sd = torch.sqrt(var.clamp(min=0.0))
            sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)
            return mu.float(), sd.float()

        def _stat_chw(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x = t[idx].double()
            c_mean = x.mean(dim=(3, 4))
            c_sq = (x ** 2).mean(dim=(3, 4))
            w3 = w.unsqueeze(-1)
            mu = (c_mean * w3).sum(dim=(0, 1)) / w_sum
            ex2 = (c_sq * w3).sum(dim=(0, 1)) / w_sum
            var = (ex2 - mu ** 2).clamp(min=0.0)
            sd = torch.sqrt(var)
            sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)
            return mu.float(), sd.float()

        vis_m, vis_s = _stat_flat(batch["visual"])
        low_m, low_s = _stat_flat(batch["low_dim"])
        st_m, st_s = _stat_chw(batch["static_map"])
        gr_m, gr_s = _stat_chw(batch["gripper_map"])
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

    def transform_padded(self, batch: dict[str, torch.Tensor], idx: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        s = self.stats
        sl = (lambda x: x[idx]) if idx is not None else (lambda x: x)
        m = sl(batch["mask"])
        m_f = m.float()
        vis = ((sl(batch["visual"]) - s["vis_mean"][None, None, :]) / s["vis_scale"][None, None, :]) * m_f.unsqueeze(-1)
        low = ((sl(batch["low_dim"]) - s["low_mean"][None, None, :]) / s["low_scale"][None, None, :]) * m_f.unsqueeze(-1)
        st = ((sl(batch["static_map"]) - s["st_mean"][None, None, :, None, None]) / s["st_scale"][None, None, :, None, None]) * m_f[:, :, None, None, None]
        gr = ((sl(batch["gripper_map"]) - s["gr_mean"][None, None, :, None, None]) / s["gr_scale"][None, None, :, None, None]) * m_f[:, :, None, None, None]
        return {
            "visual": vis,
            "low_dim": low,
            "static_map": st,
            "gripper_map": gr,
            "lang": sl(batch["lang"]),
            "mask": m,
            "targets": sl(batch["targets"]),
        }

    def state_dict_cpu(self) -> dict[str, np.ndarray]:
        return {k: v.detach().cpu().numpy() for k, v in self.stats.items()}

    @classmethod
    def from_state_dict(cls, raw: dict[str, np.ndarray], device: torch.device) -> "TorchFeatureStandardizer":
        return cls({k: torch.from_numpy(np.asarray(v, dtype=np.float32)).to(device) for k, v in raw.items()})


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


class WideDeepSpatialTemporalNet(nn.Module):
    """Wide & Deep completion network with zero-initialized Deep residual."""

    def __init__(
        self,
        low_dim: int = 179,
        vis_dim: int = 3072,
        lang_dim: int = 23,
        hidden_dim: int = 64,
        dropout: float = 0.30,
        vis_dropout: float = 0.50,
        arch_mode: str = "widedeep_gru",
    ):
        super().__init__()
        if arch_mode not in ("wide_linear", "widedeep_mlp", "widedeep_gru"):
            raise ValueError(f"unsupported arch_mode: {arch_mode}")
        self.arch_mode = arch_mode
        self.low_dim = low_dim
        self.vis_dim = vis_dim
        self.lang_dim = lang_dim

        self.wide_drop_vis = nn.Dropout(0.30)
        self.wide_drop_other = nn.Dropout(0.15)
        wide_in = vis_dim + 9 * 64 + 9 * 16 + low_dim + lang_dim + (lang_dim * low_dim)
        self.wide_linear = nn.Linear(wide_in, 1)

        if arch_mode != "wide_linear":
            d_lang = 32
            self.lang_enc = nn.Sequential(
                nn.Linear(lang_dim, d_lang),
                nn.LayerNorm(d_lang),
                nn.SiLU(),
            )

            self.st_conv1 = nn.Conv2d(12, 20, kernel_size=3, padding=1)
            self.st_gn1 = nn.GroupNorm(4, 20)
            self.st_film1 = FiLM2d(d_lang, 20)
            self.st_conv2 = nn.Conv2d(20, 24, kernel_size=3, stride=2, padding=1)
            self.st_gn2 = nn.GroupNorm(4, 24)
            self.st_film2 = FiLM2d(d_lang, 24)
            self.st_head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(24 * 4 + 24, 48),
                nn.LayerNorm(48),
                nn.SiLU(),
            )

            self.gr_conv1 = nn.Conv2d(12, 16, kernel_size=3, padding=1)
            self.gr_gn1 = nn.GroupNorm(4, 16)
            self.gr_film1 = FiLM2d(d_lang, 16)
            self.gr_head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(16 * 4 + 16 + 16, 32),
                nn.LayerNorm(32),
                nn.SiLU(),
            )

            self.vis_drop = nn.Dropout(vis_dropout)
            self.vis_proj = nn.Linear(vis_dim, 32)
            self.vis_ln = nn.LayerNorm(32)
            self.vis_film = FiLM1d(d_lang, 32)

            self.low_fc1 = nn.Linear(low_dim, 64)
            self.low_ln1 = nn.LayerNorm(64)
            self.low_film1 = FiLM1d(d_lang, 64)
            self.low_head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(64, 48),
                nn.LayerNorm(48),
                nn.SiLU(),
            )

            fused_in = 48 + 32 + 32 + 48 + d_lang
            self.fuse_fc = nn.Linear(fused_in, hidden_dim)
            self.fuse_ln = nn.LayerNorm(hidden_dim)
            self.fuse_film = FiLM1d(d_lang, hidden_dim)
            self.fuse_drop = nn.Dropout(dropout)

            if arch_mode == "widedeep_gru":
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

            self.deep_out = nn.Linear(hidden_dim, 1)
            nn.init.zeros_(self.deep_out.weight)
            nn.init.zeros_(self.deep_out.bias)

    def param_groups(self, wide_wd: float, deep_wd: float) -> list[dict]:
        wide_decay, wide_no_decay, deep_decay, deep_no_decay = [], [], [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_bias_or_norm = name.endswith(".bias") or ("ln" in name) or ("gn" in name)
            if name.startswith("wide_linear"):
                (wide_no_decay if is_bias_or_norm else wide_decay).append(param)
            else:
                (deep_no_decay if is_bias_or_norm else deep_decay).append(param)
        groups = []
        if wide_decay:
            groups.append({"params": wide_decay, "weight_decay": float(wide_wd)})
        if wide_no_decay:
            groups.append({"params": wide_no_decay, "weight_decay": 0.0})
        if deep_decay:
            groups.append({"params": deep_decay, "weight_decay": float(deep_wd)})
        if deep_no_decay:
            groups.append({"params": deep_no_decay, "weight_decay": 0.0})
        return groups

    def forward(
        self,
        visual: torch.Tensor,
        static_map: torch.Tensor,
        gripper_map: torch.Tensor,
        low_dim: torch.Tensor,
        lang: torch.Tensor,
    ) -> torch.Tensor:
        B, L = visual.shape[:2]
        BL = B * L

        lang_rep = lang[:, None, :].expand(B, L, -1).reshape(BL, -1)
        vis_flat = self.wide_drop_vis(visual.reshape(BL, -1))
        st_rgb = self.wide_drop_other(static_map[:, :, :9].reshape(BL, -1))
        gr_rgb = self.wide_drop_other(gripper_map[:, :, :9].reshape(BL, -1))
        low_flat = low_dim.reshape(BL, -1)
        inter_ll = (lang_rep.unsqueeze(2) * low_flat.unsqueeze(1)).reshape(BL, -1)
        wide_feat = torch.cat([vis_flat, st_rgb, gr_rgb, low_flat, lang_rep, self.wide_drop_other(inter_ll)], dim=-1)
        wide_logits = self.wide_linear(wide_feat).reshape(B, L)

        if self.arch_mode == "wide_linear":
            return wide_logits

        lang_emb = self.lang_enc(lang_rep)

        xs = static_map.reshape(BL, 12, 8, 8)
        xs = F.silu(self.st_film1(self.st_gn1(self.st_conv1(xs)), lang_emb))
        xs = F.silu(self.st_film2(self.st_gn2(self.st_conv2(xs)), lang_emb))
        xs_quad = F.avg_pool2d(xs, kernel_size=2, stride=2).reshape(BL, -1)
        xs_max = xs.amax(dim=(2, 3))
        h_st = self.st_head(torch.cat([xs_quad, xs_max], dim=-1))

        xg = gripper_map.reshape(BL, 12, 4, 4)
        xg = F.silu(self.gr_film1(self.gr_gn1(self.gr_conv1(xg)), lang_emb))
        xg_ctr = xg[:, :, 1:3, 1:3].reshape(BL, -1)
        xg_avg = xg.mean(dim=(2, 3))
        xg_max = xg.amax(dim=(2, 3))
        h_gr = self.gr_head(torch.cat([xg_ctr, xg_avg, xg_max], dim=-1))

        xv = self.vis_proj(self.vis_drop(visual.reshape(BL, -1)))
        h_vis = F.silu(self.vis_film(self.vis_ln(xv), lang_emb))

        xl = self.low_fc1(low_flat)
        xl = F.silu(self.low_film1(self.low_ln1(xl), lang_emb))
        h_low = self.low_head(xl)

        fused = torch.cat([h_st, h_gr, h_vis, h_low, lang_emb], dim=-1)
        h = F.silu(self.fuse_film(self.fuse_ln(self.fuse_fc(fused)), lang_emb))
        h = self.fuse_drop(h).reshape(B, L, -1)

        if self.arch_mode == "widedeep_gru":
            gru_out, _ = self.gru(h)
            h = self.post_ln(h + self.post_drop(gru_out))
        else:
            h = self.post_ln(h + self.mlp_block(h))

        deep_logits = self.deep_out(h).squeeze(-1)
        return wide_logits + deep_logits


def compute_segment_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    loss_mode: str = "bce",
    neg_max_weight: float = 0.0,
    pos_max_weight: float = 0.0,
    label_smoothing: float = 0.02,
    lse_beta: float = 4.0,
) -> torch.Tensor:
    """Segment-equal-weighted BCE with label smoothing + optional minimax first-trigger terms."""
    eps = float(label_smoothing)
    smooth_y = targets * (1.0 - 2.0 * eps) + eps
    per_tok = F.binary_cross_entropy_with_logits(logits, smooth_y, reduction="none") * mask.float()
    lengths = mask.float().sum(dim=1).clamp(min=1.0)
    seg_bce = (per_tok.sum(dim=1) / lengths).mean()

    if loss_mode == "bce" or (neg_max_weight <= 0.0 and pos_max_weight <= 0.0):
        return seg_bce

    total = seg_bce

    if neg_max_weight > 0.0:
        neg_mask = mask & (targets < 0.5)
        has_neg = neg_mask.any(dim=1)
        if has_neg.any():
            neg_logits = logits[has_neg].masked_fill(~neg_mask[has_neg], -1e4)
            hard_max = neg_logits.max(dim=1).values
            smooth_max = torch.logsumexp(neg_logits * lse_beta, dim=1) / lse_beta
            worst_neg = 0.5 * (hard_max + smooth_max)
            neg_t = torch.full_like(worst_neg, eps)
            loss_neg = F.binary_cross_entropy_with_logits(worst_neg, neg_t).mean()
            total = total + float(neg_max_weight) * loss_neg

    if pos_max_weight > 0.0:
        pos_mask = mask & (targets > 0.5)
        has_pos = pos_mask.any(dim=1)
        if has_pos.any():
            pos_logits = logits[has_pos].masked_fill(~pos_mask[has_pos], -1e4)
            best_pos = pos_logits.max(dim=1).values
            pos_t = torch.full_like(best_pos, 1.0 - eps)
            loss_pos = F.binary_cross_entropy_with_logits(best_pos, pos_t).mean()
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
    std: TorchFeatureStandardizer,
    sample_segments_rows: list[list[dict]],
    device: torch.device,
) -> dict:
    """Verify (1) privileged-column deletion/shuffle invariance = 0.0 and (2) strict causality <= 1e-6."""
    model.eval()
    rng = np.random.default_rng(0)

    def _predict_rows(rows_list: list[list[dict]]) -> list[np.ndarray]:
        feats = [extract_segment_public_features(r) for r in rows_list]
        raw_b = collate_segments(feats, None, device)
        norm_b = std.transform_padded(raw_b)
        with torch.no_grad():
            probs = torch.sigmoid(
                model(norm_b["visual"], norm_b["static_map"], norm_b["gripper_map"], norm_b["low_dim"], norm_b["lang"])
            ).cpu().numpy()
        return [probs[i, : len(r)] for i, r in enumerate(rows_list)]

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

    causal_max_diff = 0.0
    causal_checks = 0
    for rows in orig_segs:
        L = len(rows)
        if L < 3:
            continue
        cut = L // 2
        ref_single = _predict_rows([rows])[0]
        prefix_p = _predict_rows([rows[:cut]])[0]
        diff_trunc = float(np.max(np.abs(ref_single[:cut] - prefix_p)))
        corrupted = copy.deepcopy(rows)
        for j in range(cut, L):
            corrupted[j]["robot_obs"] = pack_array(rng.normal(size=15), np.float32)
            corrupted[j]["actions"] = pack_array(rng.normal(size=(10, 7)), np.float32)
            corrupted[j]["feat"] = pack_array(rng.normal(size=1024), np.float32)
            corrupted[j]["static_grid_t"] = pack_array(rng.uniform(size=STATIC_DIM), np.float32)
            corrupted[j]["gripper_grid_t"] = pack_array(rng.uniform(size=GRIPPER_DIM), np.float32)
        corrupt_p = _predict_rows([corrupted])[0]
        diff_corrupt = float(np.max(np.abs(ref_single[:cut] - corrupt_p[:cut])))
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
