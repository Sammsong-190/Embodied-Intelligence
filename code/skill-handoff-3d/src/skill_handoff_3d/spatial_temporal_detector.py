"""Frozen ensemble inference using public observations and causal prefix replay."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from skill_handoff_3d.spatial_temporal_net import (
    PT_FEATURE_VERSION, PUBLIC_WHITELIST, TorchFeatureStandardizer,
    WideDeepSpatialTemporalNet, collate_segments, extract_segment_public_features,
)


class OnlineSpatialTemporalDetector:
    """Reset for each subtask, then supply each K=10 boundary exactly once.

    Prefix replay intentionally uses the same feature extraction and forward path
    as offline inference. No hidden-state cache or future rows are consumed.
    """

    def __init__(self, models, standardizer, tau: float, device: str = 'cpu'):
        self.device = torch.device(device)
        self.models = [model.to(self.device).eval() for model in models]
        self.standardizer = TorchFeatureStandardizer({
            k: v.to(self.device) for k, v in standardizer.stats.items()
        })
        self.tau = float(tau)
        self.reset()

    @classmethod
    def load(cls, path: Path, device: str = 'cpu'):
        payload = torch.load(path, map_location='cpu')
        if payload['feature_version'] != PT_FEATURE_VERSION or payload['K'] != 10 or payload['m'] != 1:
            raise RuntimeError('unsupported frozen detector contract')
        models = []
        if len(payload['state_dicts']) != 3:
            raise RuntimeError('frozen detector must contain three seed models')
        for state in payload['state_dicts']:
            model = WideDeepSpatialTemporalNet(**payload['model_kwargs'])
            model.load_state_dict(state, strict=True)
            models.append(model)
        std = TorchFeatureStandardizer({k: v.float() for k, v in payload['standardizer'].items()})
        return cls(models, std, payload['tau_final'], device)

    def reset(self):
        self.rows = []
        self.triggered = False

    def predict_rows(self, rows: list[dict]) -> np.ndarray:
        features = extract_segment_public_features(rows)
        batch = self.standardizer.transform_padded(collate_segments([features], None, self.device))
        with torch.inference_mode():
            parts = [torch.sigmoid(model(
                batch['visual'], batch['static_map'], batch['gripper_map'],
                batch['low_dim'], batch['lang'],
            ))[0, :len(rows)].cpu().numpy() for model in self.models]
        scores = np.mean(np.stack(parts), axis=0, dtype=np.float64)
        if not np.isfinite(scores).all():
            raise RuntimeError('non-finite frozen detector output')
        return scores

    def step(self, row: dict) -> dict:
        public = {k: copy.deepcopy(row[k]) for k in PUBLIC_WHITELIST}
        t = int(public['t'])
        if t < 10 or t > 360 or t % 10 or (not self.rows and t != 10) or (self.rows and t != int(self.rows[-1]['t']) + 10):
            raise RuntimeError('step must advance one K=10 boundary, reset at each subtask')
        if self.rows and public['lang_text'] != self.rows[0]['lang_text']:
            raise RuntimeError('instruction changed without detector.reset()')
        score = float(self.predict_rows(self.rows + [public])[-1])
        self.rows.append(public)
        fire = score >= self.tau and not self.triggered
        self.triggered = self.triggered or fire
        return {'score': score, 'first_trigger': fire, 't': t}
