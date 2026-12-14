"""Fit the spatial PCA-16 completion detector, then evaluate a locked model once."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

import collect_train_calib_100 as collection
from prescreen_spatial_v2_nested_80 import (
    C_GRID, _fit_predict_pca16_inter, _load_merged_segments_80, _sigmoid,
)
from train_eval_completion_detector import (
    _bootstrap, _coverage, _folds, _load_segments, _score_with_probs,
    _segment_log_loss, _sha256sums, _write,
)

sys.path.insert(0, str(collection.ROOT / 'src'))
from skill_handoff_3d.completion_features import (
    iter_tau, linear_scores, segment_sample_weights, select_C, select_operating_point,
)
from skill_handoff_3d.spatial_rgb_features import (
    SPATIAL_FEATURE_VERSION, extract_spatial_blocks, spatial_privileged_invariance,
)

OUT = collection.ROOT / 'outputs/calib_100_199/detector'
DEV = list(range(80)) + list(range(100, 160))
TEST = list(range(160, 200))
PUBLIC = ('feat', 'feat0', 'feat_prev', 'has_prev_boundary_delta', 'robot_obs',
          'robot_obs_0', 'actions', 't', 'lang_text', 'static_grid_t', 'static_grid_0',
          'static_grid_prev', 'gripper_grid_t', 'gripper_grid_0', 'gripper_grid_prev')


def extension(indices, ordered):
    collection.use_spatial_extension()
    ids = [ordered[i] for i in indices]
    for index, cid in zip(indices, ids):
        main = json.loads((collection.chain_dir(cid) / 'main.json').read_text())
        if main['chain_index'] != index or main['chain_id'] != cid:
            raise ValueError(f'wrong chain identity at {index}')
    segments, _ = _load_segments(ids)
    for segment in segments:
        segment['chain_index'] = indices[segment['chain_index']]
    return segments


def public_blocks(row):
    return extract_spatial_blocks({key: row[key] for key in PUBLIC})


def dataset(segments):
    groups = [s['rows'] for s in segments]
    for group in groups:
        for i, row in enumerate(group):
            if row['t'] != (i + 1) * 10 or row['has_prev_boundary_delta'] != (i > 0):
                raise ValueError('invalid K=10 history')
            if len(row['oracle_steps']) != 10 or row['y'] != int(row['oracle_steps'][-1]):
                raise ValueError('invalid boundary label')
            for cam in ('static', 'gripper'):
                if row[cam+'_grid_0'] != group[0][cam+'_grid_0']:
                    raise ValueError('camera anchor changed')
                expected = group[i-1][cam+'_grid_t'] if i else None
                if row[cam+'_grid_prev'] != expected:
                    raise ValueError('camera history shifted')
    rows = [r for group in groups for r in group]
    blocks = [public_blocks(row) for row in rows]
    data = {key: np.stack([b[key] for b in blocks]) for key in blocks[0]}
    if not all(np.isfinite(value).all() for value in data.values()):
        raise ValueError('nonfinite public feature')
    return rows, data, np.array([r['y'] for r in rows]), segment_sample_weights(groups)


def probabilities(rows, scores):
    if len(rows) != len(scores) or not np.isfinite(scores).all():
        raise ValueError('invalid predictions')
    result = {(r['chain_id'], r['id']): float(p) for r, p in zip(rows, scores)}
    if len(result) != len(rows):
        raise ValueError('duplicate boundary')
    return result


def fit_oof(segments, rows, blocks, targets, weights, folds):
    predictions = {c: {} for c in C_GRID}
    groups = np.array([r['chain_id'] for r in rows])
    for number, ids in enumerate(folds):
        test = np.isin(groups, ids)
        train_blocks = {key: arr[~test] for key, arr in blocks.items()}
        test_blocks = {key: arr[test] for key, arr in blocks.items()}
        test_rows = [rows[i] for i in np.flatnonzero(test)]
        for c in C_GRID:
            scores, _ = _fit_predict_pca16_inter(train_blocks, targets[~test], weights[~test], test_blocks, c)
            predictions[c].update(probabilities(test_rows, scores))
        print('completed fold', number + 1, 'rows', len(test_rows), flush=True)
    if any(len(scores) != len(rows) for scores in predictions.values()):
        raise ValueError('incomplete OOF')
    choice = select_C({c: _segment_log_loss(segments, scores) for c, scores in predictions.items()})
    scores = predictions[choice['C']]
    grid = [_score_with_probs(segments, scores, t, m) for m in (1, 2) for t in iter_tau()]
    return choice, select_operating_point(grid), scores, grid


def vector(row, model):
    b = public_blocks(row)
    standardized = (b['spatial_grid'] - model['grid_mean']) / model['grid_scale']
    projection = model['components'] @ (standardized - model['pca_mean'])
    return np.concatenate([b['visual'], b['spatial_grid'], b['low_dim'], b['lang_vec'],
                           np.outer(b['lang_vec'], b['low_dim']).ravel(),
                           np.outer(b['fam_dir_vec'], projection).ravel()])


def predict(rows, model):
    def encode(row):
        return vector(row, model)

    def score(matrix):
        return _sigmoid(linear_scores(matrix, model['mean'], model['scale'], model['coef'], model['intercept']))

    audit = spatial_privileged_invariance(rows, encode, score)
    if not audit['passed']:
        raise ValueError(audit)
    return score(np.stack([encode(row) for row in rows])), audit


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(ordered):
    from smoke_flower_calvin import load_annotations

    if (OUT / 'lock.json').exists() or (OUT / 'evaluation_started.json').exists():
        raise RuntimeError('model already locked')
    segments = _load_merged_segments_80() + extension(DEV[80:], ordered)
    rows, blocks, y, weights = dataset(segments)
    ids = [ordered[i] for i in DEV]
    if set(ids) != {row['chain_id'] for row in rows}:
        raise ValueError('development split mismatch')
    folds = [[ids[i] for i in fold] for fold in _folds(len(ids))]
    print('training', len(ids), 'chains', len(segments), 'segments', len(rows), 'rows', flush=True)
    choice, op, oof, grid = fit_oof(segments, rows, blocks, y, weights, folds)
    _write(OUT / 'oof_grid.json', grid)
    _write(OUT / 'oof_scores.json', {cid + '/' + key: p for (cid, key), p in oof.items()})
    ref, params = _fit_predict_pca16_inter(blocks, y, weights, blocks, choice['C'])
    gm, gs, pca, mean, scale, coef, intercept = params
    path = OUT / 'model.npz'
    np.savez_compressed(path, grid_mean=gm, grid_scale=gs, pca_mean=pca.mean_,
                        components=pca.components_, mean=mean, scale=scale, coef=coef, intercept=intercept)
    with np.load(path, allow_pickle=False) as stored:
        probs, audit = predict(rows, dict(stored))
    delta = float(np.max(np.abs(probs - ref)))
    if delta > 1e-8:
        raise RuntimeError(f'export drift {delta}')
    lock = dict(architecture='spatial_v2_pca16_inter', feature_version=SPATIAL_FEATURE_VERSION,
                public_fields=PUBLIC, dimensions=len(coef), chunk_size=10, train_indices=DEV,
                holdout_indices=TEST, order_hash=collection.ORDER_HASH, folds=folds,
                n_segments=len(segments), n_rows=len(rows), model_sha256=digest(path),
                coverage=_coverage([s['name'] for s in segments], load_annotations()),
                export_max_abs_diff=delta, privileged_invariance=audit, choice=choice, operating=op,
                trainer_sha256=digest(Path(__file__)))
    _write(OUT / 'lock.json', lock)
    print('locked', choice, op, flush=True)


def evaluate(ordered):
    from smoke_flower_calvin import load_annotations

    path = OUT / 'lock.json'
    lock = json.loads(path.read_text())
    summary = json.loads((OUT.parent / 'collection_summary.json').read_text())
    if not summary['passed'] or summary['n_complete'] != 100 or summary['git_dirty']:
        raise RuntimeError('collection is incomplete')
    if lock['model_sha256'] != digest(OUT / 'model.npz') or lock['trainer_sha256'] != digest(Path(__file__)):
        raise RuntimeError('frozen model or trainer changed')
    if lock['train_indices'] != DEV or lock['holdout_indices'] != TEST or lock['order_hash'] != collection.ORDER_HASH:
        raise RuntimeError('split changed')
    with (OUT / 'evaluation_started.json').open('x') as handle:
        json.dump({'lock_sha256': digest(path)}, handle)
    segments = extension(TEST, ordered)
    rows, _, _, _ = dataset(segments)
    with np.load(OUT / 'model.npz', allow_pickle=False) as stored:
        scores, audit = predict(rows, dict(stored))
    preds = probabilities(rows, scores)
    _write(OUT / 'holdout_scores.json', {cid + '/' + key: p for (cid, key), p in preds.items()})
    point = lock['operating']['selected']
    args = (segments, preds, point['tau'], point['m'])
    metrics = _score_with_probs(*args)
    result = dict(metrics=metrics, n_rows=len(rows), n_chains=len(TEST), privileged_invariance=audit,
                  coverage=_coverage([s['name'] for s in segments], load_annotations()),
                  bootstrap_95=_bootstrap(*args), tier=select_operating_point([metrics])['tier'],
                  gate1_started=False, lock_sha256=digest(path))
    _write(OUT / 'evaluation.json', result)
    _sha256sums(OUT)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['train', 'evaluate'])
    stage = parser.parse_args().stage
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only')
    order = collection.calib_ids()[0]['chain_ids']
    if len(set(order)) != 413:
        raise RuntimeError('duplicate chain IDs')
    if stage == 'train':
        train(order)
    else:
        evaluate(order)
