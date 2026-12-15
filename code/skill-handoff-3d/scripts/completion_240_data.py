"""Explicit development and post-freeze acceptance loaders for phase 1B."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]


def chain_order():
    from pilot_mesa_concurrency_2 import train_calib_selection
    from skill_handoff_3d.spatial_split_protocol import load_expanded_split_protocol, validate_order
    protocol, digest = load_expanded_split_protocol()
    selection = train_calib_selection()
    validate_order(selection['chain_ids'], protocol)
    return protocol, digest, selection['chain_ids']


def configure_batch(role):
    import collect_train_calib_100 as collection
    protocol, digest, order = chain_order()
    cfg = protocol['collection'][role]
    collection.configure_collection(cfg['start_index'], cfg['n_chains'], ROOT/cfg['out_dir'], cfg['protocol_version'])
    return protocol, digest, order


def load_development():
    import collect_train_calib_100 as collection
    from prescreen_spatial_v3_nested_140 import _load_merged_segments_140
    from train_eval_completion_detector import _load_segments
    from skill_handoff_3d.spatial_split_protocol import validate_actual_ids
    protocol, digest, order = chain_order()
    collection.START_INDEX, collection.N_CHAINS = 0, 100
    collection.SEALED_COLLECTION = False
    collection.PROTOCOL_VERSION = 'train-calib-4x4-v1'
    old = _load_merged_segments_140()
    configure_batch('development')
    extra, _ = _load_segments([order[i] for i in range(200, 300)])
    for seg in extra:
        seg['chain_index'] += 200
    segments = old + extra
    validate_actual_ids(sorted({s['chain_index'] for s in segments}), protocol['development_240'], 'development_240')
    manifest = []
    for index in protocol['development_240']:
        directory = 'calib_100' if index < 80 else 'calib_100_199' if index < 160 else 'calib_200_299'
        marker = ROOT/'outputs'/directory/'chains'/order[index]/'COMPLETE'
        item = {'chain_index': index, 'chain_id': order[index], 'complete_sha256': hashlib.sha256(marker.read_bytes()).hexdigest()}
        if index < 80:
            backfill = ROOT/'outputs/calib_100/spatial_rgb_80/chains'/f'{order[index]}.json'
            item['spatial_backfill_sha256'] = hashlib.sha256(backfill.read_bytes()).hexdigest()
        manifest.append(item)
    return protocol, digest, segments, manifest


def load_acceptance_after_freeze(verified_lock: dict):
    # Caller verifies the immutable package before entering this loader.
    if verified_lock.get('frozen') is not True or verified_lock.get('gate1_started') is not False:
        raise RuntimeError('acceptance requires a verified frozen deployment lock')
    import collect_train_calib_100 as collection
    from train_eval_completion_detector import _load_segments
    protocol, digest, order = configure_batch('acceptance')
    indices = protocol['independent_holdout_60']
    ids = [order[i] for i in indices]
    # Hash-only integrity before the first semantic read of acceptance records.
    for cid in ids:
        if collection.read_complete(collection.chain_dir(cid), cid) is None:
            raise RuntimeError('acceptance batch is incomplete or corrupted')
    collection.SEALED_COLLECTION = False
    try:
        segments, coverage = _load_segments(ids)
    finally:
        collection.SEALED_COLLECTION = True
    for seg in segments:
        seg['chain_index'] += 300
    return protocol, digest, segments, coverage
