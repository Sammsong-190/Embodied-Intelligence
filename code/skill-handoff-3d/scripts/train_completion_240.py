#!/usr/bin/env python3
"""Fixed phase-1B training, deployment freeze, and one acceptance transaction."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
import numpy as np
import torch

from completion_240_data import chain_order, configure_batch, load_development, load_acceptance_after_freeze
from prescreen_pytorch_nested_140 import (
    WIDEDEEP_HP_GRID, _fit_predict_ensemble_cached, _fit_predict_one_seed_cached,
    _gpu_identity_check, _run_nested_candidate, _seed_everything_strict,
    _select_strict_cap_m1, _write,
)
from prescreen_spatial_v3_nested_140 import _score_per_segment_triggers
from skill_handoff_3d.spatial_temporal_detector import OnlineSpatialTemporalDetector
from skill_handoff_3d.spatial_temporal_net import (
    PT_FEATURE_VERSION, PUBLIC_WHITELIST, collate_segments, extract_segment_public_features,
)
from train_eval_completion_detector import _bootstrap, _coverage, _segment_log_loss

OUT = ROOT/'outputs/calib_200_299/detector_v2'
EVAL_OUT = ROOT/'outputs/calib_300_359/detector_v2_evaluation'
SPEC = dict(name='pt_widedeep_gru_minimax_ens3', arch_mode='widedeep_gru',
            eval_seeds=[0, 1, 2], label_smoothing=0.02, loss_mode='minimax',
            neg_max_weight=0.8, pos_max_weight=0.4, select_by='rec_at_fs35')


def now():
    return datetime.now(timezone.utc).isoformat()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def source_hashes():
    paths = sorted(set((ROOT/'scripts').rglob('*.py')) | set((ROOT/'src').rglob('*.py')))
    paths += [ROOT/'configs/spatial_completion_splits.json', ROOT/'configs/spatial_completion_splits_240.json',
              ROOT/'docs/gate1_4_protocol_v1.md', ROOT/'scripts/run_on_gpu2.sh', ROOT/'scripts/run_on_gpu3.sh', ROOT/'env_local_gpu2.sh']
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def write_manifest(directory, names, manifest='SHA256SUMS'):
    text = ''.join(f'{sha(directory/name)}  {name}\n' for name in sorted(names))
    path = directory/manifest
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f'cannot modify existing immutable manifest {path}')
    else:
        temporary = directory/(manifest+'.tmp')
        with temporary.open('w') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)  # Atomic publication, refuses an existing manifest.
        finally:
            temporary.unlink(missing_ok=True)


def verify_frozen(directory=OUT):
    entries = {}
    for line in (directory/'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        if Path(name).name != name or name in entries or sha(directory/name) != expected:
            raise RuntimeError('frozen bundle checksum mismatch')
        entries[name] = expected
    if not {'lock.json', 'model_ens3.pt', 'deployment_checks.json', 'development_manifest.json', 'selection.json', 'nested_audit.json'}.issubset(entries):
        raise RuntimeError('frozen bundle missing required checksums')
    lock = json.loads((directory/'lock.json').read_text())
    if lock.get('frozen') is not True or lock.get('gate1_started') is not False:
        raise RuntimeError('invalid freeze status')
    if lock['source_sha256'] != source_hashes():
        raise RuntimeError('source files changed after deployment freeze')
    protocol, split_sha, _ = chain_order()
    if lock['split_sha256'] != split_sha or lock['development_indices'] != protocol['development_240']:
        raise RuntimeError('split drift after deployment freeze')
    if lock['model_sha256'] != entries['model_ens3.pt']:
        raise RuntimeError('model does not match lock')
    checks = json.loads((directory/'deployment_checks.json').read_text())
    if not checks.get('passed') or not lock.get('development_gate_passed'):
        raise RuntimeError('deployment freeze failed its development checks')
    return lock


def frozen_identity(directory=OUT):
    return {'lock_sha256': sha(directory/'lock.json'), 'manifest_sha256': sha(directory/'SHA256SUMS'),
            'model_sha256': sha(directory/'model_ens3.pt')}


def score(segments, probs, tau):
    return _score_per_segment_triggers(segments, {
        (s['chain_id'], s['subtask_idx']): (probs, tau, 1) for s in segments})


def encode_probs(probs):
    return {f'{k[0]}::{k[1]}': v for k, v in probs.items()}


def decode_probs(probs):
    return {tuple(k.split('::', 1)): v for k, v in probs.items()}


def build_batch(segments, device):
    features = [extract_segment_public_features(s['rows']) for s in segments]
    targets = [np.asarray([r['y'] for r in s['rows']], dtype=np.float32) for s in segments]
    return collate_segments(features, targets, device)


def fit_kwargs(hp, device, config):
    return dict(arch_mode=SPEC['arch_mode'], loss_mode=SPEC['loss_mode'],
                neg_max_weight=0.8, pos_max_weight=0.4, label_smoothing=0.02,
                hp=hp, epochs=config['epochs'], batch_size=config['batch_size'], device=device)


def split_indices(segments, fit_chains, val_chains, device):
    fit, val = set(fit_chains), set(val_chains)
    if fit & val or not fit or not val:
        raise RuntimeError('OOF training and validation chains must be nonempty and disjoint')
    f = [i for i, s in enumerate(segments) if s['chain_index'] in fit]
    v = [i for i, s in enumerate(segments) if s['chain_index'] in val]
    return torch.tensor(f, device=device), torch.tensor(v, device=device), [segments[i] for i in v]


def oof(segments, batch, folds, hp, seeds, device, config):
    result = {}
    for k, valid in enumerate(folds):
        train = [i for j, fold in enumerate(folds) if j != k for i in fold]
        fidx, vidx, vsegs = split_indices(segments, train, valid, device)
        probs, _, _ = _fit_predict_ensemble_cached(batch, fidx, vidx, vsegs,
                                                  seeds=tuple(seeds), **fit_kwargs(hp, device, config))
        if set(result) & set(probs):
            raise RuntimeError('duplicate OOF predictions')
        result.update(probs)
        print(f'final_oof fold={k} seeds={seeds} hp={hp}', flush=True)
    expected = {(r['chain_id'], r['id']) for s in segments for r in s['rows']}
    if set(result) != expected:
        raise RuntimeError('OOF coverage mismatch')
    return result


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def latency_stats(values):
    a = np.asarray(values, dtype=float)
    return dict(n=len(values), mean_ms=float(a.mean()), p95_ms=float(np.percentile(a, 95)),
                min_ms=float(a.min()), max_ms=float(a.max()))


def deployment_checks(detector, checkpoint, segments, device, cpu_latency=True):
    """All development segments and all online prefixes, final ensemble only."""
    from skill_handoff_3d.completion_features import PRIVILEGED_KEYS, pack_array, unpack_array
    reloaded = OnlineSpatialTemporalDetector.load(checkpoint, str(device))
    rng = np.random.default_rng(0)
    reload_diff = prefix_diff = privileged_diff = causal_diff = 0.0
    timings, n_rows, causal_checks = [], 0, 0
    # Warm up full API, including public extraction and all three model forwards.
    for _ in range(12):
        reloaded.reset()
        reloaded.step(segments[0]['rows'][0])
    sync(device)
    for index, seg in enumerate(segments):
        rows = seg['rows']
        reference = detector.predict_rows(rows)
        full = reloaded.predict_rows(rows)
        reload_diff = max(reload_diff, float(np.max(np.abs(reference-full))))
        dropped, shuffled = [], []
        for row in rows:
            deleted = {k: v for k, v in row.items() if k in PUBLIC_WHITELIST}
            changed = dict(row)
            for key in set(row) - set(PUBLIC_WHITELIST) | set(PRIVILEGED_KEYS):
                changed[key] = {'shuffled': float(rng.normal())}
            dropped.append(deleted)
            shuffled.append(changed)
        for modified in (dropped, shuffled):
            privileged_diff = max(privileged_diff, float(np.max(np.abs(full-reloaded.predict_rows(modified)))))
        reloaded.reset()
        for k, row in enumerate(rows):
            sync(device)
            started = time.perf_counter_ns()
            result = reloaded.step(row)
            sync(device)
            timings.append((time.perf_counter_ns()-started)/1e6)
            prefix_diff = max(prefix_diff, abs(result['score']-float(full[k])))
            n_rows += 1
        if len(rows) > 1:
            cut = max(1, len(rows)//2)
            altered = copy.deepcopy(rows)
            for row in altered[cut:]:
                for key in ('robot_obs', 'actions', 'feat', 'static_grid_t', 'gripper_grid_t'):
                    original = unpack_array(row[key])
                    row[key] = pack_array(rng.normal(size=original.shape), np.float32)
            modified = reloaded.predict_rows(altered)
            causal_diff = max(causal_diff, float(np.max(np.abs(full[:cut]-modified[:cut]))))
            causal_checks += 1
        if (index+1) % 100 == 0:
            print(f'deployment_checks segments={index+1}/{len(segments)} prefixes={n_rows}', flush=True)
    result = dict(n_segments=len(segments), n_prefixes=n_rows, reload_max_abs_diff=reload_diff,
                  online_prefix_max_abs_diff=prefix_diff, privileged_max_abs_diff=privileged_diff,
                  causal_future_max_abs_diff=causal_diff, causal_checks=causal_checks,
                  gpu_latency=latency_stats(timings) if torch.device(device).type == 'cuda' else None,
                  latency_contract=dict(includes_public_feature_extraction=True, includes_prefix_replay=True,
                                        includes_host_device_transfer=True, synchronized=True, warmup_boundaries=12,
                                        cpu_threads=torch.get_num_threads(), excludes_environment_steps=True))
    if cpu_latency:
        cpu = OnlineSpatialTemporalDetector.load(checkpoint, 'cpu')
        prefixes = [(s, k) for s in segments for k in range(len(s['rows']))]
        picks = np.linspace(0, len(prefixes)-1, min(128, len(prefixes)), dtype=int)
        for _ in range(12):
            cpu.reset()
            cpu.step(segments[0]['rows'][0])
        measurements = []
        for pick in picks:
            seg, k = prefixes[int(pick)]
            cpu.reset()
            # Reconstruct the public prefix outside the timed current-boundary call.
            cpu.rows = [{key: copy.deepcopy(r[key]) for key in PUBLIC_WHITELIST} for r in seg['rows'][:k]]
            start = time.perf_counter_ns()
            cpu.step(seg['rows'][k])
            measurements.append((time.perf_counter_ns()-start)/1e6)
        result['cpu_latency'] = latency_stats(measurements)
        result['cpu_latency_sampling'] = '128 evenly spaced observed development prefixes, at most'
    result['passed'] = bool(reload_diff <= 1e-6 and prefix_diff <= 1e-6 and privileged_diff == 0.0
                            and causal_diff <= 1e-6 and causal_checks > 0)
    return result


def package_payload(models, stds, batch, hp, tau, identity):
    for other in stds[1:]:
        if any(not torch.equal(stds[0].stats[k], other.stats[k]) for k in stds[0].stats):
            raise RuntimeError('full-development seeds have inconsistent standardizers')
    return dict(format_version=1, feature_version=PT_FEATURE_VERSION, K=10, m=1,
                model_kwargs=dict(low_dim=int(batch['low_dim'].shape[-1]), vis_dim=int(batch['visual'].shape[-1]),
                                  lang_dim=int(batch['lang'].shape[-1]), hidden_dim=64,
                                  dropout=hp['dropout'], vis_dropout=0.5, arch_mode='widedeep_gru'),
                state_dicts=[{k: v.detach().cpu() for k, v in model.state_dict().items()} for model in models],
                standardizer={k: v.detach().cpu() for k, v in stds[0].stats.items()},
                best_hp=hp, tau_final=tau, seeds=[0, 1, 2], training_identity=identity)


def train():
    from smoke_flower_calvin import code_dirty
    _, dirty = code_dirty()
    if dirty:
        raise RuntimeError(f'source tree must be committed before training: {dirty}')
    precheck = json.loads((OUT.parent/'deployment_cpu_precheck.json').read_text())
    if not precheck['passed'] or precheck['source_sha256'] != source_hashes():
        raise RuntimeError('current source must pass the deployment CPU precheck')
    device = torch.device('cuda:0')
    gpu = _gpu_identity_check()
    _seed_everything_strict(0)
    torch.cuda.reset_peak_memory_stats(device)
    if (OUT/'lock.json').exists():
        verify_frozen()
        print('verified_existing_frozen_bundle', flush=True)
        return 0
    started = time.perf_counter()
    protocol, split_sha, segments, manifest = load_development()
    config = protocol['detector']
    if config != dict(K=10, acceptance_fs_max=0.05, acceptance_recall_min=0.8, architecture='widedeep_gru',
                      batch_size=128, development_recall_target=0.83, epochs=32, inner_fs_cap=0.035,
                      m=1, seeds=[0, 1, 2], selection='strict_cap_3.5'):
        raise RuntimeError('fixed detector configuration drifted')
    OUT.mkdir(parents=True, exist_ok=True)
    identity = dict(split_sha256=split_sha, development_manifest_sha256=digest_json(manifest),
                    source_sha256=source_hashes(), config=config, spec=SPEC)
    prior = OUT/'training_identity.json'
    if prior.exists() and json.loads(prior.read_text()) != identity:
        raise RuntimeError('training resume identity changed')
    _write(prior, identity)
    _write(OUT/'development_manifest.json', manifest)
    folds = [protocol['development_240'][i::5] for i in range(5)]
    batch = build_batch(segments, device)
    nested_path = OUT/'nested_audit.json'
    if nested_path.exists():
        nested = json.loads(nested_path.read_text())
    else:
        nested = _run_nested_candidate(SPEC, segments, batch,
                    np.asarray([s['chain_index'] for s in segments]), folds, device,
                    config['epochs'], config['batch_size'])
        nested['evidence_role'] = 'fixed-candidate development audit after historical architecture selection'
        _write(nested_path, nested)
    metrics = nested['nested_by_policy']['strict_cap_3.5']
    inner_caps_respected = all(f['picks']['strict_cap_3.5']['inner_fs'] <= 0.035 for f in nested['outer_folds'])
    passed = inner_caps_respected and metrics['false_switch_rate'] is not None and metrics['recall_rate'] is not None and \
        metrics['false_switch_rate'] <= 0.035 and metrics['recall_rate'] >= 0.83
    _write(OUT/'development_gate.json', dict(passed=passed, metrics=metrics, gate1_started=False,
             required=dict(false_switch_max=0.035, recall_min=0.83), inner_caps_respected=inner_caps_respected, holdout_opened=False))
    if not passed:
        print(json.dumps({'development_gate_passed': False, 'metrics': metrics, 'holdout_opened': False}), flush=True)
        return 3
    best_hp, best_key, hp_records = None, None, []
    for index, hp in enumerate(WIDEDEEP_HP_GRID):
        cache = OUT/f'hp{index}_seed0_oof.json'
        if cache.exists():
            probs = decode_probs(json.loads(cache.read_text()))
        else:
            probs = oof(segments, batch, folds, hp, [0], device, config)
            _write(cache, encode_probs(probs))
        ll = _segment_log_loss(segments, probs)
        p35 = _select_strict_cap_m1(segments, probs, 0.035)
        p40 = _select_strict_cap_m1(segments, probs, 0.040)
        key = (p35['selected']['recall_rate'], p40['selected']['recall_rate'], -ll)
        hp_records.append(dict(hp=hp, log_loss=ll, strict_cap_35=p35, strict_cap_40=p40, rank_key=key))
        if best_key is None or key > best_key:
            best_hp, best_key = hp, key
    cache = OUT/'selected_hp_ens3_oof.json'
    if cache.exists():
        selected_probs = decode_probs(json.loads(cache.read_text()))
    else:
        selected_probs = oof(segments, batch, folds, best_hp, [0, 1, 2], device, config)
        _write(cache, encode_probs(selected_probs))
    selected = _select_strict_cap_m1(segments, selected_probs, 0.035)
    if not selected['feasible']:
        raise RuntimeError('no feasible final threshold at strict_cap_3.5, acceptance remains sealed')
    tau = float(selected['selected']['tau'])
    selection = dict(best_hp=best_hp, tau_final=tau, m=1, hp_grid_records=hp_records, threshold_selection=selected,
                     evidence_role='development model/threshold selection, not independent validation',
                     oof_metrics=score(segments, selected_probs, tau))
    _write(OUT/'selection.json', selection)
    all_idx = torch.arange(len(segments), device=device)
    # Full retrain reuses the historical trainer with all chains. Validation here only returns fitted predictions.
    _, models, stds = _fit_predict_ensemble_cached(batch, all_idx, all_idx[:1], segments[:1],
                         seeds=(0, 1, 2), **fit_kwargs(best_hp, device, config))
    checkpoint = OUT/'model_ens3.pt'
    torch.save(package_payload(models, stds, batch, best_hp, tau, identity), checkpoint.with_suffix('.pt.tmp'))
    checkpoint.with_suffix('.pt.tmp').replace(checkpoint)
    detector = OnlineSpatialTemporalDetector(models, stds[0], tau, str(device))
    checks = deployment_checks(detector, checkpoint, segments, device)
    _write(OUT/'deployment_checks.json', checks)
    if not checks['passed']:
        raise RuntimeError(f'deployment checks failed, acceptance remains sealed: {checks}')
    if source_hashes() != identity['source_sha256'] or code_dirty()[1]:
        raise RuntimeError('source changed during training')
    # Revalidate all development data after fitting, before signing the freeze.
    _, _, _, after_manifest = load_development()
    if after_manifest != manifest:
        raise RuntimeError('development data changed during training')
    lock = dict(frozen=True, frozen_at_utc=now(), gate1_started=False, development_gate_passed=True,
                architecture=SPEC['name'], feature_version=PT_FEATURE_VERSION, K=10, m=1,
                seeds=[0, 1, 2], best_hp=best_hp, tau_final=tau, split_sha256=split_sha,
                development_indices=protocol['development_240'], development_manifest_sha256=digest_json(manifest),
                model_sha256=sha(checkpoint), source_sha256=identity['source_sha256'], training_config=config,
                training_elapsed_seconds=time.perf_counter()-started, gpu=gpu,
                code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                param_count=sum(p.numel() for model in models for p in model.parameters()),
                torch_peak_allocated_mib=torch.cuda.max_memory_allocated(device)/(1024**2),
                torch_peak_reserved_mib=torch.cuda.max_memory_reserved(device)/(1024**2),
                torch_version=str(torch.__version__), numpy_version=np.__version__)
    _write(OUT/'lock.json', lock)
    write_manifest(OUT, ['lock.json', 'model_ens3.pt', 'deployment_checks.json', 'development_manifest.json',
                         'selection.json', 'nested_audit.json', 'development_gate.json', 'training_identity.json'])
    verify_frozen()
    print(json.dumps({'frozen': True, 'tau_final': tau, 'checks': checks, 'gate1_started': False}), flush=True)
    return 0


def acceptance_integrity():
    import collect_train_calib_100 as collection
    protocol, _, order = configure_batch('acceptance')
    records = []
    for index in protocol['independent_holdout_60']:
        cid = order[index]
        marker = collection.chain_dir(cid)/'COMPLETE'
        if collection.read_complete(marker.parent, cid) is None:
            raise RuntimeError('acceptance collection incomplete/corrupt')
        records.append(dict(chain_index=index, chain_id=cid, complete_sha256=sha(marker)))
    return records


def begin_evaluation(directory, identity, resume=False):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'evaluation_started.json'
    try:
        with path.open('x') as stream:
            json.dump(dict(identity=identity, started_at_utc=now()), stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        return
    except FileExistsError:
        if json.loads(path.read_text())['identity'] != identity:
            raise RuntimeError('acceptance transaction identity changed')
        if not resume:
            raise RuntimeError('acceptance already started, only identical interrupted transaction can resume')
        if (directory/'evaluation.json').exists():
            raise RuntimeError('completed acceptance cannot be evaluated again')
        event = dict(recovery_at_utc=now(), reason='explicit resume of identical interrupted evaluation', identity=identity)
        with (directory/'recovery.jsonl').open('a') as stream:
            stream.write(json.dumps(event, sort_keys=True)+'\n')
            stream.flush()
            os.fsync(stream.fileno())


def evaluate(resume=False):
    _gpu_identity_check()
    _seed_everything_strict(0)
    lock = verify_frozen()
    records = acceptance_integrity()  # Sealed, hash-only validation.
    identity = dict(bundle=frozen_identity(), acceptance_manifest_sha256=digest_json(records),
                    source_sha256=lock['source_sha256'])
    if (EVAL_OUT/'evaluation.json').exists():
        previous = json.loads((EVAL_OUT/'evaluation_started.json').read_text())['identity']
        if previous != identity:
            raise RuntimeError('completed evaluation identity changed')
        # Idempotent invocation verifies the existing result without any semantic data read.
        existing = json.loads((EVAL_OUT/'evaluation.json').read_text())
        if existing['acceptance_identity'] != identity:
            raise RuntimeError('existing acceptance result identity changed')
        if not (EVAL_OUT/'EVALUATION_SHA256SUMS').exists():
            if not resume:
                raise RuntimeError('result written before interruption, use identical transaction resume to finalize')
            names = ['evaluation_started.json', 'acceptance_manifest.json', 'predictions.json', 'evaluation.json']
            if (EVAL_OUT/'recovery.jsonl').exists():
                names.append('recovery.jsonl')
            write_manifest(EVAL_OUT, names, 'EVALUATION_SHA256SUMS')
        verify_result_manifest(EVAL_OUT)
        print('verified_existing_evaluation_without_rerun', flush=True)
        return 0
    begin_evaluation(EVAL_OUT, identity, resume)
    _write(EVAL_OUT/'acceptance_manifest.json', records)
    started = time.perf_counter()
    protocol, split_sha, segments, coverage = load_acceptance_after_freeze(lock)
    detector = OnlineSpatialTemporalDetector.load(OUT/'model_ens3.pt', 'cuda:0')
    probs = {}
    privileged_diff = 0.0
    for seg in segments:
        rows = seg['rows']
        full = detector.predict_rows(rows)
        deleted = [{k: r[k] for k in PUBLIC_WHITELIST} for r in rows]
        shuffled = [dict(r, **{k: {'changed': True} for k in set(r)-set(PUBLIC_WHITELIST)}) for r in rows]
        for altered in (deleted, shuffled):
            privileged_diff = max(privileged_diff, float(np.max(np.abs(full-detector.predict_rows(altered)))))
        probs.update({(row['chain_id'], row['id']): float(p) for row, p in zip(rows, full)})
    metrics = score(segments, probs, lock['tau_final'])
    intervals = _bootstrap(segments, probs, lock['tau_final'], 1)
    from smoke_flower_calvin import load_annotations
    annotations = load_annotations()
    passed = metrics['false_switch_rate'] is not None and metrics['recall_rate'] is not None and \
        metrics['false_switch_rate'] <= 0.05 and metrics['recall_rate'] >= 0.8 and privileged_diff == 0.0
    # Recheck immutable identities before committing the sole result.
    verify_frozen()
    if acceptance_integrity() != records:
        raise RuntimeError('acceptance data changed during evaluation')
    evaluation = dict(acceptance_passed=passed, gate1_started=False, fixed_tau_final=lock['tau_final'], m=1, K=10,
                      n_chains=60, metrics=metrics, bootstrap=intervals, task_coverage=_coverage(coverage, annotations),
                      privileged_max_abs_diff=privileged_diff, split_sha256=split_sha,
                      environment_step_delay=dict(median=metrics['delay_median'], p90=metrics['delay_p90'],
                              n=metrics['delay_n'], population='successful first-trigger segments only'),
                      inference_latency= json.loads((OUT/'deployment_checks.json').read_text()),
                      acceptance_identity=identity, elapsed_seconds=time.perf_counter()-started,
                      evaluated_at_utc=now(), requirements=dict(false_switch_max=0.05, recall_min=0.8),
                      interpretation='single fixed-package independent acceptance; Gate 1 awaits joint review')
    _write(EVAL_OUT/'predictions.json', encode_probs(probs))
    _write(EVAL_OUT/'evaluation.json', evaluation)
    names = ['evaluation_started.json', 'acceptance_manifest.json', 'predictions.json', 'evaluation.json']
    if (EVAL_OUT/'recovery.jsonl').exists():
        names.append('recovery.jsonl')
    write_manifest(EVAL_OUT, names, 'EVALUATION_SHA256SUMS')
    print(json.dumps(evaluation), flush=True)
    return 0  # A scientific rejection is a completed evaluation, not a process error.


def verify_result_manifest(directory):
    for line in (directory/'EVALUATION_SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        if Path(name).name != name or sha(directory/name) != expected:
            raise RuntimeError('evaluation result checksum mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--train', action='store_true')
    action.add_argument('--evaluate', action='store_true')
    action.add_argument('--verify-frozen', action='store_true')
    parser.add_argument('--resume-transaction', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(1)
    if args.train:
        return train()
    if args.evaluate:
        return evaluate(args.resume_transaction)
    verify_frozen()
    print('frozen_bundle_verified')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
