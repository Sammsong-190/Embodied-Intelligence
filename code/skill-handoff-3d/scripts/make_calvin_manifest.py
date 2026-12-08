#!/usr/bin/env python3
"""Build the audited CALVIN 1000-chain manifest from the pinned official generator.

Calls flower.evaluation.multistep_sequences.get_sequences(1000) exactly once.
That function is the FLOWER evaluation copy of the official CALVIN generator;
the only source difference from calvin_agent.evaluation.multistep_sequences is
the import path of temp_seed. temp_seed itself is compiled from the official
flower/evaluation/utils.py function so this CPU script does not import torch.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import types
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

# Hide every GPU before any scientific import. hold_gpu2 keeps physical GPU 2.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TMPDIR", "/home/songhaoxuan/.tmp")

import numpy as np

FLOWER_ROOT = Path(
    os.environ.get(
        "FLOWER_CALVIN_ROOT",
        "/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin",
    )
)
PROJECT_ROOT = Path(
    os.environ.get(
        "SKILL_HANDOFF_3D_ROOT",
        "/home/songhaoxuan/embodied-nav/code/skill-handoff-3d",
    )
)
OUT_DIR = PROJECT_ROOT / "outputs" / "manifests"

TRAIN_CHAIN_QUOTA = 700
GATE_CHAIN_QUOTA = 150
GATE_REFERENCE_COUNT = 24

A_PREV = ("move_slider_left", "move_slider_right")
A_NEXT = (
    "lift_red_block_slider",
    "lift_blue_block_slider",
    "lift_pink_block_slider",
)
B_PREV = (
    "lift_red_block_table",
    "lift_blue_block_table",
    "lift_pink_block_table",
)
B_DRAWER = "place_in_drawer"
B_STACK = "stack_block"

# Same initial-condition domain as get_sequences. The source check below fails
# if the pinned generator changes this block.
POSSIBLE_CONDITIONS = {
    "led": [0, 1],
    "lightbulb": [0, 1],
    "slider": ["right", "left"],
    "drawer": ["closed", "open"],
    "red_block": ["table", "slider_right", "slider_left"],
    "blue_block": ["table", "slider_right", "slider_left"],
    "pink_block": ["table", "slider_right", "slider_left"],
    "grasped": [0],
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_dumps(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def write_json(path: Path, payload) -> str:
    text = canonical_dumps(payload)
    path.write_text(text, encoding="utf-8")
    return sha256_bytes(text.encode("utf-8"))


def load_official_temp_seed():
    """Compile temp_seed from the pinned flower/evaluation/utils.py source."""
    utils_path = FLOWER_ROOT / "flower" / "evaluation" / "utils.py"
    calvin_utils = (
        FLOWER_ROOT
        / "calvin"
        / "calvin_models"
        / "calvin_agent"
        / "evaluation"
        / "utils.py"
    )
    source = utils_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    func = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "temp_seed"
    )
    calvin_tree = ast.parse(calvin_utils.read_text(encoding="utf-8"))
    calvin_func = next(
        node
        for node in calvin_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "temp_seed"
    )
    flower_dump = ast.dump(func)
    calvin_dump = ast.dump(calvin_func)
    if flower_dump != calvin_dump:
        raise RuntimeError("flower and calvin temp_seed implementations differ")
    module = ast.Module(body=[func], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"contextlib": __import__("contextlib"), "np": np}
    exec(compile(module, str(utils_path), "exec"), namespace)
    return namespace["temp_seed"], sha256_bytes(ast.get_source_segment(source, func).encode("utf-8"))


def import_official_generator():
    temp_seed, temp_seed_sha = load_official_temp_seed()
    sys.path.insert(0, str(FLOWER_ROOT))
    utils_mod = types.ModuleType("flower.evaluation.utils")
    utils_mod.temp_seed = temp_seed
    utils_mod.__file__ = str(FLOWER_ROOT / "flower" / "evaluation" / "utils.py")
    sys.modules["flower.evaluation.utils"] = utils_mod
    from flower.evaluation.multistep_sequences import (  # noqa: WPS433
        get_sequences,
        tasks,
        valid_task,
    )

    generator_path = FLOWER_ROOT / "flower" / "evaluation" / "multistep_sequences.py"
    generator_source = generator_path.read_text(encoding="utf-8")
    required_snippets = (
        "def get_sequences(num_sequences=1000, num_workers=None):",
        '"slider": ["right", "left"]',
        'l.count("table") in [1, 2] and l.count("slider_right") < 2 and l.count("slider_left") < 2',
        "with temp_seed(0):",
        "np.random.seed(i)",
    )
    missing = [snippet for snippet in required_snippets if snippet not in generator_source]
    if missing:
        raise RuntimeError(f"pinned generator is missing expected source: {missing}")
    meta = {
        "module": "flower.evaluation.multistep_sequences",
        "path": str(generator_path),
        "sha256": sha256_file(generator_path),
        "calvin_copy_path": str(
            FLOWER_ROOT
            / "calvin"
            / "calvin_models"
            / "calvin_agent"
            / "evaluation"
            / "multistep_sequences.py"
        ),
        "calvin_copy_sha256": sha256_file(
            FLOWER_ROOT
            / "calvin"
            / "calvin_models"
            / "calvin_agent"
            / "evaluation"
            / "multistep_sequences.py"
        ),
        "difference_from_calvin_copy": "import path of temp_seed only; task logic matches",
        "temp_seed_source": str(FLOWER_ROOT / "flower" / "evaluation" / "utils.py"),
        "temp_seed_sha256": temp_seed_sha,
        "torch_imported": "torch" in sys.modules,
    }
    if meta["torch_imported"]:
        raise RuntimeError("script 1 imported torch; refusing to continue")
    return get_sequences, tasks, valid_task, meta


def initial_states():
    keep = lambda values: values.count("table") in [1, 2] and values.count("slider_right") < 2 and values.count("slider_left") < 2
    combinations = filter(keep, product(*POSSIBLE_CONDITIONS.values()))
    return [dict(zip(POSSIBLE_CONDITIONS.keys(), values)) for values in combinations]


def content_id(initial_condition, sequence) -> str:
    payload = {"initial_condition": initial_condition, "sequence": list(sequence)}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(raw)


def classify_pair(prev_task: str, next_task: str):
    if prev_task in A_PREV and next_task in A_NEXT:
        return "A_slider_to_lift_slider"
    if prev_task in B_PREV and next_task == B_DRAWER:
        return "B_lift_table_to_place_in_drawer"
    if prev_task in B_PREV and next_task == B_STACK:
        return "B_lift_table_to_stack_block"
    return None


def state_key(state: dict):
    return tuple(sorted(state.items()))


def rule_allowed_edges(tasks, valid_task):
    """Count legal adjacent pairs on the generator state graph.

    Chains are length 5, so an adjacent pair can begin only at depth 0, 1, 2, or 3
    from an initial condition in the generator's own domain.
    """
    starts = initial_states()
    seen = {}
    queue = []
    for state in starts:
        key = state_key(state)
        if key not in seen:
            seen[key] = 0
            queue.append((state, 0))
    head = 0
    while head < len(queue):
        state, depth = queue[head]
        head += 1
        if depth >= 4:
            continue
        for task_name, spec in tasks.items():
            for next_state in valid_task(state, spec):
                key = state_key(next_state)
                if key not in seen:
                    seen[key] = depth + 1
                    queue.append((next_state, depth + 1))

    edge_counts = Counter()
    for key, depth in seen.items():
        if depth > 3:
            continue
        state = dict(key)
        for prev_name, prev_spec in tasks.items():
            successors = valid_task(state, prev_spec)
            if not successors:
                continue
            for successor in successors:
                for next_name, next_spec in tasks.items():
                    if valid_task(successor, next_spec):
                        edge_counts[(prev_name, next_name)] += 1
    return {
        "n_initial_states": len(starts),
        "n_reachable_states_depth_le_4": len(seen),
        "edge_counts": edge_counts,
    }


def handoff_report(chains, tasks, valid_task):
    rules = rule_allowed_edges(tasks, valid_task)
    observed = Counter()
    observed_chains = Counter()
    for chain in chains:
        seen_classes = set()
        for prev_task, next_task in zip(chain["sequence"], chain["sequence"][1:]):
            label = classify_pair(prev_task, next_task)
            pair = f"{prev_task} -> {next_task}"
            if label is None:
                continue
            observed[(label, pair)] += 1
            if label not in seen_classes:
                seen_classes.add(label)
        for label in seen_classes:
            observed_chains[label] += 1

    classes = {
        "A_slider_to_lift_slider": [
            f"{prev} -> {nxt}" for prev in A_PREV for nxt in A_NEXT
        ],
        "B_lift_table_to_place_in_drawer": [
            f"{prev} -> {B_DRAWER}" for prev in B_PREV
        ],
        "B_lift_table_to_stack_block": [f"{prev} -> {B_STACK}" for prev in B_PREV],
    }
    illegal_observed = []
    report = {}
    for label, pairs in classes.items():
        rows = []
        rule_edges = 0
        rule_types = 0
        observed_count = 0
        for pair in pairs:
            prev_task, next_task = pair.split(" -> ")
            allowed_edges = int(rules["edge_counts"][(prev_task, next_task)])
            appeared = int(observed[(label, pair)])
            if allowed_edges > 0:
                rule_types += 1
            rule_edges += allowed_edges
            observed_count += appeared
            if appeared and allowed_edges == 0:
                illegal_observed.append(pair)
            rows.append(
                {
                    "pair": pair,
                    "generator_rule_allowed_edges": allowed_edges,
                    "generator_rule_allowed": allowed_edges > 0,
                    "observed_in_1000": appeared,
                }
            )
        report[label] = {
            "definition": {
                "A_slider_to_lift_slider": "move_slider_left/right -> lift_*_block_slider",
                "B_lift_table_to_place_in_drawer": "lift_*_block_table -> place_in_drawer",
                "B_lift_table_to_stack_block": "lift_*_block_table -> stack_block",
            }[label],
            "generator_rule_allowed_pair_types": rule_types,
            "generator_rule_allowed_edges": rule_edges,
            "observed_adjacent_count": observed_count,
            "observed_chain_count": int(observed_chains[label]),
            "pairs": rows,
        }
    if illegal_observed:
        raise RuntimeError(f"manifest contains rule-illegal handoffs: {illegal_observed}")
    report["_graph"] = {
        "n_initial_states": rules["n_initial_states"],
        "n_reachable_states_depth_le_4": rules["n_reachable_states_depth_le_4"],
        "note": (
            "generator_rule_allowed_edges counts (state, previous task, next task) "
            "triples that the generator condition/effect rules accept, starting from "
            "the official initial-condition domain and walking at most 3 tasks. "
            "observed_adjacent_count counts occurrences among the 4 adjacent slots "
            "of each of the 1000 generated chains."
        ),
    }
    return report


def derived_samples(group_id: str, sequence):
    samples = []
    for index, task in enumerate(sequence):
        samples.append(
            {
                "sample_id": content_id({"group_id": group_id, "kind": "subtask", "index": index}, [task]),
                "kind": "subtask",
                "index": index,
                "task": task,
            }
        )
    for index, (prev_task, next_task) in enumerate(zip(sequence, sequence[1:])):
        samples.append(
            {
                "sample_id": content_id(
                    {"group_id": group_id, "kind": "adjacent", "index": index},
                    [prev_task, next_task],
                ),
                "kind": "adjacent",
                "index": index,
                "previous": prev_task,
                "next": next_task,
                "handoff_class": classify_pair(prev_task, next_task),
            }
        )
    return samples


def assign_splits(groups):
    """Keep every (initial condition, sequence) group inside one split.

    Groups are ordered by group id. Train takes the first whole groups until
    700 chains, Gate-Dev the next whole groups until 150 chains, and
    Locked-Test the rest. A group is never divided.
    """
    ordered = sorted(groups.values(), key=lambda group: group["group_id"])
    buckets = {"Train": [], "Gate-Dev": [], "Locked-Test": []}
    quotas = {"Train": TRAIN_CHAIN_QUOTA, "Gate-Dev": GATE_CHAIN_QUOTA}
    for name in ("Train", "Gate-Dev", "Locked-Test"):
        for group in list(ordered):
            if name == "Locked-Test":
                buckets[name].append(group)
                ordered.remove(group)
                continue
            used = sum(len(item["members"]) for item in buckets[name])
            if used + len(group["members"]) <= quotas[name]:
                buckets[name].append(group)
                ordered.remove(group)
        if name != "Locked-Test":
            continue
    if ordered:
        raise RuntimeError(f"{len(ordered)} groups were not assigned")
    return buckets


def flatten_bucket(bucket_name, groups):
    records = []
    for group in groups:
        for member in group["members"]:
            record = dict(member)
            record["split"] = bucket_name
            record["derived_samples"] = derived_samples(group["group_id"], record["sequence"])
            records.append(record)
    records.sort(key=lambda record: record["manifest_index"])
    return records


def audit_cross_split(splits):
    group_splits = defaultdict(set)
    chain_splits = defaultdict(set)
    sample_splits = defaultdict(set)
    for split_name, records in splits.items():
        for record in records:
            group_splits[record["group_id"]].add(split_name)
            chain_splits[record["chain_id"]].add(split_name)
            for sample in record["derived_samples"]:
                sample_splits[sample["sample_id"]].add(split_name)
                chain_splits[record["chain_id"]].add(split_name)
    cross_groups = sorted(group_id for group_id, found in group_splits.items() if len(found) > 1)
    cross_chains = sorted(chain_id for chain_id, found in chain_splits.items() if len(found) > 1)
    cross_samples = sorted(sample_id for sample_id, found in sample_splits.items() if len(found) > 1)
    signature_splits = defaultdict(set)
    for split_name, records in splits.items():
        for record in records:
            signature_splits[record["sequence_signature"]].add(split_name)
    return {
        "cross_split_group_count": len(cross_groups),
        "same_chain_derived_cross_split_count": len(cross_chains),
        "cross_split_derived_sample_count": len(cross_samples),
        "sequence_signature_cross_split_count_informational": sum(
            1 for found in signature_splits.values() if len(found) > 1
        ),
        "cross_split_group_ids": cross_groups,
        "cross_split_chain_ids": cross_chains,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("importing pinned generator", flush=True)
    get_sequences, tasks, valid_task, generator_meta = import_official_generator()
    if get_sequences.cache_info().misses or get_sequences.cache_info().hits:
        raise RuntimeError("get_sequences was already called before the official one-shot call")

    print("calling get_sequences(1000) once", flush=True)
    generated = get_sequences(1000)
    print(f"generator returned {len(generated)} chains", flush=True)
    cache = get_sequences.cache_info()
    if cache.misses != 1 or cache.hits != 0:
        raise RuntimeError(f"get_sequences call count is not one-shot: {cache}")
    if len(generated) != 1000:
        raise RuntimeError(f"expected 1000 sequences, got {len(generated)}")

    groups = {}
    all_chains = []
    for manifest_index, (initial_condition, sequence) in enumerate(generated):
        initial = {key: initial_condition[key] for key in sorted(initial_condition)}
        sequence = [str(task) for task in sequence]
        if len(sequence) != 5:
            raise RuntimeError(f"chain {manifest_index} length is {len(sequence)}")
        group_id = content_id(initial, sequence)
        chain = {
            "manifest_index": manifest_index,
            "group_id": group_id,
            "chain_id": group_id,
            "initial_condition": initial,
            "sequence": sequence,
            "sequence_signature": "|".join(sequence),
        }
        all_chains.append(chain)
        groups.setdefault(group_id, {"group_id": group_id, "members": []})["members"].append(chain)

    buckets = assign_splits(groups)
    split_records = {name: flatten_bucket(name, groups_in_split) for name, groups_in_split in buckets.items()}
    cross = audit_cross_split(split_records)
    if cross["cross_split_group_count"] != 0 or cross["same_chain_derived_cross_split_count"] != 0:
        raise RuntimeError(f"chain leakage across splits: {cross}")
    if sum(len(records) for records in split_records.values()) != 1000:
        raise RuntimeError("split sizes do not sum to 1000")

    print("auditing generator-rule handoffs", flush=True)
    handoffs = handoff_report(all_chains, tasks, valid_task)
    numpy_version = np.__version__
    sequences_payload = {
        "call": "get_sequences(1000)",
        "call_count": 1,
        "cache_info": {"hits": cache.hits, "misses": cache.misses},
        "n_sequences": 1000,
        "n_groups": len(groups),
        "numpy_version": numpy_version,
        "generator": generator_meta,
        "sequences": [
            {
                "manifest_index": chain["manifest_index"],
                "group_id": chain["group_id"],
                "chain_id": chain["chain_id"],
                "initial_condition": chain["initial_condition"],
                "sequence": chain["sequence"],
                "sequence_signature": chain["sequence_signature"],
            }
            for chain in all_chains
        ],
    }
    split_payloads = {}
    for split_name, records in split_records.items():
        split_payloads[split_name] = {
            "split": split_name,
            "n_chains": len(records),
            "n_groups": len({record["group_id"] for record in records}),
            "n_derived_samples": sum(len(record["derived_samples"]) for record in records),
            "chains": records,
        }
    gate_records = split_payloads["Gate-Dev"]["chains"]
    if len(gate_records) < GATE_REFERENCE_COUNT:
        raise RuntimeError("Gate-Dev does not contain enough chains for the 24-chain reference subset")
    reference = sorted(gate_records, key=lambda record: record["group_id"])[:GATE_REFERENCE_COUNT]
    split_payloads["Gate-Dev"]["script2_reference_chain_ids"] = [record["chain_id"] for record in reference]
    split_payloads["Gate-Dev"]["script2_reference_manifest_indices"] = [
        record["manifest_index"] for record in reference
    ]

    files = {
        "sequences_1000.json": sequences_payload,
        "train.json": split_payloads["Train"],
        "gate_dev.json": split_payloads["Gate-Dev"],
        "locked_test.json": split_payloads["Locked-Test"],
    }
    hashes = {}
    for name, payload in files.items():
        hashes[name] = write_json(OUT_DIR / name, payload)

    # Read the split files back so the leakage check covers the bytes on disk.
    reread = {}
    for split_name, filename in (
        ("Train", "train.json"),
        ("Gate-Dev", "gate_dev.json"),
        ("Locked-Test", "locked_test.json"),
    ):
        reread[split_name] = json.loads((OUT_DIR / filename).read_text(encoding="utf-8"))["chains"]
    cross_disk = audit_cross_split(reread)
    if cross_disk["same_chain_derived_cross_split_count"] != 0 or cross_disk["cross_split_group_count"] != 0:
        raise RuntimeError(f"on-disk leakage: {cross_disk}")

    audit = {
        "n_sequences": 1000,
        "n_groups": len(groups),
        "duplicate_group_count": sum(1 for group in groups.values() if len(group["members"]) > 1),
        "max_group_size": max(len(group["members"]) for group in groups.values()),
        "numpy_version": numpy_version,
        "python_version": sys.version,
        "generator": generator_meta,
        "cache_info": {"hits": cache.hits, "misses": cache.misses},
        "split_policy": {
            "group_key": "sha256(canonical initial_condition + sequence)",
            "order": "group_id lexicographic",
            "Train_chain_quota": TRAIN_CHAIN_QUOTA,
            "Gate-Dev_chain_quota": GATE_CHAIN_QUOTA,
            "Locked-Test": "remainder",
            "group_atomic": True,
        },
        "split_counts": {name: len(records) for name, records in reread.items()},
        "split_group_counts": {
            name: len({record["group_id"] for record in records}) for name, records in reread.items()
        },
        "derived_sample_counts": {
            name: sum(len(record["derived_samples"]) for record in records) for name, records in reread.items()
        },
        "cross_split_audit": cross_disk,
        "handoffs": handoffs,
        "file_sha256": hashes,
        "script2_reference_chain_count": GATE_REFERENCE_COUNT,
    }
    if audit["cross_split_audit"]["same_chain_derived_cross_split_count"] != 0:
        raise RuntimeError("same-chain derived samples crossed splits")
    hashes["audit.json"] = write_json(OUT_DIR / "audit.json", audit)
    sums = "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items()))
    (OUT_DIR / "SHA256SUMS").write_text(sums, encoding="utf-8")
    print(canonical_dumps({
        "out_dir": str(OUT_DIR),
        "split_counts": audit["split_counts"],
        "n_groups": audit["n_groups"],
        "duplicate_group_count": audit["duplicate_group_count"],
        "same_chain_derived_cross_split_count": cross_disk["same_chain_derived_cross_split_count"],
        "cross_split_group_count": cross_disk["cross_split_group_count"],
        "handoff_observed": {
            label: {
                "generator_rule_allowed_pair_types": body["generator_rule_allowed_pair_types"],
                "generator_rule_allowed_edges": body["generator_rule_allowed_edges"],
                "observed_adjacent_count": body["observed_adjacent_count"],
                "observed_chain_count": body["observed_chain_count"],
            }
            for label, body in handoffs.items()
            if not label.startswith("_")
        },
        "sha256": hashes,
    }))


if __name__ == "__main__":
    main()
