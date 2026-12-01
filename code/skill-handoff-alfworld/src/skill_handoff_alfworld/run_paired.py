"""Paired scoring and the gated visit-order checks.

A pair is valid only when both episodes finish without an exception.
The primary step count is the action index of the first success. An episode
that ends without that event scores the budget, 80, while the real action
count and the stop reason stay on the record. Success on the 80th action
stays a success.

The 59-game gate result already stored in ``outputs/paired_gate.json`` is not
regenerated here. This module's entry point runs the gated order comparisons.
"""

import json
import os
import random
import re
import sys
import traceback
from collections import defaultdict

from skill_handoff_alfworld.protocol import NEEDS_OPEN_TYPES, listed_instances, require_known_receptacle
from skill_handoff_alfworld.run_pilot import list_games, run_episode

OUT = "/home/songhaoxuan/embodied-nav/code/skill-handoff-alfworld/outputs"
BUDGET = 80


def _actions(episode):
    return [step for step in episode.get("steps") or [] if step.get("action")]


def _hit_index(actions, episode, event):
    object_type = episode.get("object_type")
    for index, step in enumerate(actions, start=1):
        if event == "pickup" and step["observation"].startswith("You pick up the "):
            return index
        if event == "listed" and object_type and listed_instances(step["observation"], object_type):
            return index
    return None


def score_episode(episode, event="pickup", budget=BUDGET):
    """Score one finished episode.

    ``event`` is ``pickup`` or ``listed``. Episodes with ``run_error`` are
    not scored and cannot enter a mean.
    """
    if episode.get("run_error"):
        return {
            "scored": False,
            "run_error": episode.get("run_error"),
            "primary_steps": None,
            "success": False,
            "timeout": False,
            "search_exhausted": False,
            "env_actions": 0,
            "won": False,
            "stopped": "error",
        }
    actions = _actions(episode)
    hit = _hit_index(actions, episode, event)
    success = hit is not None
    commands = [step["action"] for step in actions]
    issued = sum(1 for item in episode.get("requests") or [] if item.get("issued"))
    skipped = sum(1 for item in episode.get("requests") or [] if item.get("skipped_unlisted"))
    timed_out = (not success) and (
        episode.get("stopped") == "step_limit" or len(actions) >= budget
    )
    return {
        "scored": True,
        "primary_steps": hit if success else budget,
        "success": success,
        "timeout": timed_out,
        "search_exhausted": (not success) and not timed_out,
        "env_actions": len(actions),
        "won": bool(episode.get("won")),
        "stopped": episode.get("stopped"),
        "issued_takes": issued,
        "skipped_takes": skipped,
        "commands": commands,
        "event": event,
    }


def steps_until_listed(episode, budget=BUDGET):
    scored = score_episode(episode, event="listed", budget=budget)
    if not scored["scored"]:
        return None, False
    return scored["primary_steps"], scored["success"]


def action_counts(commands):
    return {
        "go": sum(1 for command in commands if command.startswith("go to ")),
        "open": sum(1 for command in commands if command.startswith("open ")),
        "take": sum(1 for command in commands if command.startswith("take ")),
    }


def containers_before_hit(commands, hit):
    """Receptacles touched by go/open up to and including the hit action."""
    if hit is None:
        used = commands
    else:
        used = commands[:hit]
    seen = []
    for command in used:
        if command.startswith("go to "):
            name = command[len("go to "):]
        elif command.startswith("open "):
            name = command[len("open "):]
        else:
            continue
        if name not in seen:
            seen.append(name)
    return seen


def make_pair(left, right, event="pickup"):
    left_score = score_episode(left, event=event)
    right_score = score_episode(right, event=event)
    valid = left_score["scored"] and right_score["scored"]
    record = {
        "valid": valid,
        "left": {key: value for key, value in left_score.items() if key != "commands"},
        "right": {key: value for key, value in right_score.items() if key != "commands"},
        "left_commands": left_score.get("commands") or [],
        "right_commands": right_score.get("commands") or [],
        "run_error": left.get("run_error") or right.get("run_error"),
    }
    if valid:
        record["steps_saved"] = left_score["primary_steps"] - right_score["primary_steps"]
    else:
        record["steps_saved"] = None
    return record


def summarize_pairs(rows, left_key="left", right_key="right"):
    valid = [row for row in rows if row.get("valid")]

    def arm(key):
        scored = [row[key] for row in valid]
        scores = [item["primary_steps"] for item in scored]
        return {
            "episodes": len(scored),
            "successes": sum(1 for item in scored if item["success"]),
            "timeouts": sum(1 for item in scored if item["timeout"]),
            "search_exhausted": sum(1 for item in scored if item["search_exhausted"]),
            "wins": sum(1 for item in scored if item["won"]),
            "mean_primary_steps": (sum(scores) / len(scores)) if scores else None,
            "total_primary_steps": sum(scores) if scores else 0,
        }

    slower = sum(1 for row in valid if row["steps_saved"] is not None and row["steps_saved"] < 0)
    return {
        "attempted_pairs": len(rows),
        "valid_pairs": len(valid),
        "error_pairs": len(rows) - len(valid),
        "left": arm(left_key),
        "right": arm(right_key),
        "total_steps_saved": sum(row["steps_saved"] or 0 for row in valid),
        "right_shorter": sum(1 for row in valid if row["steps_saved"] > 0),
        "tied": sum(1 for row in valid if row["steps_saved"] == 0),
        "right_slower": slower,
    }


def play(game, name, env=None, **kwargs):
    try:
        episode = run_episode(game, name, env=env, max_episode_steps=BUDGET, **kwargs)
        episode["run_error"] = None
        return episode
    except Exception:
        return {
            "game": game,
            "steps": [],
            "requests": [],
            "won": False,
            "stopped": "error",
            "object_type": None,
            "run_error": traceback.format_exc(),
        }


def task_folder_fields(path):
    """Object, destination, and room from a ``pick_and_place_simple`` path."""
    folder = path.split("/")[-3]
    rest = folder[len("pick_and_place_simple-"):]
    obj, _none, dest, room = rest.split("-")
    return obj, dest, int(room)


def select_probe_games(train_games, dev_games):
    """Two rooms per object type, first sorted trial in each chosen room.

    Rooms are the smallest and largest numeric room ids that still have a
    game after the five development paths are removed. The choice uses only
    the path names. One room can contain several destination folders; the
    kept trial is the first path in sorted order, and the destination label
    is taken from that same path.
    """
    excluded = set(dev_games)
    grouped = {}
    for path in train_games:
        if path in excluded:
            continue
        obj, dest, room = task_folder_fields(path)
        key = (obj, room)
        current = grouped.get(key)
        if current is None or path < current[0]:
            grouped[key] = (path, dest)
    by_object = defaultdict(list)
    for (obj, room), (path, dest) in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1], item[1][0])):
        by_object[obj].append((room, path, dest))
    chosen = []
    for obj in sorted(by_object):
        rooms = by_object[obj]
        picks = rooms if len(rooms) == 1 else [rooms[0], rooms[-1]]
        for room, path, dest in picks:
            chosen.append({
                "object": obj,
                "room": room,
                "destination": dest,
                "game": path,
            })
    return chosen


def _receptacle_type(name):
    return name.rsplit(" ", 1)[0].lower()


def _is_destination_command(command, destination):
    dest = destination.lower()
    if command.startswith("go to "):
        return _receptacle_type(command[len("go to "):]) == dest
    if command.startswith("open "):
        return _receptacle_type(command[len("open "):]) == dest
    return False


def split_deferred_destination(commands, destination, listing_steps, found=True):
    """Separate a listing prefix into kept commands and deferred destination actions.

    The kept sequence drops ``go``/``open`` actions at the destination.
    When the listing action itself is ``go to`` that destination, it is the
    discovery step and stays in the kept sequence. Savings can equal the
    number of removed actions while the kept commands still name different
    receptacles; callers compare the kept commands separately.
    """
    prefix = list(commands[:listing_steps] if found else commands)
    discovery = []
    body = prefix
    if found and prefix and prefix[-1].startswith("go to ") and _is_destination_command(prefix[-1], destination):
        discovery = [prefix[-1]]
        body = prefix[:-1]
    kept = []
    removed = []
    index = 0
    while index < len(body):
        command = body[index]
        if command.startswith("go to ") and _is_destination_command(command, destination):
            removed.append(command)
            index += 1
            if index < len(body):
                nxt = body[index]
                if nxt.startswith("open ") and _is_destination_command(nxt, destination):
                    removed.append(nxt)
                    index += 1
            continue
        kept.append(command)
        index += 1
    return kept + discovery, removed


def destination_actions_before_listing(commands, destination, listing_steps, found=True):
    """Count deferred destination ``go``/``open`` actions before first sight."""
    _kept, removed = split_deferred_destination(commands, destination, listing_steps, found)
    return len(removed)


def first_command_difference(left, right):
    """Return the first unequal command, with positions counted from 1."""
    for index, (one, other) in enumerate(zip(left, right), start=1):
        if one != other:
            return {"at": index, "left": one, "right": other, "left_length": len(left), "right_length": len(right)}
    if len(left) != len(right):
        index = min(len(left), len(right)) + 1
        return {
            "at": index,
            "left": left[index - 1] if index - 1 < len(left) else None,
            "right": right[index - 1] if index - 1 < len(right) else None,
            "left_length": len(left),
            "right_length": len(right),
        }
    return None


def listing_prefix(commands, listing_steps, found):
    return list(commands[:listing_steps] if found else commands)


def outcome_from_record(found, stopped, commands, budget=BUDGET):
    """Recover timeout and search-exhausted from a stored arm.

    This is the same rule as ``score_episode``. A short finished search has
    primary score 80 and ``search_exhausted``; it is not a timeout.
    """
    success = bool(found)
    timed_out = (not success) and (stopped == "step_limit" or len(commands) >= budget)
    return {
        "timeout": timed_out,
        "search_exhausted": (not success) and not timed_out,
    }


def with_outcome_flags(row):
    """Copy a stored row and fill timeout flags when an older file omitted them."""
    row = dict(row)
    if row.get("valid") and "original_timeout" not in row:
        flags = outcome_from_record(row["original_found"], row.get("stopped_original"), row["original_commands"])
        row["original_timeout"] = flags["timeout"]
        row["original_search_exhausted"] = flags["search_exhausted"]
        flags = outcome_from_record(
            row["destination_last_found"], row.get("stopped_destination_last"), row["destination_last_commands"],
        )
        row["destination_last_timeout"] = flags["timeout"]
        row["destination_last_search_exhausted"] = flags["search_exhausted"]
    return row


def compare_destination_deferral(row):
    """Check savings and the remaining command sequence as separate claims."""
    _obj, dest, _room = task_folder_fields(row["game"])
    kept, removed = split_deferred_destination(
        row["original_commands"], dest, row["original_steps_to_listing"], row["original_found"],
    )
    other = listing_prefix(
        row["destination_last_commands"], row["destination_last_steps_to_listing"], row["destination_last_found"],
    )
    difference = first_command_difference(kept, other)
    label = row.get("destination")
    return {
        "game": row["game"],
        "destination_from_path": dest,
        "destination_label": label,
        "destination_label_matches_path": (label or "").lower() == dest.lower(),
        "destination_actions_before_listing": len(removed),
        "steps_saved": row["steps_saved"],
        "savings_equal_destination_actions": row["steps_saved"] == len(removed),
        "sequence_matches_after_removing_destination": difference is None,
        "first_difference": difference,
    }


def expected_listing_commands(old_episode):
    """Old dev trace with failed takes removed, through the first listing."""
    expected = []
    for step in old_episode["steps"]:
        action = step.get("action")
        if not action:
            continue
        if listed_instances(step["observation"], old_episode["object_type"]):
            expected.append(action)
            break
        if action.startswith("take "):
            continue
        expected.append(action)
    return expected


def match_old_traces(rows, old_episodes):
    """Pair each new row with the old episode that has the same game path.

    An invalid row is reported as an error and is not compared with the next
    valid row. A valid row with no old episode is missing. Command mismatches
    are separate from both.
    """
    old_by_game = {}
    for old in old_episodes:
        old_by_game.setdefault(old["game"], old)
    errors = []
    missing = []
    divergences = []
    matched = []
    for row in rows:
        game = row.get("game")
        if not row.get("valid"):
            errors.append({"game": game, "index": row.get("index"), "run_error": row.get("run_error")})
            continue
        old = old_by_game.get(game)
        if old is None:
            missing.append({"game": game, "index": row.get("index")})
            continue
        expected = expected_listing_commands(old)
        actual = listing_prefix(row["original_commands"], row["original_steps_to_listing"], row["original_found"])
        if actual != expected:
            difference = first_command_difference(actual, expected)
            divergences.append({
                "game": game,
                "index": row.get("index"),
                "at": None if difference is None else difference["at"],
                "actual": None if difference is None else difference["left"],
                "expected": None if difference is None else difference["right"],
            })
        else:
            matched.append(game)
    return {
        "errors": errors,
        "missing": missing,
        "divergences": divergences,
        "matched_games": matched,
    }


def _median(values):
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return None
    mid = count // 2
    if count % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _discovery_command(commands, listing_steps, found):
    prefix = listing_prefix(commands, listing_steps, found)
    return prefix[-1] if prefix and found else None


def _order_row(game, index, original, moved):
    seen_original = score_episode(original, event="listed")
    seen_moved = score_episode(moved, event="listed")
    pickup_original = score_episode(original, event="pickup")
    pickup_moved = score_episode(moved, event="pickup")
    valid = seen_original["scored"] and seen_moved["scored"]
    row = {
        "index": index,
        "game": game,
        "object_type": original.get("object_type"),
        "valid": valid,
        "config": {
            "original": {"visit_order": "original", "skip_unlisted_take": True},
            "destination_last": {"visit_order": "destination_last", "skip_unlisted_take": True},
        },
        "run_error": original.get("run_error") or moved.get("run_error"),
    }
    if not valid:
        row["steps_saved"] = None
        return row
    hit_original = seen_original["primary_steps"] if seen_original["success"] else None
    row.update({
        "original_steps_to_listing": seen_original["primary_steps"],
        "original_found": seen_original["success"],
        "original_env_actions_to_listing": seen_original["env_actions"] if not seen_original["success"] else seen_original["primary_steps"],
        "original_steps_to_pickup": pickup_original["primary_steps"],
        "original_picked": pickup_original["success"],
        "original_containers": containers_before_hit(seen_original["commands"], hit_original),
        "original_action_counts": action_counts(seen_original["commands"]),
        "original_commands": seen_original["commands"],
        "destination_last_steps_to_listing": seen_moved["primary_steps"],
        "destination_last_found": seen_moved["success"],
        "destination_last_steps_to_pickup": pickup_moved["primary_steps"],
        "destination_last_picked": pickup_moved["success"],
        "destination_last_containers": containers_before_hit(
            seen_moved["commands"],
            seen_moved["primary_steps"] if seen_moved["success"] else None,
        ),
        "destination_last_action_counts": action_counts(seen_moved["commands"]),
        "destination_last_commands": seen_moved["commands"],
        "steps_saved": seen_original["primary_steps"] - seen_moved["primary_steps"],
        "stopped_original": seen_original["stopped"],
        "stopped_destination_last": seen_moved["stopped"],
        "original_timeout": seen_original["timeout"],
        "original_search_exhausted": seen_original["search_exhausted"],
        "destination_last_timeout": seen_moved["timeout"],
        "destination_last_search_exhausted": seen_moved["search_exhausted"],
    })
    return row


def _mean(values):
    return (sum(values) / len(values)) if values else None


def _write_json(path, payload, indent=2):
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(payload, handle, indent=indent)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def containers_by_room(rows):
    grouped = {}
    for row in rows:
        if not row.get("valid") or "original_containers" not in row:
            continue
        _obj, _dest, room = task_folder_fields(row["game"])
        grouped.setdefault(str(room), []).append(len(row["original_containers"]))
    return grouped


def summarize_listed_pairs(rows):
    """Summarize listing-step pairs from each row's own timeout flag.

    ``timeout`` and ``search_exhausted`` come from the row. A search that
    finishes early without the target keeps primary score 80 and is counted
    only as search-exhausted.
    """
    prepared = [with_outcome_flags(row) for row in rows]
    valid = [row for row in prepared if row.get("valid")]
    saved = [row["steps_saved"] for row in valid]
    return {
        "attempted_pairs": len(prepared),
        "valid_pairs": len(valid),
        "error_pairs": len(prepared) - len(valid),
        "original_found": sum(1 for row in valid if row["original_found"]),
        "destination_last_found": sum(1 for row in valid if row["destination_last_found"]),
        "total_steps_original": sum(row["original_steps_to_listing"] for row in valid),
        "total_steps_destination_last": sum(row["destination_last_steps_to_listing"] for row in valid),
        "total_steps_saved": sum(saved),
        "mean_original_steps_to_listing": _mean([row["original_steps_to_listing"] for row in valid]),
        "mean_destination_last_steps_to_listing": _mean([row["destination_last_steps_to_listing"] for row in valid]),
        "listing_steps_original": [row["original_steps_to_listing"] for row in valid],
        "listing_steps_destination_last": [row["destination_last_steps_to_listing"] for row in valid],
        "median_steps_saved": _median(saved),
        "timeouts_original": sum(1 for row in valid if row["original_timeout"]),
        "timeouts_destination_last": sum(1 for row in valid if row["destination_last_timeout"]),
        "search_exhausted_original": sum(1 for row in valid if row["original_search_exhausted"]),
        "search_exhausted_destination_last": sum(1 for row in valid if row["destination_last_search_exhausted"]),
        "destination_last_faster": sum(1 for item in saved if item > 0),
        "tied": sum(1 for item in saved if item == 0),
        "destination_last_slower": sum(1 for item in saved if item < 0),
    }


def finalize_order_rows(rows):
    """Attach outcome flags and the two destination-deferral checks."""
    prepared = []
    comparisons = []
    for row in rows:
        current = with_outcome_flags(row)
        if current.get("valid"):
            comparison = compare_destination_deferral(current)
            current["destination"] = comparison["destination_from_path"]
            current["destination_actions_before_listing"] = comparison["destination_actions_before_listing"]
            current["savings_equal_destination_actions"] = comparison["savings_equal_destination_actions"]
            current["sequence_matches_after_removing_destination"] = comparison["sequence_matches_after_removing_destination"]
            current["first_difference"] = comparison["first_difference"]
            current["original_discovery_command"] = _discovery_command(
                current["original_commands"], current["original_steps_to_listing"], current["original_found"],
            )
            current["destination_last_discovery_command"] = _discovery_command(
                current["destination_last_commands"],
                current["destination_last_steps_to_listing"],
                current["destination_last_found"],
            )
            comparisons.append(comparison)
        prepared.append(current)
    summary = summarize_listed_pairs(prepared)
    summary["savings_equal_destination_actions"] = sum(
        1 for item in comparisons if item["steps_saved"] != 0 and item["savings_equal_destination_actions"]
    )
    summary["savings_from_something_else"] = sum(
        1 for item in comparisons if not item["savings_equal_destination_actions"]
    )
    summary["sequence_matches"] = sum(
        1 for item in comparisons if item["sequence_matches_after_removing_destination"]
    )
    summary["sequence_mismatches"] = [
        {
            "game": item["game"],
            "destination": item["destination_from_path"],
            "first_difference": item["first_difference"],
        }
        for item in comparisons
        if not item["sequence_matches_after_removing_destination"]
    ]
    summary["destination_label_mismatches"] = [
        {
            "game": item["game"],
            "label": item["destination_label"],
            "path": item["destination_from_path"],
        }
        for item in comparisons
        if not item["destination_label_matches_path"]
    ]
    ranked = sorted(
        (item for item in comparisons if item["steps_saved"]),
        key=lambda item: item["steps_saved"],
        reverse=True,
    )
    largest = []
    for item in ranked[:2]:
        _obj, _dest, room = task_folder_fields(item["game"])
        largest.append({
            "object": _obj,
            "room": room,
            "steps_saved": item["steps_saved"],
            "game": item["game"],
        })
    summary["largest_savings"] = largest
    if summary["total_steps_saved"]:
        summary["largest_two_share"] = sum(item["steps_saved"] for item in largest) / summary["total_steps_saved"]
    else:
        summary["largest_two_share"] = None
    summary["original_containers_by_room"] = containers_by_room(prepared)
    return summary, prepared


def run_gated_dev_and_probe():
    os.makedirs(OUT, exist_ok=True)
    dev_games, _skipped = list_games("train")
    dev_games = dev_games[:5]
    dev_rows = []
    for index, game in enumerate(dev_games):
        print(f"DEVGATED {index}", flush=True)
        original = play(game, f"devgate-{index}-orig", visit_order="original", skip_unlisted_take=True)
        moved = play(game, f"devgate-{index}-dest", visit_order="destination_last", skip_unlisted_take=True)
        dev_rows.append(_order_row(game, index, original, moved))
    dev_summary, dev_rows = finalize_order_rows(dev_rows)
    dev_summary["skip_unlisted_take"] = True
    dev_summary["budget"] = BUDGET
    dev_summary["prior_ungated_result"] = {
        "mean_original": 25.0,
        "mean_destination_last": 23.0,
        "file": "dev_order_baseline.json",
    }
    dev_summary["predicted_from_old_traces"] = {
        "original": [13, 13, 17, 17, 17],
        "destination_last": [12, 12, 16, 16, 16],
        "means": [15.4, 14.4],
    }
    old_path = os.path.join(OUT, "dev_episodes.json")
    if os.path.exists(old_path):
        with open(old_path) as handle:
            old_episodes = json.load(handle)["episodes"]
        trace_match = match_old_traces(dev_rows, old_episodes)
        dev_summary["trace_match"] = trace_match
        dev_summary["gated_original_matches_old_trace_without_failed_takes"] = (
            trace_match["divergences"] == [] and trace_match["missing"] == []
        )
        dev_summary["first_divergences"] = trace_match["divergences"]
    _write_json(os.path.join(OUT, "dev_order_gated.json"), {"summary": dev_summary, "episodes": dev_rows})
    print("DEVGATED", json.dumps(dev_summary), flush=True)

    train_games, _skipped = list_games("train")
    manifest = select_probe_games(train_games, dev_games)
    manifest_path = os.path.join(OUT, "order_probe_manifest.json")
    with open(manifest_path, "w") as handle:
        json.dump({
            "rule": "After dropping the five development paths, each object type contributes the first sorted trial from its smallest room and, when a second room exists, from its largest room.",
            "skip_unlisted_take": True,
            "visit_orders": ["original", "destination_last"],
            "budget": BUDGET,
            "games": manifest,
        }, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    print(f"MANIFEST {len(manifest)}", flush=True)

    probe_rows = []
    for index, item in enumerate(manifest):
        print(f"PROBE {index} {item['object']} room {item['room']}", flush=True)
        original = play(item["game"], f"probe-{index}-orig", visit_order="original", skip_unlisted_take=True)
        moved = play(item["game"], f"probe-{index}-dest", visit_order="destination_last", skip_unlisted_take=True)
        row = _order_row(item["game"], index, original, moved)
        row["object"] = item["object"]
        row["room"] = item["room"]
        row["destination"] = item["destination"]
        probe_rows.append(row)
    probe_summary, probe_rows = finalize_order_rows(probe_rows)
    probe_summary["skip_unlisted_take"] = True
    probe_summary["objects"] = len({row["object"] for row in probe_rows})
    probe_summary["rooms"] = len({row["room"] for row in probe_rows})
    _write_json(os.path.join(OUT, "order_probe.json"), {"summary": probe_summary, "episodes": probe_rows})
    print("PROBE", json.dumps(probe_summary), flush=True)
    if dev_summary["error_pairs"] or probe_summary["error_pairs"]:
        raise SystemExit(3)


def nondestination_containers(commands, destination, listing_steps, found):
    """Unique non-destination receptacles touched through the listing action."""
    seen = []
    dest = destination.lower()
    for command in listing_prefix(commands, listing_steps, found):
        if command.startswith("go to "):
            name = command[len("go to "):]
        elif command.startswith("open "):
            name = command[len("open "):]
        else:
            continue
        if _receptacle_type(name) == dest or name in seen:
            continue
        seen.append(name)
    return seen


def _cheap_row(item, index, control, experiment):
    left = score_episode(control, event="listed")
    right = score_episode(experiment, event="listed")
    valid = left["scored"] and right["scored"]
    destination = item["destination"]
    row = {
        "index": index,
        "game": item["game"],
        "object": item["object"],
        "room": item["room"],
        "destination": destination,
        "valid": valid,
        "config": {
            "control": {"visit_order": "destination_last", "skip_unlisted_take": True},
            "cheap_first": {"visit_order": "cheap_first", "skip_unlisted_take": True},
        },
        "run_error": control.get("run_error") or experiment.get("run_error"),
    }
    if not valid:
        row["steps_saved"] = None
        row["containers_saved"] = None
        return row
    left_containers = nondestination_containers(
        left["commands"], destination, left["primary_steps"], left["success"],
    )
    right_containers = nondestination_containers(
        right["commands"], destination, right["primary_steps"], right["success"],
    )
    row.update({
        "control_steps_to_listing": left["primary_steps"],
        "control_found": left["success"],
        "control_timeout": left["timeout"],
        "control_search_exhausted": left["search_exhausted"],
        "control_stopped": left["stopped"],
        "control_commands": left["commands"],
        "control_nondestination_containers": left_containers,
        "control_nondestination_container_count": len(left_containers),
        "cheap_first_steps_to_listing": right["primary_steps"],
        "cheap_first_found": right["success"],
        "cheap_first_timeout": right["timeout"],
        "cheap_first_search_exhausted": right["search_exhausted"],
        "cheap_first_stopped": right["stopped"],
        "cheap_first_commands": right["commands"],
        "cheap_first_nondestination_containers": right_containers,
        "cheap_first_nondestination_container_count": len(right_containers),
        "steps_saved": left["primary_steps"] - right["primary_steps"],
        "containers_saved": len(left_containers) - len(right_containers),
    })
    return row


def summarize_cheap_rows(rows):
    valid = [row for row in rows if row.get("valid")]
    slower = [row for row in valid if row["steps_saved"] < 0]
    timeouts = [row for row in valid if row["control_timeout"] or row["cheap_first_timeout"]]
    return {
        "attempted_pairs": len(rows),
        "valid_pairs": len(valid),
        "error_pairs": len(rows) - len(valid),
        "skip_unlisted_take": True,
        "budget": BUDGET,
        "objects": len({row["object"] for row in rows}),
        "rooms": len({row["room"] for row in rows}),
        "control_found": sum(1 for row in valid if row["control_found"]),
        "cheap_first_found": sum(1 for row in valid if row["cheap_first_found"]),
        "total_steps_control": sum(row["control_steps_to_listing"] for row in valid),
        "total_steps_cheap_first": sum(row["cheap_first_steps_to_listing"] for row in valid),
        "total_steps_saved": sum(row["steps_saved"] for row in valid),
        "mean_steps_control": _mean([row["control_steps_to_listing"] for row in valid]),
        "mean_steps_cheap_first": _mean([row["cheap_first_steps_to_listing"] for row in valid]),
        "median_steps_saved": _median([row["steps_saved"] for row in valid]),
        "total_nondestination_containers_control": sum(row["control_nondestination_container_count"] for row in valid),
        "total_nondestination_containers_cheap_first": sum(row["cheap_first_nondestination_container_count"] for row in valid),
        "mean_nondestination_containers_control": _mean([row["control_nondestination_container_count"] for row in valid]),
        "mean_nondestination_containers_cheap_first": _mean([row["cheap_first_nondestination_container_count"] for row in valid]),
        "steps_faster": sum(1 for row in valid if row["steps_saved"] > 0),
        "steps_tied": sum(1 for row in valid if row["steps_saved"] == 0),
        "steps_slower": len(slower),
        "containers_fewer": sum(1 for row in valid if row["containers_saved"] > 0),
        "containers_tied": sum(1 for row in valid if row["containers_saved"] == 0),
        "containers_more": sum(1 for row in valid if row["containers_saved"] < 0),
        "timeouts_control": sum(1 for row in valid if row["control_timeout"]),
        "timeouts_cheap_first": sum(1 for row in valid if row["cheap_first_timeout"]),
        "search_exhausted_control": sum(1 for row in valid if row["control_search_exhausted"]),
        "search_exhausted_cheap_first": sum(1 for row in valid if row["cheap_first_search_exhausted"]),
        "slower_games": [
            {
                "game": row["game"],
                "object": row["object"],
                "room": row["room"],
                "control_steps": row["control_steps_to_listing"],
                "cheap_first_steps": row["cheap_first_steps_to_listing"],
                "steps_saved": row["steps_saved"],
            }
            for row in slower
        ],
        "timeout_games": [
            {
                "game": row["game"],
                "object": row["object"],
                "room": row["room"],
                "control_timeout": row["control_timeout"],
                "cheap_first_timeout": row["cheap_first_timeout"],
            }
            for row in timeouts
        ],
    }


def run_cheap_first():
    """Both arms gate takes and put the destination last. Only the remaining order changes.

    The manifest, including the frozen openable-type table, is written before
    the first episode.
    """
    from skill_handoff_alfworld.protocol import NEEDS_OPEN_TYPES

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "dev_order_gated.json")) as handle:
        dev_games = [row["game"] for row in json.load(handle)["episodes"]]
    with open(os.path.join(OUT, "order_probe_manifest.json")) as handle:
        probe_games = [item["game"] for item in json.load(handle)["games"]]
    train_games, _skipped = list_games("train")
    manifest = select_probe_games(train_games, list(dev_games) + list(probe_games))
    manifest_path = os.path.join(OUT, "cheap_first_manifest.json")
    _write_json(manifest_path, {
        "rule": (
            "Drop the five development games and the 77-game destination-last probe. "
            "Each remaining object type contributes the first sorted trial from its smallest "
            "remaining room and, when another room remains, from its largest remaining room."
        ),
        "excluded_development_games": len(dev_games),
        "excluded_probe_games": len(probe_games),
        "both_arms": {"skip_unlisted_take": True, "destination_placed_last": True, "budget": BUDGET},
        "control": "destination_last; other receptacles keep their original relative order",
        "experiment": "cheap_first",
        "type_table_frozen_before_results": {
            "source": "alfworld.gen.constants.OPENABLE_CLASS_LIST",
            "needs_open": sorted(NEEDS_OPEN_TYPES),
            "one_go": "every other receptacle type in the initial public list",
            "within_group": "original relative order",
        },
        "container_count": (
            "Unique non-destination receptacles touched by go or open through the listing action, "
            "including the receptacle that first lists the target when that receptacle is not the destination."
        ),
        "games": manifest,
    })
    print(f"CHEAP MANIFEST {len(manifest)}", flush=True)
    rows = []
    for index, item in enumerate(manifest):
        print(f"CHEAP {index} {item['object']} room {item['room']}", flush=True)
        control = play(item["game"], f"cheap-{index}-dest", visit_order="destination_last", skip_unlisted_take=True)
        experiment = play(item["game"], f"cheap-{index}-cheap", visit_order="cheap_first", skip_unlisted_take=True)
        rows.append(_cheap_row(item, index, control, experiment))
    summary = summarize_cheap_rows(rows)
    _write_json(os.path.join(OUT, "cheap_first.json"), {"summary": summary, "episodes": rows})
    print("CHEAP", json.dumps(summary), flush=True)
    if summary["error_pairs"]:
        raise SystemExit(3)


def write_offline_summaries():
    """Rebuild the saved order summaries from the stored commands."""
    probe_path = os.path.join(OUT, "order_probe.json")
    with open(probe_path) as handle:
        probe = json.load(handle)
    probe_summary, probe_rows = finalize_order_rows(probe["episodes"])
    probe_summary["skip_unlisted_take"] = True
    probe_summary["objects"] = len({row.get("object") for row in probe_rows})
    probe_summary["rooms"] = len({row.get("room") for row in probe_rows})
    _write_json(probe_path, {"summary": probe_summary, "episodes": probe_rows})

    dev_path = os.path.join(OUT, "dev_order_gated.json")
    with open(dev_path) as handle:
        dev = json.load(handle)
    with open(os.path.join(OUT, "dev_episodes.json")) as handle:
        old_episodes = json.load(handle)["episodes"]
    dev_summary, dev_rows = finalize_order_rows(dev["episodes"])
    trace_match = match_old_traces(dev_rows, old_episodes)
    dev_summary["skip_unlisted_take"] = True
    dev_summary["budget"] = dev.get("summary", {}).get("budget", BUDGET)
    dev_summary["prior_ungated_result"] = dev.get("summary", {}).get("prior_ungated_result")
    dev_summary["predicted_from_old_traces"] = dev.get("summary", {}).get("predicted_from_old_traces")
    dev_summary["trace_match"] = trace_match
    dev_summary["gated_original_matches_old_trace_without_failed_takes"] = (
        trace_match["divergences"] == [] and trace_match["missing"] == []
    )
    dev_summary["first_divergences"] = trace_match["divergences"]
    _write_json(dev_path, {"summary": dev_summary, "episodes": dev_rows})
    return {"probe": probe_summary, "dev": dev_summary}


_PDDL_OBJECT = re.compile(r"\(objectType\s+(\S+)\s+(\S+)\)")
_PDDL_IN = re.compile(r"\(inReceptacle\s+(\S+)\s+(\S+)\)")
B2_BOOTSTRAP_RESAMPLES = 10000
B2_BOOTSTRAP_SEED = 0
B2_TOP_TWO_ROOM_SHARE_MAX = 0.5
B2_NEAR_ORACLE_CONTAINERS = 0.5


# PDDL names the fixture. The text initial list names the basin the agent can visit.
PDDL_RECEPTACLE_ALIASES = {
    "sink": "sinkbasin",
    "bathtub": "bathtubbasin",
}


def _pddl_word(symbol):
    head = symbol.split("_bar__", 1)[0]
    if head.endswith("Type"):
        head = head[:-4]
    word = head.lower()
    return PDDL_RECEPTACLE_ALIASES.get(word, word)


def placement_types(pddl_text, object_type):
    """Receptacle types that contain the object in one training PDDL state."""
    wanted = object_type.lower()
    objects = {
        obj for obj, typ in _PDDL_OBJECT.findall(pddl_text)
        if not obj.startswith("?") and not typ.startswith("?") and _pddl_word(typ) == wanted
    }
    found = set()
    for obj, receptacle in _PDDL_IN.findall(pddl_text):
        if obj.startswith("?") or receptacle.startswith("?"):
            continue
        if obj in objects:
            found.add(_pddl_word(receptacle))
    return found


def build_type_table(train_games, excluded_object_rooms):
    """Count training games by object type and receptacle type.

    ``excluded_object_rooms`` are ``(object, room)`` pairs. Every trial in an
    excluded pair is omitted, so an evaluation room does not vote.
    """
    counts = defaultdict(lambda: defaultdict(int))
    rooms = defaultdict(set)
    used = []
    for path in train_games:
        obj, _dest, room = task_folder_fields(path)
        key = (obj.lower(), room)
        if key in excluded_object_rooms:
            continue
        with open(os.path.join(os.path.dirname(path), "initial_state.pddl")) as handle:
            found = placement_types(handle.read(), obj.lower())
        for receptacle in found:
            require_known_receptacle(receptacle + " 1")
            counts[obj.lower()][receptacle] += 1
        rooms[obj.lower()].add(room)
        used.append(path)
    plain = {
        obj: dict(sorted(table.items()))
        for obj, table in sorted(counts.items())
    }
    return plain, {obj: sorted(values) for obj, values in rooms.items()}, used


def oracle_receptacles(game, object_type, name="oracle-facts"):
    """Privileged receptacle names for the diagnostic arm only."""
    import textworld
    import textworld.gym
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

    request = textworld.EnvInfos(facts=True)
    env_id = textworld.gym.register_games(
        [game],
        request,
        max_episode_steps=2,
        name=name,
        wrappers=[AlfredDemangler(shuffle=False)],
    )
    env = textworld.gym.make(env_id)
    try:
        _observation, info = env.reset()
        facts = info["facts"]
    finally:
        env.close()
    locations = set()
    receptacles = []
    prefix = object_type.lower() + " "
    for fact in facts:
        args = [arg.name for arg in fact.arguments]
        if fact.name == "objectatlocation" and args[0].startswith(prefix):
            locations.add(args[1])
        elif fact.name == "receptacleatlocation":
            receptacles.append((args[0], args[1]))
    return [name for name, loc in receptacles if loc in locations]


def same_problem(episodes):
    """Both arms must be the same game, goal, budget, and initial receptacle list."""
    if len(episodes) < 2:
        return False
    games = [episode.get("game") for episode in episodes]
    types = [episode.get("object_type") for episode in episodes]
    budgets = [episode.get("budget") for episode in episodes]
    initial = [tuple(episode.get("initial_receptacles") or ()) for episode in episodes]
    if any(value is None for value in games + types + budgets):
        return False
    if not initial[0]:
        return False
    return len(set(games)) == 1 and len(set(types)) == 1 and len(set(budgets)) == 1 and len(set(initial)) == 1


def _discovery_type(commands, listing_steps, found):
    command = _discovery_command(commands, listing_steps, found)
    if not command:
        return None
    if command.startswith("go to "):
        name = command[len("go to "):]
    elif command.startswith("open "):
        name = command[len("open "):]
    else:
        return None
    return require_known_receptacle(name)


def _arm_metrics(episode, destination):
    seen = score_episode(episode, event="listed")
    containers = []
    if seen["scored"]:
        containers = nondestination_containers(
            seen["commands"], destination, seen["primary_steps"], seen["success"],
        )
    return {
        "scored": seen["scored"],
        "steps": seen["primary_steps"],
        "found": seen["success"],
        "timeout": seen["timeout"],
        "search_exhausted": seen["search_exhausted"],
        "stopped": seen["stopped"],
        "commands": seen.get("commands") or [],
        "containers": containers,
        "container_count": len(containers),
    }


def bootstrap_mean_ci(values, resamples=B2_BOOTSTRAP_RESAMPLES, seed=B2_BOOTSTRAP_SEED):
    if not values:
        return None
    rng = random.Random(seed)
    count = len(values)
    means = []
    for _draw in range(resamples):
        total = 0.0
        for _item in range(count):
            total += values[rng.randrange(count)]
        means.append(total / count)
    means.sort()
    low = int(0.025 * (resamples - 1))
    high = int(0.975 * (resamples - 1))
    return [means[low], means[high]]


def _pair_tally(rows, left_key, right_key):
    diffs = [row[left_key] - row[right_key] for row in rows]
    return {
        "mean_difference": _mean(diffs),
        "median_difference": _median(diffs),
        "fewer": sum(1 for value in diffs if value > 0),
        "tied": sum(1 for value in diffs if value == 0),
        "more": sum(1 for value in diffs if value < 0),
        "ci95": bootstrap_mean_ci(diffs),
    }


def summarize_b2(rows):
    """Summarize B1, B2, and Oracle from per-episode commands."""
    valid = []
    for row in rows:
        if not row.get("valid"):
            continue
        current = dict(row)
        for arm in ("b1", "b2", "oracle"):
            current[arm + "_container_count"] = len(nondestination_containers(
                current[arm + "_commands"],
                current["destination"],
                current[arm + "_steps"],
                current[arm + "_found"],
            ))
        valid.append(current)
    eligible = [row for row in valid if row.get("has_statistics")]
    held_out = [row for row in valid if not row.get("has_statistics")]

    def block(group):
        if not group:
            return {"episodes": 0}
        container = _pair_tally(group, "b1_container_count", "b2_container_count")
        steps = _pair_tally(group, "b1_steps", "b2_steps")
        by_room = defaultdict(int)
        for row in group:
            by_room[row["room"]] += row["b1_container_count"] - row["b2_container_count"]
        ranked = sorted(by_room.items(), key=lambda item: item[1], reverse=True)
        net = sum(by_room.values())
        top = ranked[:2]
        share = (sum(value for _room, value in top) / net) if net else None
        groups = {"one_go": [], "needs_open": [], "not_found": []}
        by_object = defaultdict(list)
        for row in group:
            kind = row.get("b1_discovery_type")
            if kind in NEEDS_OPEN_TYPES:
                bucket = "needs_open"
            elif kind is None:
                bucket = "not_found"
            else:
                bucket = "one_go"
            groups[bucket].append(row)
            by_object[row["object"]].append(row)
        return {
            "episodes": len(group),
            "mean_containers_b1": _mean([row["b1_container_count"] for row in group]),
            "mean_containers_b2": _mean([row["b2_container_count"] for row in group]),
            "mean_containers_oracle": _mean([row["oracle_container_count"] for row in group]),
            "median_containers_b1": _median([row["b1_container_count"] for row in group]),
            "median_containers_b2": _median([row["b2_container_count"] for row in group]),
            "median_containers_oracle": _median([row["oracle_container_count"] for row in group]),
            "total_containers_b1": sum(row["b1_container_count"] for row in group),
            "total_containers_b2": sum(row["b2_container_count"] for row in group),
            "total_containers_oracle": sum(row["oracle_container_count"] for row in group),
            "mean_steps_b1": _mean([row["b1_steps"] for row in group]),
            "mean_steps_b2": _mean([row["b2_steps"] for row in group]),
            "mean_steps_oracle": _mean([row["oracle_steps"] for row in group]),
            "median_steps_b1": _median([row["b1_steps"] for row in group]),
            "median_steps_b2": _median([row["b2_steps"] for row in group]),
            "total_steps_b1": sum(row["b1_steps"] for row in group),
            "total_steps_b2": sum(row["b2_steps"] for row in group),
            "total_steps_oracle": sum(row["oracle_steps"] for row in group),
            "containers_vs_b1": container,
            "steps_vs_b1": steps,
            "top_two_rooms": [{"room": room, "container_difference": value} for room, value in top],
            "top_two_room_share": share,
            "timeouts_b1": sum(1 for row in group if row["b1_timeout"]),
            "timeouts_b2": sum(1 for row in group if row["b2_timeout"]),
            "timeouts_oracle": sum(1 for row in group if row["oracle_timeout"]),
            "search_exhausted_b1": sum(1 for row in group if row["b1_search_exhausted"]),
            "search_exhausted_b2": sum(1 for row in group if row["b2_search_exhausted"]),
            "search_exhausted_oracle": sum(1 for row in group if row["oracle_search_exhausted"]),
            "by_discovery": {
                kind: {
                    "episodes": len(members),
                    "mean_container_difference": _mean([
                        row["b1_container_count"] - row["b2_container_count"] for row in members
                    ]),
                    "mean_step_difference": _mean([
                        row["b1_steps"] - row["b2_steps"] for row in members
                    ]),
                }
                for kind, members in groups.items()
            },
            "by_object": [
                {
                    "object": obj,
                    "episodes": len(members),
                    "mean_container_difference": _mean([
                        row["b1_container_count"] - row["b2_container_count"] for row in members
                    ]),
                    "mean_step_difference": _mean([
                        row["b1_steps"] - row["b2_steps"] for row in members
                    ]),
                    "containers_fewer": sum(
                        1 for row in members if row["b1_container_count"] > row["b2_container_count"]
                    ),
                    "containers_tied": sum(
                        1 for row in members if row["b1_container_count"] == row["b2_container_count"]
                    ),
                    "containers_more": sum(
                        1 for row in members if row["b1_container_count"] < row["b2_container_count"]
                    ),
                }
                for obj, members in sorted(by_object.items())
            ],
            "slower_containers": [
                {
                    "game": row["game"],
                    "object": row["object"],
                    "room": row["room"],
                    "b1_containers": row["b1_container_count"],
                    "b2_containers": row["b2_container_count"],
                    "b1_steps": row["b1_steps"],
                    "b2_steps": row["b2_steps"],
                }
                for row in group
                if row["b2_container_count"] > row["b1_container_count"]
            ],
        }

    decision_block = block(eligible)
    containers_down = (
        decision_block.get("mean_containers_b1") is not None
        and decision_block.get("mean_containers_b2") is not None
        and decision_block["mean_containers_b1"] > decision_block["mean_containers_b2"]
    )
    actions_down = (
        decision_block.get("mean_steps_b1") is not None
        and decision_block.get("mean_steps_b2") is not None
        and decision_block["mean_steps_b1"] > decision_block["mean_steps_b2"]
    )
    ci = (decision_block.get("containers_vs_b1") or {}).get("ci95")
    ci_positive = bool(ci) and ci[0] > 0
    share = decision_block.get("top_two_room_share")
    concentrated = share is not None and share > B2_TOP_TWO_ROOM_SHARE_MAX
    near_oracle = (
        decision_block.get("mean_containers_oracle") is not None
        and abs(decision_block["mean_containers_b1"] - decision_block["mean_containers_oracle"]) <= B2_NEAR_ORACLE_CONTAINERS
        and abs(decision_block["mean_containers_b2"] - decision_block["mean_containers_oracle"]) <= B2_NEAR_ORACLE_CONTAINERS
    )
    if containers_down and actions_down and ci_positive and not concentrated:
        label = "b2_beats_b1"
    elif actions_down and not containers_down:
        label = "actions_only"
    else:
        label = "b2_does_not_beat_b1"
    return {
        "attempted_pairs": len(rows),
        "valid_pairs": len(valid),
        "error_pairs": len(rows) - len(valid),
        "decision_set": decision_block,
        "held_out_object_types": block(held_out),
        "decision": {
            "label": label,
            "containers_down": containers_down,
            "actions_down": actions_down,
            "container_ci_above_zero": ci_positive,
            "concentrated_in_two_rooms": concentrated,
            "near_oracle": near_oracle,
            "thresholds": {
                "top_two_room_share_max": B2_TOP_TWO_ROOM_SHARE_MAX,
                "near_oracle_mean_containers": B2_NEAR_ORACLE_CONTAINERS,
                "bootstrap_resamples": B2_BOOTSTRAP_RESAMPLES,
                "bootstrap_seed": B2_BOOTSTRAP_SEED,
            },
        },
    }


def recompute_cheap_totals(episodes):
    """Rebuild the 75-game comparison from stored commands, not the summary."""
    control_steps = []
    cheap_steps = []
    control_containers = []
    cheap_containers = []
    for row in episodes:
        destination = row["destination"]
        control_steps.append(row["control_steps_to_listing"])
        cheap_steps.append(row["cheap_first_steps_to_listing"])
        control_containers.append(len(nondestination_containers(
            row["control_commands"], destination, row["control_steps_to_listing"], row["control_found"],
        )))
        cheap_containers.append(len(nondestination_containers(
            row["cheap_first_commands"], destination, row["cheap_first_steps_to_listing"], row["cheap_first_found"],
        )))
    step_diff = [left - right for left, right in zip(control_steps, cheap_steps)]
    container_diff = [left - right for left, right in zip(control_containers, cheap_containers)]
    return {
        "episodes": len(episodes),
        "total_steps_control": sum(control_steps),
        "total_steps_cheap_first": sum(cheap_steps),
        "total_containers_control": sum(control_containers),
        "total_containers_cheap_first": sum(cheap_containers),
        "steps_faster": sum(1 for value in step_diff if value > 0),
        "steps_tied": sum(1 for value in step_diff if value == 0),
        "steps_slower": sum(1 for value in step_diff if value < 0),
        "containers_fewer": sum(1 for value in container_diff if value > 0),
        "containers_tied": sum(1 for value in container_diff if value == 0),
        "containers_more": sum(1 for value in container_diff if value < 0),
    }


def run_b2():
    """Compare B1, within-layer target counts, and an oracle on the frozen 75 games.

    The count table is written before any evaluation episode. It omits every
    trial whose object type and room match an evaluation game.
    """
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "cheap_first_manifest.json")) as handle:
        evaluation = json.load(handle)["games"]
    excluded = {(item["object"].lower(), item["room"]) for item in evaluation}
    train_games, _skipped = list_games("train")
    table, stat_rooms, used_paths = build_type_table(train_games, excluded)
    for item in evaluation:
        obj = item["object"].lower()
        if item["room"] in set(stat_rooms.get(obj, [])):
            raise RuntimeError("evaluation room leaked into the statistics: %s %s" % (obj, item["room"]))
    manifest = {
        "rule": (
            "Evaluation games are the frozen 75-game cheap-first manifest. "
            "Statistics use every other train pick_and_place_simple trial whose "
            "object type and room are not an evaluation pair. Counts are game-level "
            "votes from initial_state.pddl. B2 reorders only inside a B1 cost layer. "
            "Oracle reads privileged facts and is not used to build the table."
        ),
        "decision_set": (
            "Games whose object type has at least one statistics room. "
            "Object types with an empty row are an identity check, not the decision set."
        ),
        "thresholds": {
            "top_two_room_share_max": B2_TOP_TWO_ROOM_SHARE_MAX,
            "near_oracle_mean_containers": B2_NEAR_ORACLE_CONTAINERS,
            "bootstrap_resamples": B2_BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": B2_BOOTSTRAP_SEED,
        },
        "needs_open": sorted(NEEDS_OPEN_TYPES),
        "statistics_games": len(used_paths),
        "statistics_rooms": stat_rooms,
        "type_counts": table,
        "games": evaluation,
    }
    manifest_path = os.path.join(OUT, "b2_manifest.json")
    _write_json(manifest_path, manifest)
    print("B2 MANIFEST %s stats %s" % (len(evaluation), len(used_paths)), flush=True)
    rows = []
    for index, item in enumerate(evaluation):
        print("B2 %s %s room %s" % (index, item["object"], item["room"]), flush=True)
        counts = table.get(item["object"].lower(), {})
        b1 = play(
            item["game"], "b2-%s-b1" % index,
            visit_order="cheap_first", skip_unlisted_take=True,
        )
        b2 = play(
            item["game"], "b2-%s-b2" % index,
            visit_order="target_conditional", skip_unlisted_take=True, type_counts=counts,
        )
        try:
            first = oracle_receptacles(
                item["game"],
                b1.get("object_type") or item["object"].lower(),
                name="oracle-facts-%s" % index,
            )
            if not first:
                raise RuntimeError("oracle found no receptacle")
            oracle = play(
                item["game"], "b2-%s-oracle" % index,
                visit_order="oracle", skip_unlisted_take=True, oracle_first=first,
            )
            oracle_error = None
        except Exception:
            oracle = {"game": item["game"], "run_error": traceback.format_exc(), "steps": [], "requests": []}
            oracle_error = oracle["run_error"]
        aligned = same_problem([b1, b2, oracle]) and not (b1.get("run_error") or b2.get("run_error") or oracle_error)
        destination = item["destination"]
        left = _arm_metrics(b1, destination)
        middle = _arm_metrics(b2, destination)
        right = _arm_metrics(oracle, destination)
        valid = aligned and left["scored"] and middle["scored"] and right["scored"]
        row = {
            "index": index,
            "game": item["game"],
            "object": item["object"],
            "room": item["room"],
            "destination": destination,
            "has_statistics": bool(counts),
            "valid": valid,
            "budget": b1.get("budget"),
            "object_type": b1.get("object_type"),
            "initial_receptacles": b1.get("initial_receptacles"),
            "oracle_first": first if oracle_error is None else None,
            "run_error": b1.get("run_error") or b2.get("run_error") or oracle_error,
            "config": {
                "b1": {"visit_order": "cheap_first", "skip_unlisted_take": True},
                "b2": {"visit_order": "target_conditional", "skip_unlisted_take": True},
                "oracle": {"visit_order": "oracle", "skip_unlisted_take": True},
            },
        }
        if not valid:
            rows.append(row)
            continue
        if not same_problem([b1, b2, oracle]):
            row["valid"] = False
            row["run_error"] = "arms do not share game, object type, budget, and initial receptacles"
            rows.append(row)
            continue
        row.update({
            "b1_steps": left["steps"],
            "b1_found": left["found"],
            "b1_timeout": left["timeout"],
            "b1_search_exhausted": left["search_exhausted"],
            "b1_commands": left["commands"],
            "b1_containers": left["containers"],
            "b2_steps": middle["steps"],
            "b2_found": middle["found"],
            "b2_timeout": middle["timeout"],
            "b2_search_exhausted": middle["search_exhausted"],
            "b2_commands": middle["commands"],
            "b2_containers": middle["containers"],
            "oracle_steps": right["steps"],
            "oracle_found": right["found"],
            "oracle_timeout": right["timeout"],
            "oracle_search_exhausted": right["search_exhausted"],
            "oracle_commands": right["commands"],
            "oracle_containers": right["containers"],
            "b1_discovery_type": _discovery_type(left["commands"], left["steps"], left["found"]),
        })
        rows.append(row)
    summary = summarize_b2(rows)
    _write_json(os.path.join(OUT, "b2_compare.json"), {"summary": summary, "episodes": rows})
    print("B2", json.dumps(summary["decision"]), flush=True)
    print("B2SET", json.dumps({
        "episodes": summary["decision_set"].get("episodes"),
        "containers": [
            summary["decision_set"].get("total_containers_b1"),
            summary["decision_set"].get("total_containers_b2"),
            summary["decision_set"].get("total_containers_oracle"),
        ],
        "steps": [
            summary["decision_set"].get("total_steps_b1"),
            summary["decision_set"].get("total_steps_b2"),
            summary["decision_set"].get("total_steps_oracle"),
        ],
        "held_out": summary["held_out_object_types"].get("episodes"),
    }), flush=True)
    if summary["error_pairs"]:
        raise SystemExit(3)


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if command == "summarize":
        report = write_offline_summaries()
        print(json.dumps(report, ensure_ascii=False), flush=True)
        if report["probe"]["sequence_mismatches"] or report["probe"]["error_pairs"]:
            raise SystemExit(1)
        return
    if command == "cheap-first":
        run_cheap_first()
        return
    if command == "b2":
        run_b2()
        return
    if command == "probe":
        run_gated_dev_and_probe()
        return
    raise SystemExit("usage: python -m skill_handoff_alfworld.run_paired [summarize|cheap-first|b2|probe]")


if __name__ == "__main__":
    main()
