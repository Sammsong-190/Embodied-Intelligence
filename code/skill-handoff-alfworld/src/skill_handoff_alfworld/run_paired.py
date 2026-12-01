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
import sys
import traceback
from collections import defaultdict

from skill_handoff_alfworld.protocol import listed_instances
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
    if command == "probe":
        run_gated_dev_and_probe()
        return
    raise SystemExit("usage: python -m skill_handoff_alfworld.run_paired [summarize|cheap-first|probe]")


if __name__ == "__main__":
    main()
