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


def destination_actions_before_listing(commands, destination, listing_steps, found=True):
    """Count ``go``/``open`` actions at the task destination before first sight.

    Folder names are CamelCase and commands are lowercase, so the type word
    is compared case-insensitively. A final ``go to`` that itself reveals the
    object is the discovery step and is not part of this cost.
    """
    used = list(commands[:listing_steps] if found else commands)
    dest = destination.lower()
    if used and used[-1].startswith("go to ") and _receptacle_type(used[-1][len("go to "):]) == dest:
        used = used[:-1]
    cost = 0
    index = 0
    while index < len(used):
        command = used[index]
        if command.startswith("go to ") and _receptacle_type(command[len("go to "):]) == dest:
            cost += 1
            index += 1
            if index < len(used):
                nxt = used[index]
                if nxt.startswith("open ") and _receptacle_type(nxt[len("open "):]) == dest:
                    cost += 1
                    index += 1
            continue
        index += 1
    return cost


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
    })
    return row


def _mean(values):
    return (sum(values) / len(values)) if values else None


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
    dev_valid = [row for row in dev_rows if row["valid"]]
    dev_summary = {
        "attempted_pairs": len(dev_rows),
        "valid_pairs": len(dev_valid),
        "error_pairs": len(dev_rows) - len(dev_valid),
        "skip_unlisted_take": True,
        "budget": BUDGET,
        "original_found": sum(1 for row in dev_valid if row["original_found"]),
        "destination_last_found": sum(1 for row in dev_valid if row["destination_last_found"]),
        "mean_original_steps_to_listing": _mean([row["original_steps_to_listing"] for row in dev_valid]),
        "mean_destination_last_steps_to_listing": _mean([row["destination_last_steps_to_listing"] for row in dev_valid]),
        "listing_steps_original": [row["original_steps_to_listing"] for row in dev_valid],
        "listing_steps_destination_last": [row["destination_last_steps_to_listing"] for row in dev_valid],
        "timeouts_original": sum(1 for row in dev_valid if row["original_steps_to_listing"] == BUDGET and not row["original_found"]),
        "timeouts_destination_last": sum(1 for row in dev_valid if row["destination_last_steps_to_listing"] == BUDGET and not row["destination_last_found"]),
        "destination_last_slower": sum(1 for row in dev_valid if row["steps_saved"] < 0),
        "prior_ungated_result": {"mean_original": 25.0, "mean_destination_last": 23.0, "file": "dev_order_baseline.json"},
        "predicted_from_old_traces": {"original": [13, 13, 17, 17, 17], "destination_last": [12, 12, 16, 16, 16], "means": [15.4, 14.4]},
    }
    old_path = os.path.join(OUT, "dev_episodes.json")
    if os.path.exists(old_path):
        with open(old_path) as handle:
            old_episodes = json.load(handle)["episodes"]
        divergences = []
        for row, old in zip(dev_valid, old_episodes):
            expected = []
            for step in old["steps"]:
                action = step.get("action")
                if not action:
                    continue
                observation = step["observation"]
                if listed_instances(observation, old["object_type"]):
                    expected.append(action)
                    break
                if action.startswith("take "):
                    continue
                expected.append(action)
            actual = row["original_commands"][:row["original_steps_to_listing"]]
            if actual != expected:
                mismatch_at = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), min(len(actual), len(expected)))
                divergences.append({
                    "index": row["index"],
                    "at": mismatch_at,
                    "actual": actual[mismatch_at] if mismatch_at < len(actual) else None,
                    "expected": expected[mismatch_at] if mismatch_at < len(expected) else None,
                })
        dev_summary["gated_original_matches_old_trace_without_failed_takes"] = not divergences
        dev_summary["first_divergences"] = divergences
    with open(os.path.join(OUT, "dev_order_gated.json"), "w") as handle:
        json.dump({"summary": dev_summary, "episodes": dev_rows}, handle, indent=2)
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
    probe_valid = [row for row in probe_rows if row["valid"]]
    only_destination = 0
    other_gain = 0
    for row in probe_valid:
        if not row["original_found"]:
            continue
        _obj, dest, _room = task_folder_fields(row["game"])
        row["destination"] = dest
        cost = destination_actions_before_listing(
            row["original_commands"], dest, row["original_steps_to_listing"], found=True,
        )
        row["destination_actions_before_listing"] = cost
        if row["steps_saved"] == 0:
            continue
        if row["steps_saved"] == cost:
            only_destination += 1
        else:
            other_gain += 1
    probe_summary = {
        "attempted_pairs": len(probe_rows),
        "valid_pairs": len(probe_valid),
        "error_pairs": len(probe_rows) - len(probe_valid),
        "skip_unlisted_take": True,
        "objects": len({row["object"] for row in probe_rows}),
        "rooms": len({row["room"] for row in probe_rows}),
        "original_found": sum(1 for row in probe_valid if row["original_found"]),
        "destination_last_found": sum(1 for row in probe_valid if row["destination_last_found"]),
        "mean_original_steps_to_listing": _mean([row["original_steps_to_listing"] for row in probe_valid]),
        "mean_destination_last_steps_to_listing": _mean([row["destination_last_steps_to_listing"] for row in probe_valid]),
        "timeouts_original": sum(1 for row in probe_valid if not row["original_found"]),
        "timeouts_destination_last": sum(1 for row in probe_valid if not row["destination_last_found"]),
        "destination_last_slower": sum(1 for row in probe_valid if row["steps_saved"] < 0),
        "destination_last_faster": sum(1 for row in probe_valid if row["steps_saved"] > 0),
        "tied": sum(1 for row in probe_valid if row["steps_saved"] == 0),
        "savings_equal_destination_visits": only_destination,
        "savings_from_something_else": other_gain,
    }
    # Drop full command lists from the summary file's bulk by keeping them; the file is the record.
    with open(os.path.join(OUT, "order_probe.json"), "w") as handle:
        json.dump({"summary": probe_summary, "episodes": probe_rows}, handle)
    print("PROBE", json.dumps(probe_summary), flush=True)
    if dev_summary["error_pairs"] or probe_summary["error_pairs"]:
        raise SystemExit(3)


def main():
    run_gated_dev_and_probe()


if __name__ == "__main__":
    main()
