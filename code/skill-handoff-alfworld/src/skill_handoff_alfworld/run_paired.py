"""Paired gate on the same 59 games, then a dev-only visit-order check.

Both arms share the start text, the receptacle order, and the 80-step budget.
The gated arm skips `take` when the latest public contents do not list the
goal. The primary score is the number of environment actions until the first
successful pickup. A step-limit stop counts as 80. Full-task `won` is recorded
separately and is not the primary score.
"""

import json
import os
import traceback

from skill_handoff_alfworld.protocol import listed_instances
from skill_handoff_alfworld.run_pilot import list_games, run_episode

OUT = "/home/songhaoxuan/embodied-nav/code/skill-handoff-alfworld/outputs"
BUDGET = 80


def score_episode(episode, budget=BUDGET):
    actions = [step for step in episode["steps"] if step.get("action")]
    issued = sum(1 for item in episode["requests"] if item.get("issued"))
    skipped = sum(1 for item in episode["requests"] if item.get("skipped_unlisted"))
    for index, step in enumerate(actions, start=1):
        if step["observation"].startswith("You pick up the "):
            return {
                "primary_steps": index,
                "success": True,
                "timeout": False,
                "search_exhausted": False,
                "env_actions": len(actions),
                "won": bool(episode.get("won")),
                "stopped": episode.get("stopped"),
                "issued_takes": issued,
                "skipped_takes": skipped,
                "commands": [step["action"] for step in actions],
            }
    timed_out = episode.get("stopped") == "step_limit" or len(actions) >= budget
    return {
        "primary_steps": budget if timed_out else len(actions),
        "success": False,
        "timeout": bool(timed_out),
        "search_exhausted": not timed_out,
        "env_actions": len(actions),
        "won": bool(episode.get("won")),
        "stopped": episode.get("stopped"),
        "issued_takes": issued,
        "skipped_takes": skipped,
        "commands": [step["action"] for step in actions],
        "last_observation": actions[-1]["observation"] if actions else "",
    }


def steps_until_listed(episode, budget=BUDGET):
    object_type = episode["object_type"]
    actions = [step for step in episode["steps"] if step.get("action")]
    for index, step in enumerate(actions, start=1):
        if listed_instances(step["observation"], object_type):
            return index, True
    timed_out = episode.get("stopped") == "step_limit" or len(actions) >= budget
    return (budget if timed_out else len(actions)), False


def arm_summary(rows):
    scores = [row["primary_steps"] for row in rows]
    return {
        "episodes": len(rows),
        "successes": sum(1 for row in rows if row["success"]),
        "timeouts": sum(1 for row in rows if row["timeout"]),
        "search_exhausted": sum(1 for row in rows if row["search_exhausted"]),
        "wins": sum(1 for row in rows if row["won"]),
        "mean_primary_steps": (sum(scores) / len(scores)) if scores else None,
        "total_primary_steps": sum(scores),
        "issued_takes": sum(row["issued_takes"] for row in rows),
        "skipped_takes": sum(row["skipped_takes"] for row in rows),
    }


def play(game, name, **kwargs):
    try:
        episode = run_episode(game, name, max_episode_steps=BUDGET, **kwargs)
        episode["run_error"] = None
        return episode
    except Exception:
        return {"game": game, "steps": [], "requests": [], "won": False, "stopped": "error",
                "object_type": None, "run_error": traceback.format_exc()}


def main():
    os.makedirs(OUT, exist_ok=True)
    paired = []
    errors = 0
    for split in ("valid_seen", "valid_unseen"):
        games, skipped = list_games(split)
        print(f"SPLIT {split} {len(games)} skipped {skipped}", flush=True)
        for index, game in enumerate(games):
            print(f"PAIR {split} {index}", flush=True)
            original = play(game, f"pair-{split}-{index}-orig", skip_unlisted_take=False)
            gated = play(game, f"pair-{split}-{index}-gate", skip_unlisted_take=True)
            if original.get("run_error") or gated.get("run_error"):
                errors += 1
            original_score = score_episode(original)
            gated_score = score_episode(gated)
            original_goes = [cmd for cmd in original_score["commands"] if not cmd.startswith("take ")]
            gated_goes = [cmd for cmd in gated_score["commands"] if not cmd.startswith("take ")]
            shorter, longer = (original_goes, gated_goes) if len(original_goes) <= len(gated_goes) else (gated_goes, original_goes)
            row = {
                "split": split,
                "index": index,
                "game": game,
                "object_type": original.get("object_type"),
                "original": {key: value for key, value in original_score.items() if key != "commands"},
                "gated": {key: value for key, value in gated_score.items() if key != "commands"},
                "steps_saved": original_score["primary_steps"] - gated_score["primary_steps"],
                "same_navigation_order": longer[:len(shorter)] == shorter,
                "run_error": original.get("run_error") or gated.get("run_error"),
            }
            if "Tomato-None-Microwave" in game:
                row["tomato"] = {
                    "original_commands": original_score["commands"],
                    "gated_trace": [
                        {"action": step["action"], "observation": step["observation"]}
                        for step in gated.get("steps", [])
                        if step.get("action")
                    ],
                }
            paired.append(row)

    by_split = {}
    for split in ("valid_seen", "valid_unseen"):
        rows = [row for row in paired if row["split"] == split]
        by_split[split] = {
            "original": arm_summary([row["original"] for row in rows]),
            "gated": arm_summary([row["gated"] for row in rows]),
            "total_steps_saved": sum(row["steps_saved"] for row in rows),
            "gated_shorter": sum(1 for row in rows if row["steps_saved"] > 0),
            "tied": sum(1 for row in rows if row["steps_saved"] == 0),
            "gated_longer": sum(1 for row in rows if row["steps_saved"] < 0),
            "order_mismatches": sum(1 for row in rows if not row["same_navigation_order"]),
        }
    overall_rows = paired
    overall = {
        "original": arm_summary([row["original"] for row in overall_rows]),
        "gated": arm_summary([row["gated"] for row in overall_rows]),
        "total_steps_saved": sum(row["steps_saved"] for row in overall_rows),
        "gated_shorter": sum(1 for row in overall_rows if row["steps_saved"] > 0),
        "tied": sum(1 for row in overall_rows if row["steps_saved"] == 0),
        "gated_longer": sum(1 for row in overall_rows if row["steps_saved"] < 0),
        "order_mismatches": sum(1 for row in overall_rows if not row["same_navigation_order"]),
        "run_errors": errors,
    }
    with open(os.path.join(OUT, "paired_gate.json"), "w") as handle:
        json.dump({"by_split": by_split, "overall": overall, "episodes": paired}, handle)
    print("PAIRED", json.dumps({"by_split": by_split, "overall": overall}), flush=True)

    dev_games, _skipped = list_games("train")
    dev_rows = []
    for index, game in enumerate(dev_games[:5]):
        print(f"DEVORDER {index}", flush=True)
        original = play(game, f"devorder-{index}-orig", visit_order="original")
        moved = play(game, f"devorder-{index}-dest", visit_order="destination_last")
        original_steps, original_found = steps_until_listed(original)
        moved_steps, moved_found = steps_until_listed(moved)
        dev_rows.append({
            "index": index,
            "game": game,
            "object_type": original.get("object_type"),
            "original_steps_to_listing": original_steps,
            "original_found": original_found,
            "destination_last_steps_to_listing": moved_steps,
            "destination_last_found": moved_found,
            "steps_saved": original_steps - moved_steps,
            "run_error": original.get("run_error") or moved.get("run_error"),
        })
    dev_summary = {
        "episodes": len(dev_rows),
        "original_found": sum(1 for row in dev_rows if row["original_found"]),
        "destination_last_found": sum(1 for row in dev_rows if row["destination_last_found"]),
        "mean_original": sum(row["original_steps_to_listing"] for row in dev_rows) / len(dev_rows),
        "mean_destination_last": sum(row["destination_last_steps_to_listing"] for row in dev_rows) / len(dev_rows),
        "total_steps_saved": sum(row["steps_saved"] for row in dev_rows),
    }
    with open(os.path.join(OUT, "dev_order_baseline.json"), "w") as handle:
        json.dump({"summary": dev_summary, "episodes": dev_rows}, handle, indent=2)
    print("DEVORDER", json.dumps(dev_summary), flush=True)
    if errors:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
