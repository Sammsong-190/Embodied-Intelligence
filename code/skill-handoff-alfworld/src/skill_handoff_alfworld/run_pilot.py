"""Collect the frozen policy's take requests on held-out text games.

Development games are the first five sorted train games. Evaluation games
are every valid_seen and valid_unseen pick_and_place_simple text game.
The tracker never receives admissible commands, facts, or the post-step
feedback.
"""

import json
import os
import traceback

import textworld
import textworld.gym
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

from skill_handoff_alfworld.protocol import (
    already_satisfied,
    arrived_receptacle,
    choose_take,
    goal_type,
    label_success,
    receptacles_of,
    tracker_predicts_success,
)

DATA = "/home/songhaoxuan/embodied-nav/data/alfworld/json_2.1.1"
OUT = "/home/songhaoxuan/embodied-nav/code/skill-handoff-alfworld/outputs"
EXPECTED_TAKE_PREFIXES = ("You pick up the ",)
EXPECTED_TAKE_EXACT = {"Nothing happens."}


def list_games(split):
    root = os.path.join(DATA, split)
    games = []
    skipped = 0
    for dirpath, _dirs, files in os.walk(root):
        if "pick_and_place_simple" not in dirpath:
            continue
        if "movable" in dirpath or "Sliced" in dirpath:
            continue
        if "game.tw-pddl" not in files:
            continue
        path = os.path.join(dirpath, "game.tw-pddl")
        with open(path) as handle:
            meta = json.load(handle)
        if not meta.get("solvable"):
            skipped += 1
            continue
        games.append(path)
    games.sort()
    return games, skipped


def make_env(game, name):
    request_infos = textworld.EnvInfos(
        feedback=True,
        admissible_commands=True,
        won=True,
        lost=True,
    )
    env_id = textworld.gym.register_games(
        [game],
        request_infos,
        max_episode_steps=80,
        name=name,
        wrappers=[AlfredDemangler(shuffle=False)],
    )
    return textworld.gym.make(env_id)


def take_feedback_known(text):
    return text in EXPECTED_TAKE_EXACT or text.startswith(EXPECTED_TAKE_PREFIXES)


def run_episode(game, name):
    env = make_env(game, name)
    observation, infos = env.reset()
    public = [observation]
    steps = [{"action": None, "observation": observation}]
    requests = []
    unexpected = []
    object_type = goal_type(observation)
    done = False
    for receptacle in receptacles_of(observation):
        if done:
            break
        observation, _score, done, infos = env.step(f"go to {receptacle}")
        public.append(observation)
        steps.append({"action": f"go to {receptacle}", "observation": observation})
        if observation == "Nothing happens.":
            observation, _score, done, infos = env.step(f"open {receptacle}")
            public.append(observation)
            steps.append({"action": f"open {receptacle}", "observation": observation})
            if observation == "Nothing happens.":
                continue
            if not observation.startswith("You open the "):
                unexpected.append(observation)
                break
        elif f"The {receptacle} is closed." in observation:
            observation, _score, done, infos = env.step(f"open {receptacle}")
            public.append(observation)
            steps.append({"action": f"open {receptacle}", "observation": observation})
            if not observation.startswith("You open the "):
                unexpected.append(observation)
                break
        elif not observation.startswith("You arrive at "):
            unexpected.append(observation)
            break
        if arrived_receptacle(observation) != receptacle:
            unexpected.append(observation)
            break
        if already_satisfied(public, object_type):
            requests.append({
                "receptacle": receptacle,
                "already_satisfied": True,
                "issued": False,
            })
            break
        command, condition = choose_take(observation, object_type, receptacle)
        predicts = tracker_predicts_success(public, command)
        admissible = list(infos.get("admissible_commands") or [])
        observation, _score, done, infos = env.step(command)
        if not take_feedback_known(observation):
            unexpected.append(observation)
        success = label_success(observation)
        requests.append({
            "receptacle": receptacle,
            "already_satisfied": False,
            "issued": True,
            "condition": condition,
            "request": command,
            "public_history_before_request": list(public),
            "tracker_predicts_success": predicts,
            "execution_feedback": observation,
            "label_success": success,
            "verification_only": {
                "command_in_admissible_before_step": command in admissible,
            },
        })
        public.append(observation)
        steps.append({"action": command, "observation": observation})
        if success:
            break
    return {
        "game": game,
        "object_type": object_type,
        "done": bool(done),
        "won": bool(infos.get("won")),
        "steps": steps,
        "requests": requests,
        "unexpected_feedback": unexpected,
    }


def summarize(episodes):
    issued = []
    for episode in episodes:
        for request in episode["requests"]:
            if request.get("issued"):
                issued.append(request)
    success = sum(1 for item in issued if item["label_success"])
    failure = sum(1 for item in issued if not item["label_success"])
    false_accept = sum(
        1 for item in issued
        if item["tracker_predicts_success"] and not item["label_success"]
    )
    false_reject = sum(
        1 for item in issued
        if (not item["tracker_predicts_success"]) and item["label_success"]
    )
    satisfied = sum(
        1 for episode in episodes for item in episode["requests"]
        if item.get("already_satisfied")
    )
    conditions = {}
    for item in issued:
        conditions[item["condition"]] = conditions.get(item["condition"], 0) + 1
    return {
        "episodes": len(episodes),
        "issued_requests": len(issued),
        "successes": success,
        "failures": failure,
        "tracker_false_accept": false_accept,
        "tracker_false_reject": false_reject,
        "already_satisfied": satisfied,
        "issue_conditions": conditions,
        "unexpected_feedback": sum(len(ep["unexpected_feedback"]) for ep in episodes),
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    dev_games, dev_skipped = list_games("train")
    dev_games = dev_games[:5]
    dev_episodes = []
    for index, game in enumerate(dev_games):
        print(f"DEV {index} {game}", flush=True)
        episode = run_episode(game, f"dev-{index}")
        episode["split"] = "train_dev"
        episode["index"] = index
        dev_episodes.append(episode)
        print(" requests", len([r for r in episode["requests"] if r.get("issued")]),
              "unexpected", len(episode["unexpected_feedback"]), flush=True)
    dev_summary = summarize(dev_episodes)
    dev_summary["skipped_unsolvable"] = dev_skipped
    with open(os.path.join(OUT, "dev_episodes.json"), "w") as handle:
        json.dump({"summary": dev_summary, "episodes": dev_episodes}, handle, indent=2)
    print("DEV", json.dumps(dev_summary), flush=True)
    if dev_summary["unexpected_feedback"]:
        raise SystemExit(2)

    eval_episodes = []
    for split in ("valid_seen", "valid_unseen"):
        games, skipped = list_games(split)
        print(f"SPLIT {split} games {len(games)} skipped {skipped}", flush=True)
        for index, game in enumerate(games):
            print(f"EVAL {split} {index}", flush=True)
            try:
                episode = run_episode(game, f"{split}-{index}")
                episode["error"] = None
            except Exception:
                episode = {
                    "game": game,
                    "requests": [],
                    "steps": [],
                    "unexpected_feedback": [],
                    "error": traceback.format_exc(),
                }
            episode["split"] = split
            episode["index"] = index
            eval_episodes.append(episode)
        eval_episodes[-1]["skipped_unsolvable_in_split"] = skipped

    by_split = {}
    for split in ("valid_seen", "valid_unseen"):
        by_split[split] = summarize([ep for ep in eval_episodes if ep["split"] == split])
    overall = summarize(eval_episodes)
    payload = {"by_split": by_split, "overall": overall, "episodes": eval_episodes}
    with open(os.path.join(OUT, "eval_episodes.json"), "w") as handle:
        json.dump(payload, handle)
    print("EVAL", json.dumps({"by_split": by_split, "overall": overall}), flush=True)


if __name__ == "__main__":
    main()
