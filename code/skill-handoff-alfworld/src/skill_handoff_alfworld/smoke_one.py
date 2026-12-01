"""Run one complete ALFWorld text episode and save the public trajectory.

The action sequence is the walkthrough stored in that game file. It is used
only to prove the text backend can finish an episode. The later behavior
policy does not read walkthroughs.
"""

import json
import os

import textworld
import textworld.gym
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

GAME = (
    "/home/songhaoxuan/embodied-nav/data/alfworld/json_2.1.1/train/"
    "pick_and_place_simple-AlarmClock-None-Desk-307/"
    "trial_T20190907_072303_146844/game.tw-pddl"
)
OUT = "/home/songhaoxuan/embodied-nav/code/skill-handoff-alfworld/outputs"


def main():
    with open(GAME) as handle:
        gamedata = json.load(handle)
    actions = list(gamedata["walkthrough"])

    request_infos = textworld.EnvInfos(
        feedback=True,
        description=True,
        inventory=True,
        admissible_commands=True,
        facts=True,
        won=True,
        lost=True,
    )
    env_id = textworld.gym.register_games(
        [GAME],
        request_infos,
        max_episode_steps=20,
        name="smoke-one",
        wrappers=[AlfredDemangler(shuffle=False)],
    )
    env = textworld.gym.make(env_id)
    obs, infos = env.reset()

    public = [{"step": 0, "action": None, "observation": obs}]
    verify = [{
        "step": 0,
        "admissible_commands": infos.get("admissible_commands"),
        "inventory": infos.get("inventory"),
        "facts": [str(f) for f in (infos.get("facts") or [])],
        "won": infos.get("won"),
    }]
    print("OBS0")
    print(obs)
    print("--- admissible ---")
    for cmd in infos.get("admissible_commands") or []:
        print(" ", cmd)

    done = False
    for i, action in enumerate(actions, start=1):
        obs, score, done, infos = env.step(action)
        public.append({
            "step": i,
            "action": action,
            "observation": obs,
            "score": score,
            "done": bool(done),
        })
        verify.append({
            "step": i,
            "action": action,
            "admissible_commands": infos.get("admissible_commands"),
            "inventory": infos.get("inventory"),
            "facts": [str(f) for f in (infos.get("facts") or [])],
            "won": infos.get("won"),
            "lost": infos.get("lost"),
        })
        print(f"\nACTION {i}: {action}")
        print(obs)
        print("done", done, "won", infos.get("won"), "score", score)
        if done:
            break

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "smoke_public_trajectory.json"), "w") as handle:
        json.dump({"game": GAME, "actions": actions, "public": public, "done": bool(done)}, handle, indent=2)
    with open(os.path.join(OUT, "smoke_verification_only.json"), "w") as handle:
        json.dump({"note": "admissible commands, facts, and inventory are verification only", "steps": verify}, handle, indent=2)
    print("SAVED", bool(done))


if __name__ == "__main__":
    main()
