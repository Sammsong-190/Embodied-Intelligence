"""Scoring checks for the paired evaluation.

The 59-game file is the regression oracle. Synthetic episodes cover an
exception, a finished search that never finds the target, and a success on
the 80th action.
"""

import json
import os
import unittest

from skill_handoff_alfworld.run_paired import (
    destination_actions_before_listing,
    make_pair,
    play,
    score_episode,
    select_probe_games,
    summarize_pairs,
)

INITIAL = (
    "-= Welcome to TextWorld, ALFRED! =-\n\n"
    "You are in the middle of a room. Looking quickly around you, you see a bed 1.\n\n"
    "Your task is to: put a alarmclock in desk."
)

SAVED = os.path.join(
    os.path.dirname(__file__), "..", "outputs", "paired_gate.json"
)


def episode(actions, observations, stopped, object_type="alarmclock", run_error=None):
    steps = [{"action": None, "observation": "init", "done": False}]
    for action, observation in zip(actions, observations):
        steps.append({"action": action, "observation": observation, "done": False})
    return {
        "steps": steps,
        "requests": [],
        "won": False,
        "stopped": stopped,
        "object_type": object_type,
        "run_error": run_error,
    }


class Boom(object):
    def reset(self):
        return INITIAL, {"admissible_commands": [], "won": False}

    def step(self, command):
        raise RuntimeError("boom on " + command)


class PairedScoring(unittest.TestCase):
    def test_exception_on_the_first_step_leaves_no_valid_pair(self):
        failed = play("fake", "boom", env=Boom(), visit_order="original", skip_unlisted_take=True)
        other = episode(["go to bed 1"], ["You pick up the alarmclock 1 from the bed 1."], "pickup")
        summary = summarize_pairs([make_pair(failed, other)])
        self.assertEqual(summary["attempted_pairs"], 1)
        self.assertEqual(summary["valid_pairs"], 0)
        self.assertEqual(summary["error_pairs"], 1)
        self.assertIsNone(summary["left"]["mean_primary_steps"])
        self.assertEqual(summary["left"]["total_primary_steps"], 0)

    def test_finished_search_without_the_target_scores_the_budget(self):
        missed = episode(
            ["go to bed 1", "go to desk 1", "go to drawer 1"],
            ["Nothing happens.", "Nothing happens.", "Nothing happens."],
            "visited_all",
        )
        scored = score_episode(missed, event="pickup")
        listed = score_episode(missed, event="listed")
        self.assertEqual(scored["primary_steps"], 80)
        self.assertEqual(scored["env_actions"], 3)
        self.assertFalse(scored["success"])
        self.assertTrue(scored["search_exhausted"])
        self.assertEqual(listed["primary_steps"], 80)
        self.assertFalse(listed["success"])

    def test_success_on_the_80th_action_stays_a_success(self):
        actions = ["go to bed %d" % i for i in range(1, 80)]
        observations = ["Nothing happens."] * 79
        actions.append("take alarmclock 1 from sidetable 1")
        observations.append("You pick up the alarmclock 1 from the sidetable 1.")
        scored = score_episode(episode(actions, observations, "step_limit"))
        self.assertEqual(len(actions), 80)
        self.assertEqual(scored["primary_steps"], 80)
        self.assertTrue(scored["success"])
        self.assertFalse(scored["timeout"])

    def test_saved_gate_totals_stay_1204_and_804(self):
        with open(SAVED) as handle:
            payload = json.load(handle)
        episodes = payload["episodes"]
        self.assertEqual(len(episodes), 59)
        original_steps = 0
        gated_steps = 0
        original_success = 0
        gated_success = 0
        for episode_row in episodes:
            for arm, step_total, success_total in (
                ("original", "original_steps", "original_success"),
                ("gated", "gated_steps", "gated_success"),
            ):
                row = episode_row[arm]
                self.assertTrue(row["success"] or row["timeout"])
                if row["success"]:
                    self.assertLessEqual(row["primary_steps"], row["env_actions"])
                    self.assertFalse(row["timeout"])
                else:
                    self.assertEqual(row["primary_steps"], 80)
            original_steps += episode_row["original"]["primary_steps"]
            gated_steps += episode_row["gated"]["primary_steps"]
            original_success += int(episode_row["original"]["success"])
            gated_success += int(episode_row["gated"]["success"])
        self.assertEqual(original_steps, 1204)
        self.assertEqual(gated_steps, 804)
        self.assertEqual(original_success, 58)
        self.assertEqual(gated_success, 59)

    def test_probe_destination_comes_from_the_chosen_game(self):
        root = "/data/train/"
        side = root + "pick_and_place_simple-AlarmClock-None-SideTable-329/trial_a/game.tw-pddl"
        desk = root + "pick_and_place_simple-AlarmClock-None-Desk-329/trial_b/game.tw-pddl"
        later = root + "pick_and_place_simple-AlarmClock-None-Desk-410/trial_a/game.tw-pddl"
        chosen = select_probe_games([side, desk, later], [])
        self.assertEqual([item["room"] for item in chosen], [329, 410])
        self.assertEqual(chosen[0]["destination"], "Desk")
        self.assertEqual(chosen[0]["game"], desk)
        self.assertEqual(chosen[1]["destination"], "Desk")

    def test_destination_cost_matches_lowercase_commands(self):
        commands = ["go to desk 1", "go to drawer 1", "open drawer 1", "go to sidetable 1"]
        self.assertEqual(destination_actions_before_listing(commands, "Desk", 4), 1)
        self.assertEqual(destination_actions_before_listing(commands, "Desk", 1), 0)


if __name__ == "__main__":
    unittest.main()
