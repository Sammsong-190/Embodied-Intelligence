"""Scoring checks for the paired evaluation.

The 59-game file is the regression oracle. Synthetic episodes cover an
exception, a finished search that never finds the target, and a success on
the 80th action.
"""

import json
import os
import unittest

from skill_handoff_alfworld.protocol import (
    KNOWN_RECEPTACLE_TYPES,
    NEEDS_OPEN_TYPES,
    ONE_GO_TYPES,
    order_cheap_first,
    order_target_conditional,
)
from skill_handoff_alfworld.run_paired import (
    _order_row,
    compare_destination_deferral,
    destination_actions_before_listing,
    finalize_order_rows,
    make_pair,
    match_old_traces,
    nondestination_containers,
    placement_types,
    play,
    recompute_cheap_totals,
    same_problem,
    score_episode,
    select_probe_games,
    summarize_listed_pairs,
    summarize_pairs,
)

INITIAL = (
    "-= Welcome to TextWorld, ALFRED! =-\n\n"
    "You are in the middle of a room. Looking quickly around you, you see a bed 1.\n\n"
    "Your task is to: put a alarmclock in desk."
)

OUTPUTS = os.path.join(os.path.dirname(__file__), "..", "outputs")
SAVED = os.path.join(OUTPUTS, "paired_gate.json")
PROBE = os.path.join(OUTPUTS, "order_probe.json")
DEV_GATED = os.path.join(OUTPUTS, "dev_order_gated.json")
CHEAP = os.path.join(OUTPUTS, "cheap_first.json")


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
        found = episode(
            ["go to sidetable 1"],
            ["You arrive at sidetable 1. On the sidetable 1, you see a alarmclock 1."],
            "pickup",
        )
        row = _order_row("/games/exhausted.tw-pddl", 0, missed, found)
        summary = summarize_listed_pairs([row])
        self.assertEqual(summary["timeouts_original"], 0)
        self.assertEqual(summary["search_exhausted_original"], 1)
        self.assertEqual(summary["total_steps_original"], 80)
        self.assertFalse(row["original_timeout"])
        self.assertTrue(row["original_search_exhausted"])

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

    def test_equal_step_savings_can_hide_a_different_container(self):
        row = {
            "valid": True,
            "game": "/data/train/pick_and_place_simple-AlarmClock-None-Desk-1/trial_a/game.tw-pddl",
            "destination": "SideTable",
            "original_found": True,
            "destination_last_found": True,
            "original_steps_to_listing": 3,
            "destination_last_steps_to_listing": 3,
            "steps_saved": 0,
            "original_commands": ["go to bed 1", "go to drawer 1", "go to sidetable 1"],
            "destination_last_commands": ["go to bed 1", "go to shelf 1", "go to sidetable 1"],
        }
        comparison = compare_destination_deferral(row)
        self.assertTrue(comparison["savings_equal_destination_actions"])
        self.assertFalse(comparison["destination_label_matches_path"])
        self.assertFalse(comparison["sequence_matches_after_removing_destination"])
        self.assertEqual(comparison["first_difference"]["at"], 2)
        self.assertEqual(comparison["first_difference"]["left"], "go to drawer 1")
        self.assertEqual(comparison["first_difference"]["right"], "go to shelf 1")

    def test_second_episode_error_still_matches_the_third_by_path(self):
        listing = "On the sidetable 1, you see a alarmclock 1."

        def old_episode(game, actions):
            steps = [{"action": None, "observation": "start"}]
            for action in actions[:-1]:
                observation = "Nothing happens." if action.startswith("take ") else "You arrive at somewhere."
                steps.append({"action": action, "observation": observation})
            steps.append({"action": actions[-1], "observation": listing})
            return {"game": game, "object_type": "alarmclock", "steps": steps}

        game_a = "/games/a.tw-pddl"
        game_b = "/games/b.tw-pddl"
        game_c = "/games/c.tw-pddl"
        report = match_old_traces(
            [
                {
                    "valid": True,
                    "game": game_a,
                    "index": 0,
                    "original_found": True,
                    "original_steps_to_listing": 2,
                    "original_commands": ["go to bed 1", "go to sidetable 1"],
                },
                {"valid": False, "game": game_b, "index": 1, "run_error": "boom"},
                {
                    "valid": True,
                    "game": game_c,
                    "index": 2,
                    "original_found": True,
                    "original_steps_to_listing": 2,
                    "original_commands": ["go to shelf 1", "go to sidetable 1"],
                },
            ],
            [
                old_episode(game_a, ["go to bed 1", "take alarmclock 1 from bed 1", "go to sidetable 1"]),
                old_episode(game_b, ["go to desk 1", "go to drawer 1"]),
                old_episode(game_c, ["go to shelf 1", "take alarmclock 1 from shelf 1", "go to sidetable 1"]),
            ],
        )
        self.assertEqual([item["game"] for item in report["errors"]], [game_b])
        self.assertEqual(report["missing"], [])
        self.assertEqual(report["divergences"], [])
        self.assertEqual(report["matched_games"], [game_a, game_c])

    def test_second_batch_skips_games_already_used(self):
        root = "/data/train/"
        paths = [
            root + "pick_and_place_simple-AlarmClock-None-Desk-%d/trial_a/game.tw-pddl" % room
            for room in (1, 2, 3, 4)
        ]
        first = select_probe_games(paths, [])
        self.assertEqual([item["room"] for item in first], [1, 4])
        second = select_probe_games(paths, [item["game"] for item in first])
        self.assertEqual([item["room"] for item in second], [2, 3])

    def test_cheap_first_keeps_order_within_each_group(self):
        names = ["drawer 2", "desk 1", "cabinet 1", "sidetable 1", "drawer 1", "fridge 1"]
        self.assertEqual(
            order_cheap_first(names, "desk"),
            ["sidetable 1", "drawer 2", "cabinet 1", "drawer 1", "fridge 1", "desk 1"],
        )

    def test_saved_order_records_recompute_without_a_rerun(self):
        with open(PROBE) as handle:
            probe = json.load(handle)
        summary, _rows = finalize_order_rows(probe["episodes"])
        self.assertEqual(summary["valid_pairs"], 77)
        self.assertEqual(summary["total_steps_original"], 1207)
        self.assertEqual(summary["total_steps_destination_last"], 1077)
        self.assertEqual(summary["total_steps_saved"], 130)
        self.assertEqual(summary["destination_last_faster"], 30)
        self.assertEqual(summary["tied"], 47)
        self.assertEqual(summary["destination_last_slower"], 0)
        self.assertEqual(summary["timeouts_original"], 0)
        self.assertEqual(summary["timeouts_destination_last"], 0)
        self.assertEqual(summary["search_exhausted_original"], 0)
        self.assertEqual(summary["search_exhausted_destination_last"], 0)
        self.assertEqual(summary["sequence_mismatches"], [])
        self.assertEqual(summary["destination_label_mismatches"], [])
        self.assertEqual(summary["median_steps_saved"], 0)
        self.assertEqual(summary["savings_equal_destination_actions"], 30)
        self.assertEqual(summary["savings_from_something_else"], 0)

        with open(DEV_GATED) as handle:
            dev = json.load(handle)
        dev_summary, _dev_rows = finalize_order_rows(dev["episodes"])
        self.assertEqual(dev_summary["original_containers_by_room"]["307"], [10, 10])
        self.assertEqual(dev_summary["original_containers_by_room"]["310"], [11, 11, 11])

    def test_unknown_receptacle_type_is_rejected(self):
        with self.assertRaises(ValueError):
            order_cheap_first(["mysterybox 1", "desk 1"], "desk")
        with self.assertRaises(ValueError):
            order_target_conditional(["mysterybox 1"], "desk", "alarmclock", {})

    def test_go_and_open_count_as_one_container(self):
        names = nondestination_containers(
            ["go to drawer 1", "open drawer 1", "go to desk 1"],
            "shelf",
            3,
            True,
        )
        self.assertEqual(names, ["drawer 1", "desk 1"])

    def test_arms_must_share_the_problem(self):
        shared = {
            "game": "/games/a.tw-pddl",
            "object_type": "alarmclock",
            "budget": 80,
            "initial_receptacles": ["bed 1", "desk 1"],
        }
        self.assertTrue(same_problem([dict(shared), dict(shared)]))
        other = dict(shared)
        other["initial_receptacles"] = ["desk 1", "bed 1"]
        self.assertFalse(same_problem([shared, other]))

    def test_target_counts_reorder_only_inside_a_cost_layer(self):
        names = ["drawer 2", "desk 1", "cabinet 1", "sidetable 1", "drawer 1", "countertop 1"]
        self.assertEqual(
            order_target_conditional(names, "desk", "alarmclock", {}),
            order_cheap_first(names, "desk"),
        )
        ordered = order_target_conditional(names, "desk", "alarmclock", {
            "sidetable": 5,
            "countertop": 1,
            "drawer": 3,
        })
        self.assertEqual(
            ordered,
            ["sidetable 1", "countertop 1", "drawer 2", "drawer 1", "cabinet 1", "desk 1"],
        )
        self.assertTrue(ONE_GO_TYPES.isdisjoint(NEEDS_OPEN_TYPES))
        self.assertEqual(len(KNOWN_RECEPTACLE_TYPES), 37)

    def test_placement_counts_use_only_the_named_object(self):
        text = "\n".join([
            "(objectType AlarmClock_bar__a AlarmClockType)",
            "(objectType CellPhone_bar__b CellPhoneType)",
            "(inReceptacle AlarmClock_bar__a Sink_bar__c)",
            "(inReceptacle CellPhone_bar__b Drawer_bar__d)",
            "(inReceptacle ?o ?r)",
        ])
        self.assertEqual(placement_types(text, "alarmclock"), {"sinkbasin"})

    def test_saved_cheap_first_totals_come_from_commands(self):
        with open(CHEAP) as handle:
            episodes = json.load(handle)["episodes"]
        totals = recompute_cheap_totals(episodes)
        self.assertEqual(totals["episodes"], 75)
        self.assertEqual(totals["total_steps_control"], 1007)
        self.assertEqual(totals["total_steps_cheap_first"], 438)
        self.assertEqual(totals["total_containers_control"], 659)
        self.assertEqual(totals["total_containers_cheap_first"], 391)
        self.assertEqual(
            (totals["steps_faster"], totals["steps_tied"], totals["steps_slower"]),
            (32, 34, 9),
        )
        self.assertEqual(
            (totals["containers_fewer"], totals["containers_tied"], totals["containers_more"]),
            (32, 32, 11),
        )


if __name__ == "__main__":
    unittest.main()
