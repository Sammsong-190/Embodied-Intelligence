"""Regression checks for the review of commit bc54b53.

The saved evaluation trajectories stay the acceptance set. The two boundary
checks use a fake environment and hand-written public sentences.
"""

import json
import os
import unittest

from skill_handoff_alfworld.protocol import tracker_predicts_success
from skill_handoff_alfworld.run_pilot import run_episode, summarize

SAVED = os.path.join(
    os.path.dirname(__file__), "..", "outputs", "eval_episodes.json"
)

INITIAL = (
    "-= Welcome to TextWorld, ALFRED! =-\n\n"
    "You are in the middle of a room. Looking quickly around you, you see a bed 1.\n\n"
    "Your task is to: put a alarmclock in desk."
)


class StopAfterDone(object):
    """Minimal env: the step that sets done must be the last step."""

    def __init__(self, done_on):
        self.done_on = done_on
        self.calls = []
        self.done = False

    def reset(self):
        return INITIAL, {"admissible_commands": [], "won": False}

    def step(self, command):
        if self.done:
            raise AssertionError("step after termination: " + command)
        self.calls.append(command)
        self.done = len(self.calls) >= self.done_on
        return "Nothing happens.", 0, self.done, {"admissible_commands": [], "won": False}


class ReviewFixes(unittest.TestCase):
    def test_no_step_after_the_step_that_ends_the_episode(self):
        env = StopAfterDone(done_on=1)
        episode = run_episode("fake", "stop-1", env=env, max_episode_steps=1)
        self.assertEqual(env.calls, ["go to bed 1"])
        self.assertEqual(episode["stopped"], "step_limit")
        self.assertEqual(episode["env_actions"], 1)

    def test_no_take_after_open_hits_the_step_limit(self):
        env = StopAfterDone(done_on=2)
        episode = run_episode("fake", "stop-2", env=env, max_episode_steps=2)
        self.assertEqual(env.calls, ["go to bed 1", "open bed 1"])
        self.assertNotIn("take alarmclock 1 from bed 1", env.calls)
        self.assertEqual(episode["env_actions"], 2)

    def test_same_object_from_the_wrong_receptacle_is_not_success(self):
        history = [
            "You arrive at sidetable 3. On the sidetable 3, you see a book 1, and a book 10."
        ]
        self.assertTrue(tracker_predicts_success(history, "take book 1 from sidetable 3"))
        self.assertTrue(tracker_predicts_success(history, "take book 10 from sidetable 3"))
        self.assertFalse(tracker_predicts_success(history, "take book 1 from armchair 1"))
        self.assertFalse(tracker_predicts_success(history, "take book 10 from desk 1"))

    def test_book_1_does_not_match_book_10(self):
        history = ["You arrive at sidetable 3. On the sidetable 3, you see a book 10."]
        self.assertTrue(tracker_predicts_success(history, "take book 10 from sidetable 3"))
        self.assertFalse(tracker_predicts_success(history, "take book 1 from sidetable 3"))

    def test_saved_trajectories_keep_the_recorded_counts(self):
        with open(SAVED) as handle:
            payload = json.load(handle)
        issued = []
        wins = 0
        for episode in payload["episodes"]:
            wins += int(bool(episode.get("won")))
            for request in episode["requests"]:
                if not request.get("issued"):
                    continue
                predicted = tracker_predicts_success(
                    request["public_history_before_request"], request["request"]
                )
                self.assertEqual(predicted, request["tracker_predicts_success"])
                self.assertEqual(predicted, request["label_success"])
                issued.append(request)
        self.assertEqual(len(payload["episodes"]), 59)
        self.assertEqual(len(issued), 479)
        self.assertEqual(sum(1 for item in issued if item["label_success"]), 58)
        self.assertEqual(sum(1 for item in issued if not item["label_success"]), 421)
        self.assertEqual(wins, 0)

    def test_a_runtime_error_is_not_a_clean_zero(self):
        crashed = {
            "game": "broken",
            "requests": [],
            "steps": [],
            "unexpected_feedback": [],
            "error": "RuntimeError: boom",
        }
        clean = {
            "requests": [{
                "issued": True,
                "label_success": True,
                "tracker_predicts_success": True,
                "condition": "contents_list_names_this_instance",
            }],
            "unexpected_feedback": [],
            "error": None,
        }
        summary = summarize([crashed, clean])
        self.assertEqual(summary["episodes_attempted"], 2)
        self.assertEqual(summary["episodes"], 1)
        self.assertEqual(summary["episodes_with_error"], 1)
        self.assertEqual(summary["issued_requests"], 1)
        self.assertEqual(summary["successes"], 1)
        self.assertEqual(summary["tracker_false_accept"], 0)


if __name__ == "__main__":
    unittest.main()
