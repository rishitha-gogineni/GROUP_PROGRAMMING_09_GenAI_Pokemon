import unittest

import numpy as np

from team_b.src.models.srinidhi.features import LEGACY_FEATURE_SCHEMA, FEATURE_WIDTH, candidate_features, read_menu, valid_choice


class FeaturesTest(unittest.TestCase):
    def test_play_options_resolve_the_acting_players_hand(self):
        observation = {
            "current": {"yourIndex": 1, "players": [{}, {"hand": [{"id": 12}, {"id": 87}]}]},
            "select": {
                "minCount": 1,
                "maxCount": 1,
                "context": 0,
                "option": [{"type": 7, "index": 0}, {"type": 7, "index": 1}],
            },
        }
        legacy = candidate_features(observation, schema=LEGACY_FEATURE_SCHEMA)
        np.testing.assert_array_equal(legacy[0], legacy[1])
        updated = candidate_features(observation)
        self.assertFalse(np.array_equal(updated[0], updated[1]))
        self.assertNotIn("area", observation["select"]["option"][0])

    def test_menu_obeys_bounds_and_distinct_indices(self):
        menu = read_menu({"select": {"minCount": 0, "maxCount": 2, "option": [{}, {}]}})
        for action in ([], [1], [0, 1]):
            self.assertTrue(valid_choice(menu, action))
        for action in ([0, 0], [-1], [2], [True]):
            self.assertFalse(valid_choice(menu, action))

    def test_hidden_fields_and_outcomes_do_not_change_features(self):
        state = {"yourIndex": 1, "players": [{"hand": [{"id": 12}], "handCount": 1}, {}]}
        observation = {
            "current": state,
            "select": {
                "minCount": 1,
                "maxCount": 1,
                "context": 12,
                "option": [{"type": 3, "playerIndex": 0, "area": 2, "index": 0}, {"type": 14}],
            },
        }
        before = candidate_features(observation)
        state["players"][0]["hand"][0]["id"] = 87
        state["result"] = 1
        observation["search_begin_input"] = "ignored"
        after = candidate_features(observation)
        self.assertEqual(before.shape, (2, FEATURE_WIDTH))
        np.testing.assert_array_equal(before, after)
        self.assertFalse(np.array_equal(before[0], before[1]))


if __name__ == "__main__":
    unittest.main()
