"""Shortlist comparisons for already feasible walks."""

import unittest
from dataclasses import replace

import networkx as nx

from ai_router.planner import Walk, diverse


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.g = nx.Graph()
        for i in range(1, 10):
            self.g.add_edge(0, i, length=100)
        self.best = Walk(
            path=[0, 1],
            km=5,
            ascent=100,
            descent=100,
            grade=15,
            minutes=70,
            difficulty="moderate",
            repeat=0.1,
            landscape={"coast": 0.25},
            surfaces={},
            stops=[],
            parking=None,
            profile=(),
            score=0.9,
            reasons=[],
            warnings=[],
            edges={(0, 1)},
            road_km=1,
        )

    def other(self, n=2, **changes):
        return replace(self.best, path=[0, n], edges={(0, n)}, score=0.88, **changes)

    def test_keep_top_and_reward_fresh_ground_without_mutating_scores(self):
        self.g[0][1]["length"] = 300
        similar = replace(self.best, edges={(0, 1), (0, 2)}, score=0.89)
        distinct = self.other(3)
        walks = [similar, distinct, self.best]
        picked = diverse(self.g, walks, 2)
        self.assertEqual([w.score for w in picked], [0.9, 0.88])
        self.assertEqual([w.role for w in picked], ["Best match", "Different route"])
        self.assertEqual(diverse(self.g, walks, 1), picked[:1])
        self.assertTrue(all(not w.role for w in walks))
        self.assertEqual(diverse(self.g, [], 3), [])

    def test_weighted_overlap_checked_against_every_prior_route(self):
        self.g[0][2]["length"] = 400
        second = self.other()
        similar = replace(second, edges={(0, 2), (0, 3)}, score=0.87)
        picked = diverse(self.g, [self.best, second, similar], 3)
        self.assertEqual([w.score for w in picked], [0.9, 0.88])

    def test_meaningful_reductions_and_missing_data(self):
        for changes, label in [
            ({"road_km": 0.8}, "Less road walking"),
            ({"ascent": 70}, "Less climbing"),
            ({"grade": 10}, "Lower peak gradient"),
            ({"repeat": 0.05}, "Less retracing"),
            ({"km": 4.5}, "Shorter walk"),
            ({"km": 11, "repeat": 0.05}, "Different route"),
            (
                {
                    "road_km": 0.81,
                    "ascent": 71,
                    "grade": 10.1,
                    "repeat": 0.051,
                    "km": 4.51,
                },
                "Different route",
            ),
            ({"ascent": None, "grade": None}, "Different route"),
        ]:
            with self.subTest(changes=changes):
                roles = [
                    w.role
                    for w in diverse(self.g, [self.best, self.other(**changes)], 3)
                ]
                self.assertEqual(roles, ["Best match", label])
        unknown = replace(self.best, ascent=None, grade=None)
        other = self.other(ascent=5, grade=2)
        self.assertEqual(
            diverse(self.g, [unknown, other], 2)[1].role, "Different route"
        )

    def test_skip_poor_match_unless_a_substantial_tradeoff(self):
        weak = replace(self.other(), score=0.67)
        useful = replace(self.other(3, road_km=0.1), score=0.65)
        remote = replace(self.other(4, road_km=0, ascent=20), score=0.03)
        picked = diverse(self.g, [weak, useful, self.best, remote], 3)
        self.assertEqual([w.role for w in picked], ["Best match", "Less road walking"])

    def test_new_role_requires_improvement_over_all_earlier_walks(self):
        second = self.other(ascent=25, road_km=0.6)
        third = replace(self.other(3, ascent=50), score=0.81)
        picked = diverse(self.g, [self.best, second, third], 3)
        self.assertEqual(
            [w.role for w in picked],
            ["Best match", "Less road walking", "Different route"],
        )

    def test_coast_requires_requested_share_and_distance_gains(self):
        more = self.other(landscape={"coast": 0.4})
        walks = [self.best, more]
        self.assertEqual(diverse(self.g, walks, 2)[1].role, "Different route")
        self.assertEqual(
            diverse(self.g, walks, 2, ("coast",))[1].role, "More coastal walking"
        )
        shorter = replace(more, km=3)
        self.assertEqual(
            diverse(self.g, [self.best, shorter], 2, ("coast",))[1].role, "Shorter walk"
        )

    def test_equal_metres_are_not_gains_when_shares_change(self):
        first = replace(self.best, km=5.1, landscape={"coast": 0.30})
        second = self.other(km=3.4, landscape={"coast": 0.45})
        self.assertEqual(
            diverse(self.g, [first, second], 2, ("coast",))[1].role, "Shorter walk"
        )
        first = replace(self.best, km=3.4, repeat=0.45)
        second = self.other(km=5.1, repeat=0.30)
        self.assertEqual(diverse(self.g, [first, second], 2)[1].role, "Different route")
