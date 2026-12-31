"""Overall walking difficulty must reflect effort, gradients and mapped hazards."""

import unittest
from types import SimpleNamespace

import numpy as np

from ai_router import Request
from ai_router.planner import _technical, analyse
from tests.test_shore import area, feature


class DifficultyTests(unittest.TestCase):
    coords = ((1, 0, 0), (2, 500, 0))

    def walk(self, *ways, slope=0, difficulty=None, avoid=()):
        sample = area(*ways or [feature(-1, self.coords, highway="path")], avoid=avoid)
        sample.surroundings([[1, 2]])
        terrain = SimpleNamespace(heights=lambda xy: (xy[:, 0] - xy[0, 0]) * slope)
        return analyse(
            sample,
            [1, 2],
            Request(
                "A", kind="point-to-point", end="B", difficulty=difficulty, avoid=avoid
            ),
            terrain,
            None,
        )

    def test_steep_downhill_is_not_easy_despite_low_effort(self):
        w = self.walk(slope=-0.34)
        self.assertEqual(
            (w.effort, w.technical, w.difficulty), ("easy", "hard", "hard")
        )
        self.assertTrue(any("Steep section" in note for note in w.warnings))
        self.assertIsNone(self.walk(slope=-0.34, difficulty="easy"))
        self.assertIsNotNone(self.walk(slope=-0.34, difficulty="hard"))
        self.assertEqual(self.walk(slope=0.15).difficulty, "moderate")

    def test_grade_thresholds(self):
        for grade, expected in [
            (0, "easy"),
            (11.94, "easy"),
            (11.9999999, "moderate"),
            (12, "moderate"),
            (24.94, "moderate"),
            (24.9999999, "hard"),
            (25, "hard"),
        ]:
            with self.subTest(grade=grade):
                self.assertEqual(_technical([], grade)[0], expected)

    def test_highest_sac_grade_survives_duplicate_filtered_ways(self):
        path = feature(-1, self.coords, highway="path", sac_scale="hiking")
        steps = feature(
            -2,
            self.coords[::-1],
            highway="steps",
            sac_scale="difficult_alpine_hiking",
            informal="yes",
        )
        for ways in [(path, steps), (steps, path)]:
            w = self.walk(*ways, avoid=("steps",))
            self.assertEqual(
                (w.effort, w.technical, w.difficulty), ("easy", "hard", "hard")
            )
            self.assertTrue(
                any("difficult alpine hiking" in note for note in w.warnings)
            )
            self.assertTrue(any("informal" in note for note in w.warnings))

    def test_highest_sac_warning_uses_scale_order(self):
        edges = [
            {"sac_scale": "demanding_mountain_hiking"},
            {"sac_scale": "demanding_alpine_hiking"},
        ]
        for order in [edges, edges[::-1]]:
            grade, warnings = _technical(order, 0)
            self.assertEqual(grade, "hard")
            self.assertIn("demanding alpine hiking", warnings[0])

    def test_informal_or_mountain_hiking(self):
        for tags in ({"informal": "yes"}, {"sac_scale": "mountain_hiking"}):
            w = self.walk(feature(-1, self.coords, highway="path", **tags))
            self.assertEqual(w.difficulty, "moderate")
            self.assertTrue(w.warnings)

    def test_unknown_elevation_or_unrecognized_tags(self):
        unusual = feature(-1, self.coords, highway="path", sac_scale="unrecognised")
        for w in [self.walk(unusual), self.walk(slope=np.nan)]:
            self.assertEqual((w.difficulty, w.technical), ("unknown", "unknown"))
            self.assertTrue(w.warnings)
        self.assertIsNone(self.walk(unusual, difficulty="easy"))
        self.assertEqual(self.walk().difficulty, "easy")

    def test_restricted_duplicate_cannot_restore_edge(self):
        nodes = [(1, 0, 0), (2, 25, 0), (3, 50, 0)]
        for tags in ({"foot": "no"}, {"ford": "yes"}, {"access": "private"}):
            graph = area(
                feature(-1, nodes, highway="path"),
                feature(-2, nodes[:2], highway="path", **tags),
            ).G
            self.assertFalse(graph.has_edge(1, 2))
            self.assertTrue(graph.has_edge(2, 3))
