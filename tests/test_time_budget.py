"""Time limits include ascent and one break, even when no clock time is set."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import networkx as nx
import numpy as np

from ai_router import Request
from ai_router.planner import analyse, single_changes
from ai_router.routing import generate


class TimeBudgetTests(unittest.TestCase):
    def setUp(self):
        g = nx.path_graph(21)
        for i in g:
            g.nodes[i].update(x=i / 1000, y=51.6, xy=(100 * i, 0))
        for _, _, edge in g.edges(data=True):
            edge.update(
                length=100, highway="path", surface="gravel", bridge=False, tunnel=False
            )
        self.area = SimpleNamespace(
            G=g, stops=[], land={}, barriers={}, centre=(0, 0), radius=3000
        )
        self.terrain = SimpleNamespace(heights=lambda pts: np.zeros(len(pts)))
        self.request = Request(
            "A",
            kind="out-and-back",
            total_minutes=80,
            break_minutes=20,
            speed_kmh=4,
            prefer=(),
        )
        self.path = list(range(21)) + list(reversed(range(20)))

    def test_whole_values_and_conflicting_limits(self):
        self.request.validate()
        for changes in [
            {"total_minutes": 481},
            {"total_minutes": 29},
            {"total_minutes": 75.5},
            {"total_minutes": 14, "break_minutes": 0},
            {"break_minutes": 5},
            {"speed_kmh": 2},
            {"speed_kmh": 5.5},
            {"km": 4},
            {"max_minutes": 60},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.request, **changes).validate()
        for changes in [{"speed_kmh": 3}, {"break_minutes": 10}]:
            with self.assertRaises(ValueError):
                Request("A", km=4, **changes).validate()

    def test_exact_boundary_and_fractional_overrun(self):
        def walk(**changes):
            return analyse(
                self.area,
                self.path,
                replace(self.request, **changes),
                self.terrain,
                None,
            )

        self.assertEqual(walk().minutes, 60)
        self.assertIsNone(walk(total_minutes=79))
        self.assertIsNone(walk(speed_kmh=3))
        self.assertEqual(walk(speed_kmh=6).minutes, 40)
        self.area.G[0][1]["length"] += 0.01
        self.assertIsNone(walk())
        self.assertEqual(walk(total_minutes=81).minutes, 61)

    def test_missing_terrain_fails_and_no_retry_relaxes_time(self):
        self.terrain.heights = lambda pts: np.full(len(pts), np.nan)
        counts = {}
        req = replace(self.request, max_ascent=500)
        self.assertIsNone(
            analyse(self.area, self.path, req, self.terrain, None, rejections=counts)
        )
        self.assertEqual(counts, {"total_minutes": 1})
        self.assertEqual(
            single_changes(self.area, [(self.path, None)], req, self.terrain, {}), {}
        )

    def test_hills_need_shorter_candidates(self):
        self.terrain.heights = lambda pts: pts[:, 0] / 5
        paths = generate(
            self.area.G, 0, "out-and-back", 4000, distance_ceiling=True, limit=6
        )
        self.assertIn(self.path, paths)
        self.assertLessEqual(len(paths), 6)
        self.assertIsNone(
            analyse(self.area, self.path, self.request, self.terrain, None)
        )
        fits = [
            w
            for path in paths
            if (w := analyse(self.area, path, self.request, self.terrain, None))
        ]
        self.assertTrue(fits)
        for w in fits:
            self.assertGreater(w.ascent, 0)
            self.assertLess(w.km, 4)
            self.assertLessEqual(
                w.minutes + self.request.break_minutes, self.request.total_minutes
            )

    def test_point_to_point_prefers_direct_even_with_spare_time(self):
        req = replace(self.request, kind="point-to-point", end="B")
        req.validate()
        direct = list(range(11))
        detour = direct + [11, 10]

        def walk(path):
            return analyse(self.area, path, req, self.terrain, None, baseline=1)

        self.assertGreater(walk(direct).score, walk(detour).score)
        self.assertEqual(walk(direct).minutes, 15)
        self.assertIsNone(
            analyse(
                self.area, direct, replace(req, total_minutes=34), self.terrain, None
            )
        )
