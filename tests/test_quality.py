"""Synthetic tests for routing constraints and first-failure diagnostics."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import networkx as nx
import numpy as np

from ai_router import Planner, Request
from ai_router.graph import Stop
from ai_router.planner import analyse
from ai_router.routing import generate, is_road


def network(*edges):
    g = nx.Graph()
    for u, v, length in edges:
        g.add_edge(
            u,
            v,
            length=length,
            highway="path",
            surface="gravel",
            bridge=False,
            tunnel=False,
        )
    for n in g:
        g.nodes[n].update(x=-1 + n / 1000, y=51.7, xy=(n * 10, 0))
    return g


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.g = network(
            (0, 1, 100),
            (1, 2, 100),
            (2, 3, 100),
            (3, 0, 100),
            (1, 4, 10),
            (2, 5, 10),
            (3, 6, 10),
        )
        self.area = SimpleNamespace(
            G=self.g,
            stops=[],
            land={},
            radius=5000,
            centre=(0, 0),
            barriers={},
            surroundings=Mock(),
            snap=Mock(return_value=(0, 0)),
        )
        self.terrain = Mock()
        self.terrain.heights = lambda points: np.ones(len(points))
        self.loop = [0, 1, 2, 3, 0]

    def test_retraced_loop_cannot_displace_valid_loop(self):
        # Both loops are 400 m. Only the road loop meets the repeat budget.
        g = network(
            (0, 1, 100),
            (1, 2, 100),
            (2, 3, 100),
            (3, 0, 100),
            (0, 4, 110),
            (4, 5, 60),
            (5, 6, 60),
            (6, 4, 60),
        )
        for n, m in ((0, 1), (1, 2), (2, 3), (3, 0)):
            g[n][m]["highway"] = "residential"
        paths = generate(g, 0, "circular", 400, offroad=True, max_repeat=0.2, limit=1)
        self.assertEqual(paths, [[0, 1, 2, 3, 0]])

    def test_road_seam_and_cap(self):
        self.g[0][1]["highway"] = "service"
        self.g[3][0]["highway"] = "residential"
        request = Request("A", km=0.4, max_road_m=200)
        walk = analyse(self.area, self.loop, request, self.terrain, None)
        self.assertEqual((walk.road_km, walk.longest_road_m), (0.2, 200))
        request.max_road_m = 199
        self.assertIsNone(analyse(self.area, self.loop, request, self.terrain, None))
        request.max_road_m = -1
        with self.assertRaises(ValueError):
            request.validate()
        nx.set_edge_attributes(self.g, "trunk", "highway")
        request.max_road_m = 400
        self.assertEqual(
            analyse(self.area, self.loop, request, self.terrain, None).longest_road_m,
            400,
        )

    def test_open_and_returning_stretches_do_not_wrap(self):
        self.g[0][1]["highway"] = "residential"
        request = Request("A", kind="out-and-back", km=0.4, max_road_m=100)
        walk = analyse(self.area, [0, 1, 2, 1, 0], request, self.terrain, None)
        self.assertEqual((walk.road_km, walk.longest_road_m), (0.2, 100))

    def test_road_weight_retains_both_physical_distances(self):
        # Two independent road shortcuts make the all-footpath alternative
        # unreachable by replacing only one segment of the shortest route.
        g = network(
            (0, 1, 100), (1, 2, 100), (0, 3, 60), (3, 1, 60), (1, 4, 60), (4, 2, 60)
        )
        for a, b in [(0, 1), (1, 2)]:
            g[a][b]["highway"] = "residential"
        self.assertFalse(is_road(g[0][3]))
        self.assertTrue(is_road(g[0][1]))
        direct = generate(g, 0, "point-to-point", None, end=2, offroad=True)
        self.assertEqual(direct[0], [0, 1, 2])
        self.assertIn([0, 3, 1, 4, 2], direct)
        self.assertEqual(nx.path_weight(g, [0, 3, 1, 4, 2], "length"), 240)
        returning = generate(g, 0, "out-and-back", 480, offroad=True)
        self.assertEqual(returning[0], [0, 3, 1, 4, 2, 4, 1, 3, 0])
        self.assertIn([0, 1, 2, 1, 0], returning)

    def test_returning_walk_cannot_retrace_a_spur_twice(self):
        g = network((0, 1, 100), (0, 2, 100))
        paths = generate(
            g,
            0,
            "out-and-back",
            600,
            required={"pub": 1, "viewpoint": 1},
            linked={1: {"pub": 1}, 2: {"viewpoint": 1}},
        )
        self.assertTrue(paths)
        self.assertFalse(any({1, 2}.issubset(p) for p in paths))

    def test_multiple_stops_all_modes(self):
        linked = {4: {"bench": 1}, 5: {"bench": 1}, 6: {"viewpoint": 1}}
        for mode, target, end in [
            ("circular", 460, None),
            ("point-to-point", None, 2),
            ("out-and-back", 520, None),
        ]:
            with self.subTest(mode=mode):
                g = self.g
                if mode == "out-and-back":
                    # There is a through path across all three stops, but each
                    # individual stop has a shorter approach from the start.
                    g = network(
                        (0, 4, 100), (0, 5, 110), (0, 6, 120), (4, 5, 80), (5, 6, 80)
                    )
                paths = generate(
                    g,
                    0,
                    mode,
                    target,
                    end=end,
                    linked=linked,
                    required={"bench": 2, "viewpoint": 1},
                    limit=6,
                    offroad=True,
                )
                self.assertLessEqual(len(paths), 6)
                complete = [p for p in paths if {4, 5, 6}.issubset(p)]
                self.assertTrue(complete)
                for path in complete:
                    self.assertTrue(nx.is_path(g, path))
                    self.assertEqual(path[0], 0)
                    self.assertEqual(path[-1], end or 0)
                    if mode == "out-and-back":
                        self.assertEqual(path, path[::-1])
                        self.assertTrue(
                            nx.is_simple_path(g, path[: len(path) // 2 + 1])
                        )

    def test_large_tolerance_and_explicit_road_cap(self):
        g = network((0, 1, 400))
        self.assertIn([0, 1, 0], generate(g, 0, "out-and-back", 500, tolerance_m=1000))
        self.area.G = g = network((0, 1, 100), (0, 2, 140), (2, 1, 140))
        g[0][1]["highway"] = "residential"
        r = Request("A", kind="point-to-point", end="B", max_road_m=0)
        with (
            patch("ai_router.planner.connect", return_value=Mock()),
            patch("ai_router.planner.ensure_access_index"),
            patch("ai_router.planner.has_tidal_tags", return_value=True),
            patch("ai_router.planner.Area", return_value=self.area),
            patch("ai_router.planner.locate", return_value=(-1, 51.7)),
        ):
            self.area.snap.side_effect = [(0, 0), (1, 0)]
            with patch("ai_router.planner.Terrain", return_value=self.terrain):
                planner = Planner()
            result = planner.plan(r)
            self.assertEqual(result.walks[0].path, [0, 2, 1])
            self.assertEqual(result.rejections, {"max_road_m": 1})

    def test_duplicate_map_features_count_as_one_stop(self):
        self.area.stops = [
            Stop("pub", name, (100, 0), 1, 0, True, {}) for name in ("Crown", " Crown ")
        ]
        r = Request("A", km=0.4, require={"pub": 2})
        self.assertIsNone(analyse(self.area, self.loop, r, self.terrain, None))
        self.area.stops[1].name = "George"
        self.assertIsNotNone(analyse(self.area, self.loop, r, self.terrain, None))

    def test_first_failure_only(self):
        r = Request("A", km=0.4, tolerance_km=0.01, max_road_m=0, require={"pub": 1})
        self.g[0][1]["highway"] = "road"
        counts = {}
        for route in [[0, 1, 0], [0, 1, 2, 1, 0], self.loop]:
            self.assertIsNone(
                analyse(self.area, route, r, self.terrain, None, rejections=counts)
            )
        self.assertEqual(counts, {"distance": 1, "max_repeat": 1, "max_road_m": 1})

    def test_planner_rejections_no_double_counting_or_unlinked_credit(self):
        self.area.stops = [
            Stop("bench", "A", (0, 0), 4, 0, True, {}),
            Stop("bench", "B", (0, 0), 5, 1, False, {}),
        ]
        with (
            patch("ai_router.planner.connect", return_value=Mock()),
            patch("ai_router.planner.ensure_access_index"),
            patch("ai_router.planner.has_tidal_tags", return_value=True),
            patch("ai_router.planner.Area", return_value=self.area),
            patch("ai_router.planner.locate", return_value=(-1, 51.7)),
        ):
            with patch("ai_router.planner.Terrain", return_value=self.terrain):
                planner = Planner()
            r = Request("A", km=0.4, require={"bench": 10**9})
            result = planner.plan(r)
            self.assertTrue(result.searched)
            self.assertFalse(result.walks)
            self.assertEqual(sum(result.rejections.values()), result.searched)
            self.assertIn("require", result.rejections)
            r.require = {"bench": 2}
            self.assertFalse(planner.plan(r).walks)
            self.area.stops[1].linked = True
            result = planner.plan(r)
            self.assertTrue(result.walks)
            self.assertTrue(all({4, 5}.issubset(w.path) for w in result.walks))


class RecoveryTests(unittest.TestCase):
    def test_suggestions_are_independent_and_complete(self):
        from ai_router.planner import single_changes

        g = network((0, 1, 100.3), (1, 2, 100), (2, 0, 100))
        g[0][1]["highway"] = "residential"
        area = SimpleNamespace(
            G=g, stops=[], land={}, radius=5000, centre=(0, 0), barriers={}
        )
        t = Mock()
        t.heights = lambda pts: np.ones(len(pts))
        raw = [([0, 1, 2, 0], None)]
        r = Request("A", km=0.3, max_road_m=50, max_minutes=5)
        self.assertEqual(single_changes(area, raw, r, t, {}), {"max_road_m": 101})
        self.assertEqual(r.max_road_m, 50)
        r.max_minutes = 2
        self.assertEqual(single_changes(area, raw, r, t, {}), {})
        r.max_road_m = 101
        self.assertEqual(single_changes(area, raw, r, t, {}), {"max_minutes": 4})
        r.require = {"pub": 1}
        self.assertEqual(single_changes(area, raw, r, t, {}), {})
        r.require = {}
        t.heights = lambda pts: np.full(len(pts), np.nan)
        self.assertEqual(single_changes(area, raw, r, t, {}), {})
