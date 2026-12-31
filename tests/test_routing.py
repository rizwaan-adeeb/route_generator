import unittest
from itertools import pairwise
from unittest.mock import patch

import networkx as nx

from ai_router.routing import _join_arms, _tree, generate, overlap


def graph(*edges):
    g = nx.Graph()
    g.add_weighted_edges_from(edges, weight="length")
    for u in g:
        g.nodes[u].update(x=-1.2 + u / 1000, y=51.75 + (u % 3) / 1000)
    return g


class RoutingTests(unittest.TestCase):
    def test_overlap_is_distance_weighted_and_direction_independent(self):
        g = graph((0, 1, 10), (1, 2, 30), (2, 0, 20))
        self.assertAlmostEqual(overlap(g, [0, 1, 2, 0, 1]), 10 / 70)
        self.assertEqual(overlap(g, [0, 1, 2, 1, 0]), 0.5)
        self.assertEqual(overlap(g, [0]), 0)

    def test_shared_approach_and_reverse_deduplication(self):
        g = graph((0, 1, 10), (1, 2, 50), (2, 3, 50), (3, 1, 50))
        paths = generate(g, 0, "circular", 170)
        self.assertIn([0, 1, 2, 3, 1, 0], paths)
        self.assertAlmostEqual(overlap(g, paths[0]), 10 / 170)
        self.assertEqual(
            len(paths), len({min(tuple(p), tuple(reversed(p))) for p in paths})
        )

    def test_two_shortcuts_hide_the_complete_perimeter(self):
        # Both short diagonals attract the shortest-path trees. Only the
        # five outer edges give a 500 m loop without retracing.
        ring = [(u, (u + 1) % 5, 100) for u in range(5)]
        g = graph(*ring, (0, 2, 80), (1, 3, 80))
        paths = generate(g, 0, "circular", 500, max_repeat=0, limit=1)
        self.assertEqual(paths, [[0, 1, 2, 3, 4, 0]])
        self.assertEqual(overlap(g, paths[0]), 0)

    def test_complementary_arms_visit_each_interior_node_once(self):
        loops = [(0, 1, 2, 3, 4, 5, 0), (0, 6, 4, 7, 8, 2, 9, 0)]
        g = graph(*((u, v, 100) for path in loops for u, v in pairwise(path)))
        joins = list(_join_arms(g, loops, 600, 0))
        self.assertTrue(joins)
        self.assertLessEqual(len(joins), 6)  # one per pair of four directed arms
        for loop in joins:
            self.assertEqual(loop[0], loop[-1])
            self.assertTrue(nx.is_simple_path(g, loop[:-1]))
            self.assertEqual(nx.path_weight(g, loop, "length"), 600)

    def test_poi_detour_to_dead_end_counted_in_loop(self):
        g = graph((0, 1, 70), (1, 2, 70), (2, 0, 70), (0, 3, 20))
        path = generate(g, 0, "circular", 250, via=[3], limit=1)[0]
        self.assertIn(3, path)
        self.assertEqual(nx.path_weight(g, path, "length"), 250)
        self.assertAlmostEqual(overlap(g, path), 20 / 250)

    def test_tree_only_supports_out_and_back(self):
        g = graph((0, 1, 100), (1, 2, 50), (2, 3, 100))
        self.assertEqual(generate(g, 0, "circular", 500), [])
        self.assertEqual(
            generate(g, 0, "out-and-back", 300, limit=1), [[0, 1, 2, 1, 0]]
        )

    def test_outward_detour_without_suggested_stops(self):
        # The shortest approaches turn back after 300 or 350 m. The two
        # 300 m edges form an exact 600 m outward leg via the middle node.
        g = graph((0, 1, 300), (1, 2, 300), (0, 2, 350))
        paths = generate(g, 0, "out-and-back", 1200, limit=1)
        self.assertEqual(paths, [[0, 1, 2, 1, 0]])
        self.assertEqual(nx.path_weight(g, paths[0], "length"), 1200)
        self.assertEqual(overlap(g, paths[0]), 0.5)

    def test_extra_approaches_only_when_direct_distance_candidates_miss(self):
        g = graph(*[(0, n, 300) for n in range(1, 21)])
        for target, timed in [(600, False), (1200, True), (1200, False)]:
            with (
                self.subTest(target=target, timed=timed),
                patch("ai_router.routing._tree", wraps=_tree) as search,
            ):
                paths = generate(g, 0, "out-and-back", target, distance_ceiling=timed)
                # A star cannot add an outward detour without revisiting start.
                self.assertTrue(paths)
                self.assertTrue(all(len(p) == 3 and p == p[::-1] for p in paths))
                if target == 600 or timed:
                    self.assertEqual(search.call_count, 1)
                else:
                    self.assertLessEqual(search.call_count, 7)

    def test_poi_can_extend_outward_walk_beyond_shortest_tree(self):
        g = graph((0, 1, 50), (1, 2, 60), (0, 2, 80), (2, 3, 100))
        path = generate(g, 0, "out-and-back", 420, via=[1], limit=1)[0]
        self.assertEqual(path, [0, 1, 2, 3, 2, 1, 0])

    def test_shortest_open_walk_and_optional_detour(self):
        g = graph((0, 1, 50), (1, 2, 50), (1, 3, 30), (0, 2, 180))
        for distance in (None, 160):
            paths = generate(g, 0, "point-to-point", distance, end=2, via=[3, 99])
            self.assertEqual(paths[0], [0, 1, 2])
            self.assertIn([0, 1, 3, 1, 2], paths)
            self.assertIn([0, 2], paths)
            self.assertTrue(all(p[0] == 0 and p[-1] == 2 for p in paths))

    def test_disconnected_and_same_node(self):
        g = graph((0, 1, 50), (2, 3, 10))
        self.assertEqual(generate(g, 0, "point-to-point", None, end=3), [])
        self.assertEqual(generate(g, 0, "point-to-point", None, end=0), [[0]])
        self.assertTrue(generate(g, 0, "out-and-back", 100, via=[3]))

    def test_deterministic_and_bounded(self):
        g = graph(
            *[(u, u + 1, 10) for u in range(50)], *[(u, u + 5, 10) for u in range(45)]
        )
        for mode in ("circular", "out-and-back", "point-to-point"):
            kwargs = {"limit": 4, "seed": 5, "end": 15, "via": [6, 8]}
            paths = generate(g, 0, mode, 120, **kwargs)
            self.assertEqual(paths, generate(g, 0, mode, 120, **kwargs))
            self.assertEqual(len(paths), 4)
            self.assertTrue(all(nx.is_path(g, p) for p in paths))
            if mode == "out-and-back":
                self.assertTrue(all(p == p[::-1] for p in paths))

    def test_negative_edge_is_rejected(self):
        with self.assertRaises(ValueError):
            generate(graph((0, 1, -1)), 0, "out-and-back", 100)

    def test_invalid_requests(self):
        g = graph((0, 1, 100))
        for mode, target in (
            ("circular", None),
            ("out-and-back", -1),
            ("circular", float("nan")),
            ("point-to-point", None),
            ("driving", 1),
        ):
            with self.assertRaises(ValueError):
                generate(g, 0, mode, target)


if __name__ == "__main__":
    unittest.main()
