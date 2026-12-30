"""Coastal graph tests in projected metres with no downloads."""

import json
import unittest
from unittest.mock import Mock

from ai_router.graph import Area, project, unproject

CENTRE = project(-4.5, 52.93)


def feature(ident, coords, **tags):
    return (
        ident,
        json.dumps(tags),
        json.dumps(
            [(n, *unproject(CENTRE[0] + x, CENTRE[1] + y)) for n, x, y in coords]
        ),
    )


def area(*features, avoid=()):
    db = Mock()
    db.execute.side_effect = [Mock(fetchone=lambda: ("stamp",)), features]
    return Area(db, CENTRE, 1200, avoid)


class ShoreTests(unittest.TestCase):
    def test_coast_is_distance_to_shore_not_island_interior(self):
        island = [
            (10, 0, -600),
            (11, 800, -600),
            (12, 800, 600),
            (13, 0, 600),
            (10, 0, -600),
        ]
        path = [(1, 100, 0), (2, 400, 0)]
        a = area(
            feature(-1, island, natural="coastline"),
            feature(-2, path, highway="path"),
            feature(1, path[:1], tourism="viewpoint"),
            feature(2, path[1:], tourism="viewpoint"),
        )
        a.surroundings([[1, 2]])
        self.assertAlmostEqual(a.G[1][2]["coast"], 0.5, delta=0.05)
        self.assertEqual(
            [(s.node, s.coastal) for s in a.stops], [(1, True), (2, False)]
        )

    def test_beach_contact_is_distinct_from_proximity(self):
        beach = [(10, 0, -60), (11, 100, -60), (12, 100, 60), (13, 0, 60), (10, 0, -60)]
        for tags, access, expected in [
            ({}, "yes", True),
            ({"bridge": "yes"}, "yes", False),
            ({"tunnel": "yes"}, "yes", False),
            ({}, "private", False),
        ]:
            with self.subTest(tags=tags, access=access):
                a = area(
                    feature(-1, beach, natural="beach", access=access),
                    feature(
                        -2,
                        [(1, -40, 0), (2, -10, 0), (3, 200, 0)],
                        highway="path",
                        **tags,
                    ),
                )
                a.surroundings([[3, 2, 1]])
                self.assertEqual(a.G[1][2]["beach"], 1)
                self.assertFalse(a.G[1][2]["beach_contact"])
                self.assertEqual(a.G[2][3]["beach_contact"], expected)
                self.assertEqual(a.G[2][3]["coast"], 0)

    def test_tidal_nodes_and_duplicate_ways(self):
        path = [(i, i * 50, 0) for i in range(1, 6)]
        rows = [
            feature(-1, path, highway="path", tidal="no"),
            feature(-2, path[:2], highway="path", tidal="yes"),
            feature(4, path[3:4], tidal="yes"),
        ]
        a = area(*rows)
        self.assertEqual(
            [a.G[i][i + 1]["tidal"] for i in range(1, 5)], [True, False, True, True]
        )
        self.assertEqual(list(area(*rows, avoid=("tidal",)).G.edges), [(2, 3)])

    def test_avoiding_steps_cannot_restore_tidal_edges(self):
        path = [(1, 0, 0), (2, 25, 0), (3, 50, 0)]
        rows = [
            feature(-1, path, highway="path"),
            feature(-2, path[:2], highway="steps", tidal="yes"),
            feature(-3, path[::2], highway="steps", tidal="yes"),
        ]
        self.assertTrue(area(*rows, avoid=("steps",)).G[1][2]["tidal"])
        for avoid in [("tidal",), ("tidal", "steps")]:
            self.assertEqual(list(area(*rows, avoid=avoid).G.edges), [(2, 3)])
