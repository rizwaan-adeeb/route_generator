import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import osmium as osm

from ai_router.data import connect, ensure_access_index
from ai_router.graph import category
from tests.test_shore import area, feature


class MegalithTests(unittest.TestCase):
    def test_specific_classifications(self):
        for tags in (
            {"archaeological_site": "megalith", "tourism": "attraction"},
            {"site_type": "stone_circle", "historic": "archaeological_site"},
            {"megalith_type": "menhir"},
            {"historic": "Standing Stone"},
            {"megalith": "yes"},
            {"megalithic_type": "dolmen"},
        ):
            self.assertEqual(category(tags), "megalith")
        for tags in (
            {"historic": "archaeological_site", "site_type": "settlement"},
            {"name": "Standing Stone", "natural": "stone"},
            {"megalith": "no"},
            {"archaeological_site": "long_barrow"},
        ):
            self.assertNotEqual(category(tags), "megalith")

    def test_names_and_access(self):
        path = [(1, 0, 0), (2, 10, 0), (3, 20, 0)]
        a = area(
            feature(-1, path, highway="path"),
            feature(1, path[:1], megalith_type="stone_circle"),
            feature(2, path[1:2], megalith_type="dolmen", name="Whispering Knights"),
            feature(3, path[2:], archaeological_site="megalith", access="private"),
        )
        self.assertEqual(
            [s.name for s in a.stops], ["Stone circle", "Whispering Knights"]
        )
        self.assertTrue(all(s.linked for s in a.stops))

    def test_monument_inside_path_requires_shared_node(self):
        ring = [
            (10, -20, -20),
            (11, 20, -20),
            (12, 20, 20),
            (13, -20, 20),
            (10, -20, -20),
        ]
        for first in [(1, 0, 0), ring[0]]:
            a = area(
                feature(-1, [first, (2, 10, 0)], highway="path"),
                feature(-2, ring, megalith_type="stone_circle"),
            )
            self.assertEqual(a.stops[0].linked, first == ring[0])

    def test_version_two_upgrade_keeps_standalone_tags_on_nodes_and_ways(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        with closing(sqlite3.connect(root / "county.sqlite")) as db:
            db.execute("PRAGMA user_version = 2")
        with osm.SimpleWriter(str(root / "oxfordshire.osm.pbf")) as writer:
            for i in (1, 2):
                writer.add_node(
                    osm.osm.mutable.Node(
                        id=i,
                        location=(-1 + i * 0.001, 51.8),
                        tags={"megalith_type": "menhir"},
                    )
                )
            writer.add_way(
                osm.osm.mutable.Way(id=3, nodes=[1, 2], tags={"site_type": "stone_row"})
            )
        ensure_access_index(root)
        with closing(connect(root)) as db:
            self.assertGreaterEqual(db.execute("PRAGMA user_version").fetchone()[0], 3)
            features = list(db.execute("SELECT tags FROM features"))
            self.assertEqual(len(features), 3)
            self.assertTrue(
                all(category(json.loads(row[0])) == "megalith" for row in features)
            )
