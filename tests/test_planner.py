import os
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import networkx as nx
import numpy as np

from ai_router import Planner, Request
from ai_router.data import locate
from ai_router.elevation import tile_name
from ai_router.graph import Area, Stop, blocked, project, walkable
from ai_router.planner import Result, analyse, diverse


class Tests(unittest.TestCase):
    def setUp(self):
        g = nx.Graph()
        for i, p in enumerate([(0, 0), (200, 0), (200, 200), (0, 200)]):
            g.add_node(i, x=-1 + i * 0.001, y=51.6, xy=p)
        self.path = [0, 1, 2, 3, 0]
        nx.add_path(
            g,
            self.path,
            length=200,
            surface="gravel",
            highway="path",
            woodland=0.5,
            bridge=False,
            tunnel=False,
        )
        self.area = SimpleNamespace(
            G=g,
            stops=[],
            land={"woodland": []},
            radius=2000,
            centre=(0, 0),
            barriers={},
            labels=[],
            stamp="2026",
        )
        self.terrain = Mock()
        self.terrain.heights = lambda points: points[:, 0] / 10

    def walk(self, **kw):
        return analyse(
            self.area, self.path, Request("A", km=0.8, **kw), self.terrain, None
        )

    def test_permissions(self):
        self.assertTrue(
            walkable({"highway": "footway", "access": "private", "foot": "designated"})
        )
        for t in [
            {"access": "private"},
            {"foot": "no"},
            {"locked": "yes"},
            {"barrier": "wall"},
            {"crossing": "no"},
            {"foot:conditional": "yes @ (summer)"},
            {"oneway:foot": "yes"},
        ]:
            self.assertFalse(walkable({"highway": "path", **t}))
        self.assertFalse(walkable({"highway": "motorway"}))
        self.assertFalse(walkable({"highway": "primary"}))
        self.assertTrue(walkable({"highway": "residential", "oneway": "yes"}))
        self.assertTrue(blocked({"foot": "private", "access": "yes"}))

    def test_grade_and_ascent(self):
        w = self.walk()
        self.assertAlmostEqual(w.km, 0.8)
        self.assertTrue(17 < w.ascent <= 20)
        self.assertAlmostEqual(w.descent, w.ascent)
        self.assertAlmostEqual(w.grade, 10, delta=0.1)
        self.assertIsNone(self.walk(max_ascent=10))
        self.assertIsNone(self.walk(max_grade=5))
        self.assertIsNone(self.walk(max_minutes=10))

    def test_smoothing_and_missing(self):
        self.terrain.heights = lambda points: np.arange(len(points)) % 2 + 100.0
        self.assertLess(self.walk().ascent, 1)
        self.terrain.heights = lambda points: np.full(len(points), np.nan)
        self.assertIsNone(self.walk().ascent)
        self.assertIsNone(self.walk(max_ascent=500))
        self.assertIsNone(self.walk(max_minutes=100))
        self.assertIsNone(self.walk(max_grade=99))

    def test_qualifying_stops(self):
        self.area.stops = [Stop("viewpoint", "Across river", (201, 0), 1, 1, False, {})]
        self.assertIsNone(self.walk(require={"viewpoint": 1}))
        self.area.stops.append(Stop("viewpoint", "Summit", (0, 0), 0, 0, True, {}))
        self.assertIsNotNone(self.walk(require={"viewpoint": 1}))
        self.assertIsNone(self.walk(require={"viewpoint": 2}))

    def test_duplicates(self):
        a = self.walk()
        self.path.reverse()
        b = self.walk()
        self.assertEqual(len(diverse(self.area.G, [a, b], 3)), 1)

    def test_export(self):
        result = Result(
            Request("A <B>", km=0.8), self.area, [self.walk()], 1, [0], [(0, 0)]
        )
        with TemporaryDirectory() as d:
            content = result.export(d).read_text()
            self.assertIn("A &lt;B&gt;", content)
            self.assertNotIn("@@", content)
            track = ET.parse(Path(d) / "walk-1.gpx").findall(".//{*}trkpt")
            self.assertEqual(len(track), len(self.path))
            self.assertEqual(track[0].attrib, track[-1].attrib)

    def test_coordinate_order_and_grid(self):
        self.assertEqual(locate(None, "51.65,-1.0"), (-1.0, 51.65))
        self.assertEqual(tile_name(46, 19), "SU69")
        self.assertEqual(tile_name(46, 20), "SP60")
        self.assertAlmostEqual(project(-1, 51.65)[0], 469300, delta=150)
        with self.assertRaises(ValueError):
            locate(None, (400, 0))

    def test_parameters(self):
        for x in [
            {"km": -1},
            {"km": 1, "require": {"pub": 0}},
            {"km": 4, "avoid": ("motorways",)},
            {"kind": "point-to-point"},
            {"km": 5, "prefer": ("invalid",)},
        ]:
            with self.assertRaises(ValueError):
                Request("A", **x).validate()

    def test_snap(self):
        from scipy.spatial import cKDTree

        a = SimpleNamespace(nodes=[4], tree=cKDTree([[1, 2]]))
        self.assertEqual(Area.snap(a, (1, 2)), (4, 0))
        with self.assertRaises(ValueError):
            Area.snap(a, (1, 110))


@unittest.skipUnless(
    os.getenv("WALK_INTEGRATION"), "requires prepared Oxfordshire data"
)
class Oxfordshire(unittest.TestCase):
    def test_watlington(self):
        planner = Planner()
        r = planner.plan(
            Request(
                "Watlington",
                km=8,
                parking=True,
                radius_km=1.2,
                require={"viewpoint": 1},
                max_ascent=300,
                prefer=("viewpoint", "woodland", "pub", "offroad"),
            )
        )
        self.assertTrue(r.walks)
        for w in r.walks:
            self.assertEqual(w.path[0], w.path[-1])
            self.assertEqual(w.path[0], w.parking.node)
            self.assertTrue(7 <= w.km <= 9 and w.ascent <= 300 and w.repeat <= 0.2)
            self.assertTrue(any(s.kind == "viewpoint" and s.linked for s in w.stops))
            self.assertAlmostEqual(
                nx.path_weight(r.area.G, w.path, "length"), 1000 * w.km
            )
            self.assertTrue(nx.is_path(r.area.G, w.path))

    def test_viewpoint_time_preset(self):
        from ai_router.app import parse_request

        r = Planner().plan(
            parse_request(
                b"start=Christmas+Common&kind=out-and-back&plan_by=time&total_minutes=90"
                b"&speed_kmh=4&break_minutes=20&require=viewpoint&max_ascent=300"
                b"&prefer=woodland&prefer=offroad&prefer=viewpoint"
            )
        )
        self.assertTrue(r.walks)
        self.assertLessEqual(r.searched, 40)
        for w in r.walks:
            self.assertTrue(any(s.kind == "viewpoint" and s.linked for s in w.stops))
            self.assertLessEqual(w.minutes + 20, 90)
            self.assertLessEqual(15 * w.km + w.ascent / 10, w.minutes + 1e-9)
        with TemporaryDirectory() as folder:
            html = r.export(folder).read_text()
            self.assertIn('data-minutes="90" data-speed="4" data-pause="20"', html)
            self.assertIn(f"{r.walks[0].minutes + 20} min total", html)
            self.assertNotIn("@@", html)

    def test_short_walk(self):
        r = Planner().plan(Request("Watlington", kind="point-to-point", end="Pyrton"))
        self.assertTrue(r.walks)
        self.assertLess(r.walks[0].km, 2.5)
