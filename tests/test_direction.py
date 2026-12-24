import base64
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import networkx as nx
import numpy as np

from ai_router import Request
from ai_router.graph import Stop
from ai_router.planner import Result, analyse
from ai_router.render import arrivals, final_climb, reverse_loop


class DirectionTests(unittest.TestCase):
    def setUp(self):
        g = nx.Graph()
        xy = [(0, 0), (200, 0), (200, 200), (0, 200)]
        for i, (x, y) in enumerate(xy):
            g.add_node(i, x=-1 + x / 10000, y=51.6 + y / 10000, xy=(x, y))
        path = [0, 1, 2, 3, 0]
        nx.add_path(
            g,
            path,
            length=200,
            surface="gravel",
            highway="path",
            bridge=False,
            tunnel=False,
        )
        g[1][2]["highway"] = "residential"
        self.area = SimpleNamespace(
            G=g,
            land={},
            centre=xy[0],
            radius=2000,
            barriers={},
            labels=[],
            stamp="2026",
            stops=[
                Stop("viewpoint", "High <point>", xy[1], 1, 0, True, {}),
                Stop("pub", "Inn", xy[3], 3, 0, True, {}),
                Stop("viewpoint", "Over the water", xy[0], 0, 8, False, {}),
            ],
        )
        req = Request("A", km=0.8)
        terrain = SimpleNamespace(heights=lambda pts: pts[:, 0] / 10)
        self.walk = analyse(self.area, path, req, terrain, None)
        self.result = Result(req, self.area, [self.walk], 1, [0], [xy[0]])

    def test_interpolated_last_third_and_irregular_sampling(self):
        w = self.walk
        w.profile = (np.array([0, 200, 500, 700, 800]), np.array([5, 1, 0, 12, 5]))
        reverse = reverse_loop(w)
        np.testing.assert_array_equal(reverse.profile[0], [0, 100, 300, 600, 800])
        self.assertAlmostEqual(final_climb(w), 10)
        self.assertAlmostEqual(final_climb(reverse), 4 + 2 / 9)
        self.assertEqual(w.path, [0, 1, 2, 3, 0])

    def test_shared_approach_uses_first_encounter_both_ways(self):
        self.walk.path = [0, 1, 2, 3, 2, 1, 0]
        for w in (self.walk, reverse_loop(self.walk)):
            self.assertEqual(arrivals(self.area.G, w), [(0, 2), (0.2, 0), (0.6, 1)])

    def test_html_and_reverse_track_match(self):
        with TemporaryDirectory() as folder:
            report = self.result.export(folder).read_text()
            self.assertEqual(report.count('class="map"'), 1)
            self.assertIn('class="arrow"', report)
            self.assertIn('stroke="#74478b"', report)
            self.assertIn("longest stretch 200 m", report)
            self.assertIn("First viewpoint at 0.2 km", report)
            self.assertIn("First viewpoint at 0.6 km", report)
            self.assertNotIn("First viewpoint at 0.0 km", report)
            self.assertIn("High &lt;point&gt;", report)
            tracks = []
            for file in ("walk-1.gpx", "walk-1-reverse.gpx"):
                raw = (Path(folder) / file).read_bytes()
                self.assertIn(base64.b64encode(raw).decode(), report)
                tracks.append(
                    [
                        (p.attrib, p.findtext("{*}ele"))
                        for p in ET.fromstring(raw).findall(".//{*}trkpt")
                    ]
                )
            self.assertEqual(tracks[0], tracks[1][::-1])
            self.assertNotEqual(tracks[0], tracks[1])
            self.assertEqual(
                len(set(re.findall('<polyline points="([^"]+)"', report))), 2
            )

    def test_missing_heights_and_non_loop(self):
        self.walk.profile = (self.walk.profile[0], None)
        self.walk.ascent = self.walk.descent = self.walk.grade = self.walk.minutes = (
            None
        )
        with TemporaryDirectory() as folder:
            report = self.result.export(folder).read_text()
            self.assertNotIn("up in last third", report)
            self.assertIn("Terrain unavailable", report)
            self.assertNotIn(
                b"<ele>", (Path(folder) / "walk-1-reverse.gpx").read_bytes()
            )
        self.result.request.kind = "out-and-back"
        with TemporaryDirectory() as folder:
            report = self.result.export(folder).read_text()
            self.assertNotIn("Which way round?", report)
            self.assertFalse((Path(folder) / "walk-1-reverse.gpx").exists())
