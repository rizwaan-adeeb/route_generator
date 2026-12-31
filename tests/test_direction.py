import base64
import json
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

    def test_terrain_and_warnings_follow_both_directions(self):
        self.walk.warnings.append("Steep path & steps")
        self.walk.technical = "hard"
        with TemporaryDirectory() as folder:
            report = self.result.export(folder).read_text()
            self.assertIn("Terrain <strong>hard</strong>", report)
            self.assertIn("Steep path &amp; steps", report)
            for suffix in ("", "-reverse"):
                desc = ET.parse(Path(folder) / f"walk-1{suffix}.gpx").findtext(
                    ".//{*}desc"
                )
                self.assertIn("Terrain hard", desc)
                self.assertIn("Steep path & steps", desc)

    def test_route_role_is_visible_without_changing_walk_number(self):
        self.walk.role = "Less climbing"
        with TemporaryDirectory() as folder:
            report = self.result.export(folder).read_text()
            self.assertIn(
                "Walk 1 · 0.80 km<span><strong>Less climbing</strong></span>", report
            )

    def test_garmin_names_omit_search_and_distinguish_direction(self):
        self.result.request.start = "Private postcode"
        with TemporaryDirectory() as folder:
            report = self.result.export(folder).read_text()
            for suffix, direction in [("", "F"), ("-reverse", "R")]:
                raw = (Path(folder) / f"walk-1{suffix}.gpx").read_bytes()
                self.assertNotIn(b"Private postcode", raw)
                name = ET.fromstring(raw).findtext(".//{*}name")
                self.assertRegex(name, rf"^W1{direction} 0\.8km [0-9a-f]{{4}}$")
                self.assertIn(f'data-course="{name}"', report)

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

    def test_arrows_skip_regularly_spaced_spurs(self):
        # Every 5%, 15%, ... of total distance lies on a retraced spur.
        from ai_router.render import map_svg

        g = nx.Graph()
        path = []
        for i in range(10):
            theta = i * np.pi / 5
            g.add_node(i, xy=(100 * np.cos(theta), 100 * np.sin(theta)))
            mid = theta + np.pi / 10
            for n, r in ((10 + i, 100), (20 + i, 108)):
                g.add_node(n, xy=(r * np.cos(mid), r * np.sin(mid)))
            path.extend([i, 10 + i, 20 + i, 10 + i])
        path.append(0)
        nx.add_path(g, path, highway="path")
        self.area.G = g
        self.walk.path = path
        self.walk.stops = []
        svg = map_svg(self.result, self.walk, [[]])
        self.assertEqual(svg.count('class="arrow"'), 10)

    def test_cluster_inset_and_tabs(self):
        self.walk.stops = [
            Stop("bench", str(i), (200, 0), 1, 0, True, {}) for i in range(14)
        ]
        with TemporaryDirectory() as folder:
            report = self.result.export(folder).read_text()
        positions = re.findall(r'translate\(([\d.-]+),([\d.-]+)\)" class="pin"', report)
        self.assertEqual(len(set(positions)), 15)
        self.assertTrue(
            all(17 <= float(x) <= 783 and 17 <= float(y) <= 613 for x, y in positions)
        )
        nav = report.split("<nav>")[1].split("</nav>")[0]
        self.assertIn(f"{self.walk.ascent:.0f} m up · longest road 200 m", nav)
        self.assertIn('</svg></div><div class="controls">', report)

    def test_timetable_in_both_directions(self):
        # Stops fall halfway up a climb or partway down a descent.
        w = self.walk
        w.profile = (
            np.array([0, 100, 300, 500, 700, 800]),
            np.array([0, 0, 16, 4, 10, 0]),
        )
        w.ascent = 22.0
        w.stops[0].name = 'Peak "<East>" & West'
        w.stops.append(Stop("bench", "Far bench", (200, 200), 2, 41, True, {}))
        with TemporaryDirectory() as folder:
            report = self.result.export(folder).read_text()
        self.assertIn('<section data-km="0.8" data-up="22.0">', report)
        self.assertIn('<span class="finish" hidden></span>', report)
        self.assertIn('<strong class="walking">', report)
        self.assertIn('data-name="Peak &quot;&lt;East&gt;&quot; &amp; West"', report)
        orders = [ET.fromstring(item) for item in re.findall(r"<ol>.*?</ol>", report)]
        self.assertEqual(len(orders), 2)
        self.assertEqual(report.count('class="route-line"'), 1)
        times = re.findall(r'data-half="([^"]+)"', report)
        self.assertEqual(len(times), 2)
        for i, speed in enumerate((3, 4, 5, 6)):
            # Half the duration lies in a descent going forward, but in
            # a climbing segment at the same location in reverse.
            self.assertAlmostEqual(float(times[0].split(",")[i]), 0.4 - speed / 120)
            self.assertAlmostEqual(
                float(times[1].split(",")[i]),
                0.3 + (6 / speed + 0.1) / (60 / speed + 6),
            )
        for order, climbs, kinds in [
            (orders[0], [0, 8, 16, 19], ["", "viewpoint", "", "pub"]),
            (orders[1], [0, 10, 16, 22], ["", "pub", "", "viewpoint"]),
        ]:
            self.assertEqual([float(li.get("data-up")) for li in order], climbs)
            self.assertEqual(
                [float(li.get("data-km")) for li in order], [0, 0.2, 0.4, 0.6]
            )
            self.assertEqual([li.get("data-kind") for li in order], kinds)
            for li in order:
                self.assertIsNotNone(li.find('div/small/span[@class="eta"]'))

    def test_timetable_missing_terrain_is_not_flat(self):
        w = self.walk
        w.profile = (w.profile[0], None)
        w.ascent = w.descent = w.grade = w.minutes = None
        with TemporaryDirectory() as folder:
            report = self.result.export(folder).read_text()
        self.assertIn('<section data-km="0.8" data-up="">', report)
        self.assertIn('<strong class="walking">—</strong>', report)
        self.assertEqual(report.count('data-up=""'), 1 + 2 * len(w.stops))
        self.assertEqual(report.count('data-half=""'), 2)

    def test_repeated_stop_encounters_use_each_directions_climb(self):
        w = self.walk
        w.path = [0, 1, 0, 1, 2, 3, 0]
        w.km = 1.2
        w.profile = (np.arange(0, 1201, 200), np.array([0, 10, 0, 10, 5, 20, 0]))
        w.ascent = w.descent = 35.0
        with TemporaryDirectory() as folder:
            report = self.result.export(folder).read_text()
        orders = [ET.fromstring(item) for item in re.findall(r"<ol>.*?</ol>", report)]
        self.assertEqual(len(orders), 2)
        for order, first, again in [
            (orders[0], 0.2, [[0.6, 20.0]]),
            (orders[1], 0.6, [[1.0, 35.0]]),
        ]:
            self.assertEqual(len(order), 3)
            self.assertEqual([li.findtext("b") for li in order], ["1", "2", "3"])
            self.assertIsNone(order[0].get("data-again"))  # unlinked start
            summit = order.find('li[@data-kind="viewpoint"]')
            self.assertEqual(float(summit.get("data-km")), first)
            self.assertEqual(json.loads(summit.get("data-again")), again)
        w.profile = (w.profile[0], None)
        w.ascent = w.descent = w.grade = w.minutes = None
        with TemporaryDirectory() as folder:
            self.assertNotIn("data-again=", self.result.export(folder).read_text())
