import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ai_router import Planner, Request
from ai_router.graph import Stop
from ai_router.planner import analyse
from ai_router.render import gpx
from tests.test_quality import network


class CoastalWalkTests(unittest.TestCase):
    def setUp(self):
        self.graph = network((0, 1, 100), (1, 2, 300))
        for _, _, e in self.graph.edges(data=True):
            e.update(coast=0, beach=1)
        self.area = SimpleNamespace(
            G=self.graph,
            land={"coast": [], "beach": []},
            centre=(0, 0),
            radius=5000,
            barriers={},
            stops=[],
            tidal_data=True,
        )
        self.terrain = SimpleNamespace(heights=lambda points: np.ones(len(points)))

    def walk(self, *prefer):
        return analyse(
            self.area,
            [0, 1, 2],
            Request("A", kind="point-to-point", end="B", prefer=prefer),
            self.terrain,
            None,
        )

    def test_nearby_is_not_access(self):
        nearby = self.walk("beach")
        self.graph[0][1]["beach_contact"] = True
        contact = self.walk("beach")
        self.assertGreater(contact.score, nearby.score)
        self.assertFalse(nearby.reasons)
        self.assertIn("check access", contact.reasons[0])

    def test_viewpoint_and_distance(self):
        self.graph[0][1]["coast"] = 1
        self.area.stops = [
            Stop("viewpoint", "Lookout", (10, 0), 1, 0, True, {}, coastal=True)
        ]
        self.assertEqual(
            self.walk("coast", "coastal_viewpoint").reasons,
            ["25% within 250 m of the coast", "Coastal viewpoint"],
        )
        self.area.stops[0].linked = False
        self.assertFalse(self.walk("coastal_viewpoint").reasons)

    def test_tidal_warning_reaches_gpx_without_preference(self):
        self.graph[1][2]["tidal"] = True
        data = gpx(self.graph, self.walk(), "sample")
        self.assertIn(b"Mapped tidal section", data)
        self.assertIn(b"No live tide data", data)

    def test_avoid_refuses_legacy_fallback(self):
        with (
            patch("ai_router.planner.connect", return_value=Mock()),
            patch("ai_router.planner.ensure_access_index"),
            patch("ai_router.planner.has_tidal_tags", return_value=False),
            patch("ai_router.localmaps.map_folder", return_value="legacy"),
            patch("ai_router.planner.Terrain"),
            patch("ai_router.planner.locate", return_value=(-4.5, 52.93)),
            self.assertRaisesRegex(ValueError, "lacks tidal tags"),
        ):
            Planner().plan(Request("A", km=5, avoid=("tidal",)))
