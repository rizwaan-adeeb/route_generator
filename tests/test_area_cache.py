"""One exact map window per planner, isolated from estimates and callers."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from ai_router import Planner, Request
from ai_router.data import connect
from ai_router.graph import Area
from ai_router.localmaps import _index
from tests.test_localmaps import XML


class AreaCacheTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.region = self.root / "region"
        self.region.mkdir()
        self.map = self.region / "county.sqlite"
        _index(BytesIO(XML), self.map)
        self.enterContext(
            patch("ai_router.planner.Terrain")
        ).return_value.heights.side_effect = lambda points: np.zeros(len(points))
        self.planner = Planner(self.root)
        _index(BytesIO(XML), self.root / "county.sqlite")
        self.enterContext(
            patch("ai_router.localmaps.map_folder", return_value=self.region)
        )
        self.build = self.enterContext(patch("ai_router.planner.Area", wraps=Area))
        self.walk = Request(
            (52.933, -4.524), kind="point-to-point", end=(52.933, -4.523)
        )

    def test_search_changes_reuse_window_without_sharing_mutable_results(self):
        first = self.planner.plan(self.walk)
        first.walks[0].stops[0].tags["access"] = "private"
        first.area.G.remove_edge(1, 2)
        second = self.planner.plan(replace(self.walk, prefer=("coast",)))
        self.assertTrue(second.area.G.has_edge(1, 2))
        self.assertNotIn("access", second.walks[0].stops[0].tags)
        self.assertEqual(self.build.call_count, 1)
        second.export(self.root / "export")

    def test_exact_window_and_avoid_set_only(self):
        for change in [
            {},
            {"avoid": ("roads", "steps")},
            {"avoid": ("steps", "roads")},
            {"km": 1},
            {"km": 1, "start": (52.93301, -4.524)},
            {},
        ]:
            self.planner.plan(replace(self.walk, **change))
        self.assertEqual(self.build.call_count, 5)

    def test_atomic_map_replacement_invalidates(self):
        first = self.planner.plan(self.walk)
        updated = self.region / "updated"
        _index(BytesIO(XML.replace(b"2026-01-01", b"2026-02-01")), updated)
        updated.replace(self.map)
        second = self.planner.plan(self.walk)
        self.assertNotEqual(first.area.stamp, second.area.stamp)
        self.assertEqual(self.build.call_count, 2)

    def test_replacement_between_stat_and_open_cannot_reuse_old_rows(self):
        first = self.planner.plan(self.walk)
        updated = self.region / "updated"
        _index(BytesIO(XML.replace(b"2026-01-01", b"2026-02-01")), updated)

        def replace_before_connect(folder):
            if folder == self.region:
                updated.replace(self.map)
            return connect(folder)

        with patch("ai_router.planner.connect", side_effect=replace_before_connect):
            second = self.planner.plan(self.walk)
        self.assertNotEqual(first.area.stamp, second.area.stamp)
        self.assertEqual(second.area.stamp, self.planner.plan(self.walk).area.stamp)

    def test_oversized_graph_is_still_routable_but_not_retained(self):
        with patch("ai_router.planner.MAX_CACHED_NODES", 1):
            for _ in range(2):
                self.assertTrue(self.planner.plan(self.walk).walks)
        self.assertEqual(self.build.call_count, 2)

    def test_parallel_calls_share_only_the_template(self):
        with ThreadPoolExecutor(3) as workers:
            results = list(workers.map(self.planner.plan, [self.walk] * 3))
        self.assertEqual(self.build.call_count, 1)
        self.assertEqual(len({id(r.area.G) for r in results}), 3)
        self.assertTrue(all(r.walks[0].path == [1, 2] for r in results))
