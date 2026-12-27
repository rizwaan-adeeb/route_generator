import os
import unittest
from contextlib import closing
from unittest.mock import patch

from ai_router import Planner, Request
from ai_router.data import connect, uk_location


class UKCoverage(unittest.TestCase):
    @unittest.skipUnless(os.getenv("WALK_INTEGRATION"), "needs the prepared county")
    def test_bundled_locations_stay_offline(self):
        with patch("requests.get", side_effect=AssertionError("unexpected download")):
            with closing(connect("data")) as db:
                self.assertTrue(uk_location("data", db, "GL560RP"))
            self.assertTrue(
                Planner()
                .plan(
                    Request(
                        "Watlington", km=8, parking=True, radius_km=1.2, max_ascent=300
                    )
                )
                .walks
            )

    @unittest.skipUnless(os.getenv("WALK_WALES"), "needs cached North Wales walk")
    def test_cached_walk(self):
        with patch("requests.get", side_effect=AssertionError("unexpected download")):
            result = Planner().plan(Request(os.environ["WALK_WALES"], km=8, limit=40))
        self.assertTrue(result.walks)
        self.assertLess(result.offsets[0], 100)
        self.assertIn("km", result.walks[0].summary())
