"""Tidal metadata survives indexing and legacy maps still work offline."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import requests

from ai_router.data import connect, has_tidal_tags
from ai_router.localmaps import has_megalith_tags, map_folder

XML = b"""<osm><meta osm_base="2026-01-01T00:00:00Z"/>
<node id="3" lat="52.933" lon="-4.522"><tag k="tidal" v="yes"/></node>
<way id="8">
<nd ref="1" lat="52.933" lon="-4.524"/><nd ref="3" lat="52.933" lon="-4.522"/>
<tag k="highway" v="path"/><tag k="tidal" v="yes"/>
</way>
<way id="9">
<nd ref="4" lat="52.932" lon="-4.524"/><nd ref="5" lat="52.932" lon="-4.522"/>
<tag k="natural" v="coastline"/>
</way></osm>"""


class TidalMapData(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.centre = (230000, 340000)
        self.get = self.enterContext(patch("ai_router.localmaps.requests.get"))
        self.response = self.get.return_value.__enter__.return_value
        self.response.iter_content.return_value = [XML]
        self.folder = map_folder(self.root, self.centre, 1000)

    def downgrade(self):
        with closing(sqlite3.connect(self.folder / "county.sqlite")) as db:
            db.execute("PRAGMA user_version = 0")
        self.get.reset_mock()

    def test_tidal_node_way_and_coast_geometry(self):
        query = self.get.call_args.kwargs["params"]["data"]
        self.assertEqual(query.count("tidal"), 2)
        with closing(connect(self.folder)) as db:
            self.assertTrue(has_tidal_tags(db))
            features = {
                ident: (json.loads(tags), json.loads(coords))
                for ident, tags, coords in db.execute(
                    "SELECT id,tags,coords FROM features"
                )
            }
        self.assertEqual(features[3][0]["tidal"], "yes")
        self.assertEqual(features[-8][0]["tidal"], "yes")
        self.assertEqual(features[-9][0]["natural"], "coastline")
        self.assertEqual(len(features[-9][1]), 2)

    def test_legacy_refresh_is_optional_and_atomic(self):
        self.downgrade()
        self.assertEqual(map_folder(self.root, self.centre, 1000), self.folder)
        self.get.assert_not_called()
        original = (self.folder / "county.sqlite").read_bytes()
        self.get.side_effect = requests.Timeout
        self.assertEqual(
            map_folder(self.root, self.centre, 1000, refresh_tides=True), self.folder
        )
        self.get.side_effect = None
        self.response.iter_content.return_value = [XML[:-8]]
        self.assertEqual(
            map_folder(self.root, self.centre, 1000, refresh_tides=True), self.folder
        )
        self.assertEqual((self.folder / "county.sqlite").read_bytes(), original)
        with closing(connect(self.folder)) as db:
            self.assertFalse(has_tidal_tags(db))
        self.response.iter_content.return_value = [XML]
        self.assertEqual(
            map_folder(self.root, self.centre, 1000, refresh_tides=True), self.folder
        )
        with closing(connect(self.folder)) as db:
            self.assertTrue(has_tidal_tags(db))
        map_folder(self.root, self.centre, 1000, refresh_tides=True)
        self.assertEqual(self.get.call_count, 3)

    def test_prefer_modern_cache_even_if_larger(self):
        self.downgrade()
        larger = map_folder(self.root, self.centre, 3000)
        self.assertNotEqual(larger, self.folder)
        self.assertEqual(map_folder(self.root, self.centre, 1000), larger)
        self.get.assert_called_once()

    def test_megalith_refresh_retains_best_legacy_map_offline(self):
        self.downgrade()
        larger = map_folder(self.root, self.centre, 3000)
        with closing(sqlite3.connect(larger / "county.sqlite")) as db:
            db.execute("PRAGMA user_version = 1")
        self.get.side_effect = requests.Timeout
        folder = map_folder(
            self.root, self.centre, 1000, refresh_tides=True, refresh_megaliths=True
        )
        self.assertEqual(folder, larger)
        with closing(connect(folder)) as db:
            self.assertTrue(has_tidal_tags(db))
            self.assertFalse(has_megalith_tags(db))
        self.get.side_effect = None
        folder = map_folder(self.root, self.centre, 1000, refresh_megaliths=True)
        with closing(connect(folder)) as db:
            self.assertTrue(has_megalith_tags(db))
