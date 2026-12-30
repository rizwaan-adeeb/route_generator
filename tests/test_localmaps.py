"""Use a tiny Overpass response to exercise real map indexing and routing."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import requests

from ai_router.data import connect
from ai_router.graph import Area, project
from ai_router.localmaps import map_folder

XML = b"""<osm version="0.6"><meta osm_base="2026-01-01T00:00:00Z"/>
<node id="3" lat="52.933" lon="-4.522"><tag k="access" v="private"/></node>
<node id="2" lat="52.933" lon="-4.523"><tag k="amenity" v="bench"/></node>
<way id="8">
<nd ref="1" lat="52.933" lon="-4.524"/><nd ref="2" lat="52.933" lon="-4.523"/>
<nd ref="3" lat="52.933" lon="-4.522"/><tag k="highway" v="path"/>
</way></osm>"""


class AreaDownloads(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.centre = project(-4.523407, 52.93253)
        self.get = self.enterContext(patch("ai_router.localmaps.requests.get"))
        self.response = self.get.return_value.__enter__.return_value
        self.response.iter_content.return_value = [XML[:41], XML[41:]]

    def test_paths_restrictions_and_cached_overlap(self):
        notify = Mock()
        folder = map_folder(self.root, self.centre, 6450, notify)
        with closing(connect(folder)) as db:
            area = Area(db, self.centre, 6450)
        self.assertTrue(area.G.has_edge(1, 2))
        self.assertNotIn(3, area.G)
        self.assertTrue(area.stops[0].linked)
        self.assertEqual(area.stops[0].kind, "bench")
        self.assertEqual(area.stamp, "2026-01-01T00:00:00Z")
        query = self.get.call_args.kwargs["params"]["data"]
        self.assertIn("foot:conditional", query)
        self.assertIn("out geom", query)
        self.assertNotIn("-4.523407", query)
        other = (self.centre[0] + 400, self.centre[1])
        self.assertEqual(map_folder(self.root, other, 6000, notify), folder)
        notify.assert_called_once_with()
        self.get.assert_called_once()
        self.assertNotEqual(map_folder(self.root, other, 8000), folder)
        self.assertEqual(self.get.call_count, 2)

    def test_partial_responses_never_replace_cache(self):
        folder = map_folder(self.root, self.centre, 1000)
        for data in [
            XML[:-10],
            XML.replace(b"</osm>", b"<remark>timeout</remark></osm>"),
            b"<osm/>",
            b"<html/>",
            XML.replace(b'ref="2"', b'name="missing"'),
        ]:
            self.response.iter_content.return_value = [data]
            with self.subTest(data=data), self.assertRaises(ValueError):
                map_folder(self.root, self.centre, 3000)
        self.get.side_effect = requests.Timeout
        with self.assertRaisesRegex(ValueError, "connection"):
            map_folder(self.root, self.centre, 3000)
        self.assertEqual(map_folder(self.root, self.centre, 1000), folder)
        self.assertEqual(list((self.root / "regions").iterdir()), [folder])

    def test_oversize_or_corrupt_cache(self):
        with (
            patch("ai_router.localmaps.MAX_BYTES", 50),
            self.assertRaisesRegex(ValueError, "too large"),
        ):
            map_folder(self.root, self.centre, 1500)
        folder = map_folder(self.root, self.centre, 1500)
        (folder / "county.sqlite").write_bytes(b"damaged")
        self.assertEqual(map_folder(self.root, self.centre, 1500), folder)
        self.assertEqual(self.get.call_count, 3)
        with closing(connect(folder)) as db:
            self.assertTrue(Area(db, self.centre, 1500).G.has_edge(1, 2))

    def test_radius_validation(self):
        for invalid in (0, 30001, float("nan")):
            with self.assertRaises(ValueError):
                map_folder(self.root, self.centre, invalid)
        self.get.assert_not_called()
