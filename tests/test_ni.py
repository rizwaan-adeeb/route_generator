import gzip
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import requests

from ai_router.ni import NorthernTerrain, _download


@patch("ai_router.ni._SIDE", 3)
class NorthernTerrainTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.terrain = NorthernTerrain(self.root)
        self.sample = gzip.compress(
            np.array(
                [[100, 110, 120], [50, 60, 70], [0, 10, -32768]], dtype=">i2"
            ).tobytes()
        )

    @patch(
        "ai_router.ni.unproject",
        return_value=([-5.75, -5.5, -5.25], [54.75, 54.5, 54.25]),
    )
    @patch("ai_router.ni._download")
    def test_bilinear_void_and_disk_cache(self, download, inverse):
        download.return_value = self.sample
        for terrain in [self.terrain, NorthernTerrain(self.root)]:
            heights = terrain.heights(np.zeros((3, 2)))
            np.testing.assert_allclose(heights, [80, 60, np.nan])
        download.assert_called_once()
        self.assertTrue(download.call_args.args[0].endswith("/N54/N54W006.hgt.gz"))

    @patch("ai_router.ni._download")
    def test_bad_data_and_recovery(self, download):
        download.side_effect = [
            requests.Timeout(),
            gzip.compress(b"short"),
            self.sample,
        ]
        for _ in range(2):
            self.assertIsNone(self.terrain.tile(-6, 54))
        self.assertEqual(download.call_count, 1)
        self.assertIsNone(NorthernTerrain(self.root).tile(-6, 54))
        self.assertFalse((self.root / "skadi" / "N54W006.hgt.gz").exists())
        self.assertIsNotNone(NorthernTerrain(self.root).tile(-6, 54))

    @patch("ai_router.ni._LIMIT", 5)
    @patch("ai_router.ni.requests.get")
    def test_oversized_tile(self, get):
        get.return_value.__enter__.return_value.iter_content.return_value = [
            b"123",
            b"456",
        ]
        with self.assertRaises(ValueError):
            _download("https://example.invalid")
