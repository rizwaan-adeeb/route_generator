import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import requests

from ai_router.postcodes import resolve

NEFYN = {"postcode": "LL53 6NE", "latitude": 52.93253, "longitude": -4.523407}


class PostcodeTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.get = self.enterContext(patch("ai_router.postcodes.requests.get"))
        self.response = self.get.return_value
        self.response.status_code = 200
        self.response.json.return_value = {"result": dict(NEFYN, extra="discard")}

    def test_no_other_inputs_leave_the_device(self):
        for value in ["Nefyn", "LL53", "1 Hill Rd", "52,-4", "../LL536NE", (52, -4)]:
            self.assertIsNone(resolve(self.root, value))
        self.get.assert_not_called()

    def test_nefyn_normalized_and_cached(self):
        self.assertEqual(resolve(self.root, " ll53  6ne "), (-4.523407, 52.93253))
        path = self.root / "postcodes" / "LL536NE.json"
        self.assertEqual(json.loads(path.read_text()), dict(NEFYN, postcode="LL536NE"))
        self.get.side_effect = requests.Timeout()
        self.assertEqual(resolve(self.root, "LL536NE"), (-4.523407, 52.93253))
        self.get.assert_called_once_with(
            "https://api.postcodes.io/postcodes/LL536NE", timeout=(5, 12)
        )

    def test_other_uk_formats(self):
        for code in ("BT1 5GS", "W1A 1AA", "SW1A 1AA", "M1 1AE", "EH1 1YZ"):
            self.response.json.return_value = {"result": dict(NEFYN, postcode=code)}
            self.assertIsNotNone(resolve(self.root, code))

    def test_bad_cache_is_replaced(self):
        path = self.root / "postcodes" / "LL536NE.json"
        path.parent.mkdir()
        path.write_text("partial")
        self.assertEqual(resolve(self.root, "LL53 6NE"), (-4.523407, 52.93253))
        self.assertEqual(json.loads(path.read_text())["postcode"], "LL536NE")

    def test_errors_are_not_cached(self):
        for result in [
            None,
            {},
            dict(NEFYN, longitude=None),
            dict(NEFYN, latitude=45),
            dict(NEFYN, postcode="M1 1AE"),
        ]:
            self.response.json.return_value = {"result": result}
            with self.assertRaisesRegex(ValueError, "No usable location"):
                resolve(self.root, "LL53 6NE")
        self.response.status_code = 404
        with self.assertRaisesRegex(ValueError, "Postcode not found"):
            resolve(self.root, "LL53 6NE")
        self.get.side_effect = requests.Timeout()
        with self.assertRaisesRegex(ValueError, "internet"):
            resolve(self.root, "LL53 6NE")
        self.assertFalse((self.root / "postcodes").exists())
