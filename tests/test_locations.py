import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ai_router.data import locate, place_names, uk_location


class PlaceTests(unittest.TestCase):
    def test_local_suggestions_and_ambiguity(self):
        with (
            TemporaryDirectory() as folder,
            closing(sqlite3.connect(Path(folder) / "county.sqlite")) as db,
        ):
            db.execute("CREATE TABLE features(label,tags,x,east,y,north,postcode)")
            for name, x, kind in [
                ("Watlington", -1, "town"),
                ("Watlington", -1.2, "farm"),
                ("Milton", -1.1, "village"),
                ("MILTON", -1.4, "hamlet"),
                ("Abingdon", -1.27, "town"),
                ("Abingdon", -1.271, "suburb"),
            ]:
                db.execute(
                    "INSERT INTO features VALUES (?,?,?,?,?,?,?)",
                    (name, json.dumps({"place": kind}), x, x, 51.5, 51.5, ""),
                )
            db.commit()
            self.assertEqual(place_names(folder), ["Abingdon", "Watlington"])
            self.assertEqual(locate(db, "watlington"), (-1, 51.5))
            with self.assertRaisesRegex(ValueError, "Try Watlington"):
                locate(db, "watligton")
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                locate(db, "Milton")

    def test_postcodes_skip_fuzzy_search_and_keep_local_priority(self):
        with (
            TemporaryDirectory() as folder,
            closing(sqlite3.connect(":memory:")) as db,
            patch(
                "ai_router.data._places", side_effect=AssertionError("scanned places")
            ),
            patch("requests.get", side_effect=AssertionError("online lookup")),
        ):
            db.execute("CREATE TABLE features(label,tags,x,east,y,north,postcode)")
            cache = Path(folder) / "postcodes" / "AB123CD.json"
            cache.parent.mkdir()
            for longitude in (-2.1, -2.2):
                cache.write_text(
                    json.dumps(
                        {"postcode": "AB123CD", "longitude": longitude, "latitude": 57}
                    )
                )
                self.assertEqual(
                    uk_location(folder, db, " ab12  3cd "), (longitude, 57)
                )
            insert = "INSERT INTO features VALUES ('','{}',?,?,57,57,'AB123CD')"
            db.execute(insert, (-2, -2))
            self.assertEqual(uk_location(folder, db, "ab12\t3cd"), (-2, 57))
            db.execute(insert, (-2.5, -2.5))
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                uk_location(folder, db, "AB12 3CD")

    def test_unknown_postcode_preserves_lookup_error(self):
        with (
            TemporaryDirectory() as folder,
            closing(sqlite3.connect(":memory:")) as db,
            patch("requests.get") as get,
        ):
            db.execute("CREATE TABLE features(label,tags,x,east,y,north,postcode)")
            get.return_value.status_code = 404
            with self.assertRaisesRegex(ValueError, "Postcode not found"):
                uk_location(folder, db, "AB12 3CD")
