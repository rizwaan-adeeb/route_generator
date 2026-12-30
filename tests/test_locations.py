import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_router.data import locate, place_names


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
