"""County and regional walking maps must retain standalone access restrictions."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import osmium as osm

from ai_router.data import connect, ensure_access_index
from ai_router.localmaps import _query


class AccessIndex(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.pbf = self.root / "oxfordshire.osm.pbf"
        self.path = self.root / "county.sqlite"

    def make_legacy(self, version):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(f"PRAGMA user_version = {version}")

    def test_standalone_access_nodes_survive_county_upgrade(self):
        self.make_legacy(1)
        tags = {
            "ford": "yes",
            "locked": "yes",
            "crossing": "no",
            "access": "private",
            "foot": "no",
            "foot:conditional": "no @ (sunset-sunrise)",
            "access:conditional": "no @ (Mo)",
        }
        node_query = _query(450000, 200000, 1000).split("way[")[0]
        with osm.SimpleWriter(str(self.pbf)) as writer:
            for ident, (key, value) in enumerate(tags.items(), 1):
                self.assertIn(key, node_query)
                writer.add_node(
                    osm.osm.mutable.Node(
                        id=ident, location=(-1 + ident * 0.001, 51.8), tags={key: value}
                    )
                )
            writer.add_way(
                osm.osm.mutable.Way(
                    id=100,
                    nodes=list(range(1, len(tags) + 1)),
                    tags={"highway": "path"},
                )
            )
        ensure_access_index(self.root)
        with closing(connect(self.root)) as db:
            rows = db.execute("SELECT tags FROM features WHERE id > 0 ORDER BY id")
            self.assertEqual(
                [json.loads(row[0]) for row in rows], [{k: v} for k, v in tags.items()]
            )
            self.assertEqual(
                db.execute("SELECT count(*) FROM features WHERE id < 0").fetchone(),
                (1,),
            )
        self.pbf.unlink()
        ensure_access_index(self.root)

    def test_legacy_map_never_silently_reused_on_failed_rebuild(self):
        self.make_legacy(0)
        old = self.path.read_bytes()
        with self.assertRaisesRegex(FileNotFoundError, "prepare"):
            ensure_access_index(self.root)
        self.pbf.write_bytes(b"invalid")
        with self.assertRaises(OSError):
            ensure_access_index(self.root)
        self.assertEqual(self.path.read_bytes(), old)
        self.assertEqual(set(self.root.iterdir()), {self.path, self.pbf})

    def test_unprepared_folder_does_not_create_an_empty_database(self):
        ensure_access_index(self.root)
        self.assertFalse(self.path.exists())
