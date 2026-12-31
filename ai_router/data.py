"""Fetch public source files and build a queryable county index once."""

import json
import sqlite3
import zipfile
from collections import defaultdict
from contextlib import closing
from difflib import get_close_matches
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from .postcodes import postcode_key, resolve

PBF = "https://download.geofabrik.de/europe/united-kingdom/england/oxfordshire-latest.osm.pbf"
TERRAIN = "https://api.os.uk/downloads/v1/products/Terrain50/downloads"
KEYS = {
    "amenity",
    "tourism",
    "leisure",
    "natural",
    "tidal",
    "landuse",
    "waterway",
    "historic",
    "site_type",
    "archaeological_site",
    "megalith_type",
    "megalithic_type",
    "megalith",
    "place",
    "addr:postcode",
    "barrier",
    "highway",
    "railway",
    "shop",
    "public_transport",
}
NODE_ACCESS = {
    "locked",
    "access",
    "foot",
    "foot:conditional",
    "access:conditional",
    "ford",
    "crossing",
}
NODE_KEYS = KEYS | NODE_ACCESS
KEEP = NODE_KEYS | {
    "name",
    "surface",
    "tracktype",
    "smoothness",
    "bridge",
    "tunnel",
    "sidewalk",
    "area",
    "designation",
    "fee",
    "opening_hours",
    "addr:street",
    "addr:housenumber",
    "wheelchair",
    "dog",
    "oneway:foot",
    "footway",
    "sac_scale",
    "informal",
    "parking",
    "capacity",
    "operator",
    "bench",
    "bicycle",
    "covered",
}


def has_tidal_tags(db):
    """Version 1 started retaining tidal tags, even on otherwise untagged nodes."""
    return db.execute("PRAGMA user_version").fetchone()[0] >= 1


def fetch(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    for dest, url in [("oxfordshire.osm.pbf", PBF), ("terrain.zip", TERRAIN)]:
        file = folder / dest
        if file.exists():
            continue
        if url == TERRAIN:
            listing = requests.get(url, timeout=30)
            listing.raise_for_status()
            url = next(
                i["url"] for i in listing.json() if i["format"].startswith("ASCII Grid")
            )
        tmp = file.with_suffix(".part")
        with (
            requests.get(url, stream=True, timeout=120) as response,
            tmp.open("wb") as out,
        ):
            response.raise_for_status()
            for chunk in response.iter_content(1024 * 1024):
                out.write(chunk)
        if dest.endswith(".zip") and not zipfile.is_zipfile(tmp):
            raise ValueError("Invalid terrain archive")
        tmp.replace(file)


# County version 1 retained tidal tags but skipped standalone access nodes.
# Version 3 retains megalith classifications even without a historic tag.
COUNTY_VERSION = 3


def ensure_access_index(folder):
    """Upgrade legacy county maps from the local extract before routing."""
    folder = Path(folder)
    if not (folder / "county.sqlite").exists():
        return
    with closing(connect(folder)) as db:
        if db.execute("PRAGMA user_version").fetchone()[0] >= COUNTY_VERSION:
            return
    index(folder)


def index(folder):
    folder = Path(folder)
    src = folder / "oxfordshire.osm.pbf"
    if not src.is_file():
        raise FileNotFoundError(
            "Missing county extract for access checks. Run 'python -m ai_router prepare' first."
        )
    with TemporaryDirectory(dir=folder) as staging:
        tmp = Path(staging) / "index.sqlite"
        with closing(sqlite3.connect(tmp)) as db:
            try:
                _build_index(db, str(src))
            except RuntimeError as exc:
                raise OSError(
                    f"Could not index {src}. Check the county extract."
                ) from exc
            db.execute(f"PRAGMA user_version = {COUNTY_VERSION}")
            db.commit()
        tmp.replace(folder / "county.sqlite")


def _build_index(db, src):
    import osmium as osm

    db.executescript("""
        CREATE TABLE metadata(stamp);
        CREATE TABLE features(id INTEGER, x REAL, y REAL, east REAL, north REAL,
                              label TEXT, postcode TEXT, tags TEXT, coords TEXT);
    """)
    nodes = osm.FileProcessor(src, osm.osm.NODE).with_filter(
        osm.filter.KeyFilter(*NODE_KEYS)
    )
    db.execute(
        "INSERT INTO metadata VALUES (?)",
        (nodes.header.get("osmosis_replication_timestamp"),),
    )

    def add(obj, coords):
        tags = {t.k: t.v for t in obj.tags if t.k in KEEP}
        xs, ys = zip(*[(x, y) for _, x, y in coords])
        label = (
            tags.get("name")
            or " ".join(
                tags.get(k, "") for k in ("addr:housenumber", "addr:street")
            ).strip()
        )
        db.execute(
            "INSERT INTO features VALUES (?,?,?,?,?,?,?,?,?)",
            (
                obj.id if obj.is_node() else -obj.id,
                min(xs),
                min(ys),
                max(xs),
                max(ys),
                label,
                tags.get("addr:postcode", "").upper().replace(" ", ""),
                json.dumps(tags),
                json.dumps(coords),
            ),
        )

    for n in nodes:
        if n.location.valid():
            add(n, [(n.id, n.lon, n.lat)])
    ways = (
        osm.FileProcessor(src, osm.osm.NODE | osm.osm.WAY)
        .with_locations()
        .with_filter(osm.filter.EntityFilter(osm.osm.WAY))
        .with_filter(osm.filter.KeyFilter(*KEYS))
    )
    for w in ways:
        if len(w.nodes) >= 2 and all(n.location.valid() for n in w.nodes):
            add(w, [(n.ref, n.lon, n.lat) for n in w.nodes])
    db.executescript(
        "CREATE INDEX label_idx ON features(label COLLATE NOCASE);"
        "CREATE INDEX postcode_idx ON features(postcode);"
    )


def connect(folder):
    path = Path(folder) / "county.sqlite"
    if not path.exists():
        raise FileNotFoundError("Run 'python -m ai_router prepare' first")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


PLACES = {"city", "town", "village", "hamlet", "suburb"}


def _ambiguous(rows):
    return any(
        max(r[i] for r in rows) - min(r[i] for r in rows) > span
        for i, span in enumerate((0.015, 0.01))
    )


def _places(db):
    rows = db.execute("""SELECT label,tags,(x+east)/2,(y+north)/2 FROM features
                         WHERE label<>'' AND tags LIKE '%"place"%'""")
    groups = defaultdict(list)
    for label, tags, x, y in rows:
        if json.loads(tags).get("place") in PLACES:
            groups[label.casefold()].append((x, y, label))
    return [rows[0][2] for _, rows in sorted(groups.items()) if not _ambiguous(rows)]


def place_names(folder):
    """Suggest only local places, without sending search terms to a service."""
    with closing(connect(folder)) as db:
        return _places(db)


@lru_cache(maxsize=1)
def county_boundary():
    """Footprint of the bundled Geofabrik extract, including its buffer."""
    from shapely.geometry import Polygon

    return Polygon(json.loads(Path(__file__).with_name("oxfordshire.json").read_text()))


def uk_location(root, db, value):
    """A postcode may be looked up remotely. Free text stays on this computer."""
    try:
        lon, lat = locate(db, value)
    except ValueError as err:
        if not str(err).startswith("No local match"):
            raise
        point = resolve(root, value)
        if point:
            return point
        found = []
        for path in Path(root).glob("regions/*/county.sqlite"):
            try:
                with closing(connect(path.parent)) as cached:
                    found.extend(
                        cached.execute(
                            "SELECT (x+east)/2,(y+north)/2 FROM features WHERE label=? COLLATE NOCASE",
                            (value.strip(),),
                        ).fetchall()
                    )
            except (sqlite3.Error, OSError):
                continue
        if not found:
            raise ValueError(
                f"{err} For a new area, enter a full UK postcode or coordinates."
            ) from None
        if _ambiguous(found):
            raise ValueError(
                "Several cached places match. Enter a UK postcode."
            ) from None
        lon, lat = found[0]
    if not (-9 <= lon <= 2 and 49 <= lat <= 61):
        raise ValueError("Enter coordinates within the UK.")
    return lon, lat


def locate(db, value):
    """Return lon,lat. Public coordinate inputs are lat,lon."""
    if isinstance(value, str) and "," in value:
        try:
            value = tuple(map(float, value.split(",")))
        except ValueError:
            pass
    if isinstance(value, str):
        code = postcode_key(value)
        rows = (
            db.execute(
                """SELECT (x+east)/2,(y+north)/2,tags FROM features
                            WHERE label=? COLLATE NOCASE OR postcode=?""",
                (value.strip(), code or value.upper().replace(" ", "")),
            ).fetchall()
            if value.strip()
            else []
        )
        places = [r for r in rows if json.loads(r[2]).get("place") in PLACES]
        rows = places or rows
        if not rows:
            if code:
                # A full postcode can use the disk cache without a county-wide
                # scan for similarly spelled place names.
                raise ValueError(
                    f"No local match for {value!r}. Use latitude,longitude."
                )
            choices = {name.casefold(): name for name in _places(db)}
            close = get_close_matches(
                value.strip().casefold(), choices, n=3, cutoff=0.68
            )
            hint = (
                "Try " + ", ".join(choices[n] for n in close) + "."
                if close
                else "Use latitude,longitude."
            )
            raise ValueError(f"No local match for {value!r}. {hint}")
        if _ambiguous(rows):
            raise ValueError(f"Ambiguous location {value!r}. Use latitude,longitude.")
        return tuple(sum(r[i] for r in rows) / len(rows) for i in (0, 1))
    if len(value) != 2:
        raise ValueError("Enter coordinates as latitude,longitude.")
    lat, lon = value
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Invalid latitude,longitude")
    return lon, lat
