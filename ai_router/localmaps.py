"""Fetch only the walking features in a padded UK search square, on demand."""

import json
import math
import re
import sqlite3
import xml.etree.ElementTree as ET
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import requests

from .data import KEEP, KEYS, NODE_ACCESS, connect, has_tidal_tags
from .graph import unproject

OVERPASS = "https://overpass-api.de/api/interpreter"
MEGALITH_INDEX_VERSION = 2
MAX_BYTES = 96 * 1024**2


def _query(x, y, half):
    corners = [unproject(x + i * half, y + j * half) for i in (-1, 1) for j in (-1, 1)]
    lons, lats = zip(*corners)
    box = ",".join(f"{v:.6f}" for v in (min(lats), min(lons), max(lats), max(lons)))
    keys = KEYS - {"addr:postcode"}
    # Fetch restrictions even on path nodes with no other relevant tags.
    return (
        "[out:xml][timeout:90];("
        f'node[~"^({"|".join(sorted(keys | NODE_ACCESS))})$"~"."]({box});'
        f'way[~"^({"|".join(sorted(keys))})$"~"."]({box});'
        ");out geom;"
    )


def _download(query, stream):
    with requests.get(
        OVERPASS,
        params={"data": query},
        headers={
            "User-Agent": "AI_router/0.2 walking planner (https://github.com/rizwaan-adeeb/AI_router)"
        },
        timeout=(10, 115),
        stream=True,
    ) as response:
        response.raise_for_status()
        for chunk in response.iter_content(65536):
            if stream.tell() + len(chunk) > MAX_BYTES:
                raise ValueError(
                    "This map is too large. Try a shorter walk or a smaller parking radius."
                )
            stream.write(chunk)


def _index(stream, path):
    """Read Overpass out geom, retaining shared node IDs for paths and facilities."""
    stream.seek(0)
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            PRAGMA user_version = 2;
            CREATE TABLE metadata(stamp);
            CREATE TABLE features(id INTEGER, x REAL, y REAL, east REAL, north REAL,
                                  label TEXT, postcode TEXT, tags TEXT, coords TEXT);
        """)
        events = ET.iterparse(stream, events=("start", "end"))
        _, root = next(events)
        if root.tag != "osm":
            raise ValueError(
                "Map service returned an invalid response. Try again later."
            )
        stamp = None
        has_paths = False
        for event, obj in events:
            if event != "end":
                continue
            if obj.tag == "remark":
                raise ValueError(
                    "Incomplete map download. Try a smaller area or try again later."
                )
            if obj.tag == "meta":
                stamp = obj.get("osm_base")
            if obj.tag not in ("node", "way"):
                continue
            node = obj.tag == "node"
            ident = int(obj.attrib["id"])
            tags = {
                t.attrib["k"]: t.attrib["v"]
                for t in obj.findall("tag")
                if t.get("k") in KEEP
            }
            if node:
                coords = [(ident, float(obj.attrib["lon"]), float(obj.attrib["lat"]))]
            else:
                coords = [
                    (
                        int(n.attrib["ref"]),
                        float(n.attrib["lon"]),
                        float(n.attrib["lat"]),
                    )
                    for n in obj.findall("nd")
                ]
                if len(coords) < 2:
                    raise ValueError("Incomplete map geometry. Please retry.")
                has_paths |= "highway" in tags
            xs, ys = zip(*[(x, y) for _, x, y in coords])
            db.execute(
                "INSERT INTO features VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    ident if node else -ident,
                    min(xs),
                    min(ys),
                    max(xs),
                    max(ys),
                    tags.get("name", ""),
                    tags.get("addr:postcode", "").upper().replace(" ", ""),
                    json.dumps(tags),
                    json.dumps(coords),
                ),
            )
            root.clear()
        if not stamp or not has_paths:
            raise ValueError(
                "No usable walking map was returned. Check the location or try again later."
            )
        db.execute("INSERT INTO metadata VALUES (?)", (stamp,))
        db.commit()


def has_megalith_tags(db):
    return db.execute("PRAGMA user_version").fetchone()[0] >= MEGALITH_INDEX_VERSION


def map_folder(
    root,
    centre,
    radius,
    on_download=None,
    *,
    refresh_tides=False,
    refresh_megaliths=False,
):
    """Prefer a tide-aware index. Legacy maps remain usable if refresh fails."""
    regions = Path(root) / "regions"
    cx, cy = centre
    if not 0 < radius <= 30000 or not all(map(math.isfinite, centre)):
        raise ValueError("Invalid local map search area.")
    cached = []
    for path in regions.glob("*/county.sqlite"):
        if not re.fullmatch(r"-?\d+_-?\d+_\d+", path.parent.name):
            continue
        x, y, half = map(int, path.parent.name.split("_"))
        if max(abs(x - cx), abs(y - cy)) + radius <= half:
            cached.append((half, path.parent))
    legacy = None
    legacy_has_tides = False
    for _, folder in sorted(cached):
        try:
            with closing(connect(folder)) as db:
                if (
                    db.execute("SELECT stamp FROM metadata").fetchone()
                    and db.execute(
                        "SELECT id,coords,tags FROM features LIMIT 1"
                    ).fetchone()
                ):
                    tides = has_tidal_tags(db)
                    if tides and (not refresh_megaliths or has_megalith_tags(db)):
                        return folder
                    if legacy is None or (tides and not legacy_has_tides):
                        legacy = folder
                        legacy_has_tides = tides
        except (OSError, sqlite3.Error):
            # Never depend on a damaged file when another region is available.
            continue

    if legacy and not (refresh_tides or refresh_megaliths):
        return legacy
    if on_download:
        on_download()
    try:
        return _fetch_region(regions, centre, radius)
    except (ValueError, OSError, sqlite3.Error):
        if legacy:
            return legacy
        raise


def _fetch_region(regions, centre, radius):
    # Rounded centres avoid sending an exact address. Keep at least 500 m
    # of extra coverage, and grow larger searches in 2 km increments.
    x, y = (round(c / 1000) * 1000 for c in centre)
    half = math.ceil((radius + 1000) / 2000) * 2000
    folder = regions / f"{x}_{y}_{half}"
    regions.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=regions) as tmp, TemporaryFile(dir=tmp) as stream:
            _download(_query(x, y, half), stream)
            path = Path(tmp) / "staging.sqlite"
            _index(stream, path)
            folder.mkdir(exist_ok=True)
            path.replace(folder / "county.sqlite")
    except requests.RequestException as exc:
        raise ValueError(
            "Couldn’t download this map. Check your connection or try again later. Previously downloaded areas still work offline."
        ) from exc
    except (ET.ParseError, KeyError, StopIteration) as exc:
        raise ValueError("Incomplete map download. Try again later.") from exc
    return folder
