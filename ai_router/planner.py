"""Filter, score and diversify walks generated on a local path network."""

from collections import Counter
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import pairwise
from math import ceil, dist, inf, isfinite
from pathlib import Path
from threading import Lock

from .data import connect, county_boundary, ensure_access_index, has_tidal_tags
from .data import uk_location as locate
from .elevation import Terrain, profile
from .graph import PATHS, PAVED, POIS, Area, project, unproject
from .routing import generate, is_road, overlap

COASTAL = {"coast", "beach", "coastal_viewpoint"}
SETTINGS = {
    "woodland",
    "water",
    *COASTAL,
    "urban",
    "countryside",
    "paved",
    "offroad",
    "hills",
    "flat",
    "firm",
}
AVOIDS = {"tidal", "roads", "stiles", "steps", "soft", "unpaved", "dogs_restricted"}


@dataclass
class Request:
    start: str | tuple
    kind: str = "circular"
    km: float | None = None
    end: str | tuple | None = None
    tolerance_km: float = 1
    parking: bool = False
    free_parking: bool = False
    radius_km: float = 2.5
    max_ascent: float | None = None
    max_grade: float | None = None
    max_minutes: float | None = None
    max_repeat: float = 0.2
    difficulty: str | None = None
    require: dict = field(default_factory=dict)
    prefer: tuple = ("woodland", "offroad", "viewpoint")
    avoid: tuple = ()
    limit: int = 80
    seed: int = 0
    max_road_m: float | None = None
    total_minutes: int | None = None
    speed_kmh: int = 5
    break_minutes: int = 0

    def validate(self):
        if self.kind not in ("circular", "out-and-back", "point-to-point"):
            raise ValueError("Unknown walk type")
        if (self.kind == "point-to-point") != (self.end is not None):
            raise ValueError("Supply a destination for point-to-point only.")
        if self.total_minutes is not None:
            if self.km is not None or self.max_minutes is not None:
                raise ValueError(
                    "Choose either a time budget or a distance and walking time limit."
                )
            if (
                type(self.total_minutes) is not int
                or not 15 <= self.total_minutes <= 480
            ):
                raise ValueError("Allow 15 to 480 whole minutes for your walk.")
            if type(self.speed_kmh) is not int or self.speed_kmh not in (3, 4, 5, 6):
                raise ValueError("Choose a walking speed of 3, 4, 5 or 6 km/h.")
            if type(self.break_minutes) is not int or self.break_minutes not in (
                0,
                10,
                20,
                30,
                45,
                60,
            ):
                raise ValueError("Choose a break of 0, 10, 20, 30, 45 or 60 minutes.")
            if self.total_minutes - self.break_minutes < 10:
                raise ValueError(
                    "Allow at least 10 minutes of walking after your break."
                )
        elif self.speed_kmh != 5 or self.break_minutes != 0:
            raise ValueError("Set total minutes to choose a pace or reserve a break.")
        elif self.km is None and self.end is None:
            raise ValueError("Returning walks need a distance or a time budget.")
        for name in (
            "km",
            "max_ascent",
            "max_grade",
            "max_minutes",
            "max_road_m",
            "tolerance_km",
            "radius_km",
            "max_repeat",
        ):
            x = getattr(self, name)
            if x is not None and (
                not isfinite(x) or x < 0 or (name == "km" and x == 0)
            ):
                raise ValueError(f"Invalid {name}")
        if (
            not isinstance(self.limit, int)
            or not 1 <= self.limit <= 500
            or self.max_repeat > 0.5
        ):
            raise ValueError(
                "Use a candidate limit of 1–500 and repeat fraction of 0–0.5"
            )
        if self.difficulty not in (None, "easy", "moderate", "hard"):
            raise ValueError("Invalid difficulty")
        for options, allowed in [
            (self.require, POIS - {"parking"}),
            (self.prefer, POIS | SETTINGS),
            (self.avoid, AVOIDS),
        ]:
            if set(options) - allowed:
                raise ValueError(f"Unknown options: {set(options) - allowed}")
        if any(not isinstance(n, int) or n < 1 for n in self.require.values()):
            raise ValueError("Required stop counts must be positive integers.")


@dataclass
class Walk:
    path: list
    km: float
    ascent: float | None
    descent: float | None
    grade: float | None
    minutes: float | None
    difficulty: str
    repeat: float
    landscape: dict
    surfaces: dict
    stops: list
    parking: object
    profile: tuple
    score: float
    reasons: list
    warnings: list
    edges: set
    road_km: float = 0.0
    longest_road_m: float = 0.0
    coastal_notes: tuple = ()
    effort: str = "unknown"
    technical: str = "unknown"
    role: str = ""

    def summary(self):
        physical = (
            f"{self.ascent:.0f} m up · {self.minutes:.0f} min"
            if self.ascent is not None
            else "elevation and time unknown"
        )
        return f"{self.km:.2f} km · {physical} · {self.difficulty} · {self.score:.0%} match"


@dataclass
class Result:
    request: Request
    area: Area
    walks: list
    searched: int
    offsets: list
    requested: list
    rejections: dict = field(default_factory=dict)
    alternatives: dict = field(default_factory=dict)

    def export(self, folder):
        from .render import export

        if not self.walks:
            raise ValueError("No match found within the search limit.")
        return export(self, Path(folder))


def _verified_stops(stops):
    """Count a named facility mapped at the same access node only once."""
    seen = set()
    for stop in stops:
        key = (stop.node, stop.kind, stop.name.strip().casefold())
        if stop.linked and stop.offset <= 40 and key not in seen:
            seen.add(key)
            yield stop


def _roads(edges, circular):
    total = longest = run = 0.0
    first = None
    for edge in edges:
        if is_road(edge):
            total += edge["length"]
            run += edge["length"]
            longest = max(longest, run)
        else:
            if first is None:
                first = run
            run = 0.0
    if circular and first is not None:
        longest = max(longest, first + run)
    return total / 1000, longest


_LEVELS = ("easy", "moderate", "hard")
_SAC = {
    "hiking": 0,
    "mountain_hiking": 1,
    "demanding_mountain_hiking": 2,
    "alpine_hiking": 2,
    "demanding_alpine_hiking": 2,
    "difficult_alpine_hiking": 2,
}


def _technical(edges, grade):
    """Estimate terrain difficulty from the steepest ascent or descent and mapped tags."""
    warnings = []
    levels = {
        tag.strip()
        for edge in edges
        if edge.get("sac_scale")
        for tag in edge["sac_scale"].split(";")
    }
    unknown = bool(levels - _SAC.keys())
    if unknown:
        warnings.append("Unrecognised hiking grade. Check terrain before setting out.")
    hardest = next((tag for tag in reversed(_SAC) if tag in levels), None)
    severity = _SAC.get(hardest, 0)
    if severity:
        warnings.append(
            f"The map marks {hardest.replace('_', ' ')} on this route. Check skills and equipment."
        )
    if any(edge.get("informal") == "yes" for edge in edges):
        warnings.append("Includes an informal path. Check access and conditions.")
        severity = max(severity, 1)
    # Classify the displayed estimate so rounding cannot hide a threshold.
    if grade is not None:
        grade = round(grade, 1)
    if grade is not None and grade >= 12:
        warnings.append(
            f"Steep section with an estimated peak gradient of {grade:.1f}% uphill or downhill."
        )
        severity = max(severity, 2 if grade >= 25 else 1)
    return ("unknown" if grade is None or unknown else _LEVELS[severity]), warnings


def analyse(area, path, request, terrain, parking, baseline=None, rejections=None):
    def reject(reason):
        if rejections is not None:
            rejections[reason] = rejections.get(reason, 0) + 1

    G = area.G
    edges = [G[u][v] for u, v in pairwise(path)]
    length = sum(e["length"] for e in edges)
    km = length / 1000
    timed = request.total_minutes is not None
    if (
        not length
        or (request.km and abs(km - request.km) > request.tolerance_km + 1e-9)
        or (timed and km > (12 if request.kind == "point-to-point" else 20) + 1e-9)
    ):
        return reject("distance")
    if (
        baseline
        and not request.require
        and request.max_road_m is None
        and km > 1.5 * baseline
    ):
        return reject("detour")
    repeat = overlap(G, path)
    if request.kind == "circular" and repeat > request.max_repeat:
        return reject("max_repeat")
    road_km, longest_road_m = _roads(edges, request.kind == "circular")
    if request.max_road_m is not None and longest_road_m > request.max_road_m:
        return reject("max_road_m")
    visited = set(path)
    stops = [
        s
        for s in area.stops
        if s.node in visited and s.kind != "parking" and s.offset <= 40
    ]
    verified = Counter(s.kind for s in _verified_stops(stops))
    if any(verified[k] < v for k, v in request.require.items()):
        return reject("require")
    xy = [G.nodes[n]["xy"] for n in path]
    d, z, up, down, grade = profile(xy, terrain)
    if timed:
        movement = request.total_minutes - request.break_minutes
        if up is None:
            return reject("total_minutes")
        minutes = ceil(km * 60 / request.speed_kmh + up / 10 - 1e-9)
        if minutes > movement:
            return reject("total_minutes")
    else:
        minutes = 12 * km + up / 10 if up is not None else None
    effort = (
        "unknown"
        if minutes is None
        else "easy"
        if minutes <= 90 and up <= 150
        else "moderate"
        if minutes <= 210 and up <= 450
        else "hard"
    )
    technical, warnings = _technical(edges, grade)
    difficulty = (
        "unknown"
        if "unknown" in (effort, technical)
        else max(effort, technical, key=_LEVELS.index)
    )
    for observed, key in [
        (up, "max_ascent"),
        (grade, "max_grade"),
        (minutes, "max_minutes"),
    ]:
        cap = getattr(request, key)
        if cap is not None and (observed is None or observed > cap):
            return reject(key)
    if request.difficulty and difficulty != request.difficulty:
        return reject("difficulty")
    surfaces = Counter()
    values = Counter()
    for e in edges:
        w = e["length"] / length
        surfaces[e["surface"]] += w
        for name in area.land:
            values[name] += w * e[name]
        values["paved"] += w * (e["surface"] in PAVED)
        values["firm"] += w * (
            e["surface"] in PAVED | {"compacted", "fine_gravel", "gravel"}
        )
        values["offroad"] += w * (e["highway"] in PATHS)
    if up is not None:
        values["hills"] = min(1, up / (40 * km))
        values["flat"] = 1 - values["hills"]
    if any(s.coastal for s in _verified_stops(stops) if s.kind == "viewpoint"):
        values["coastal_viewpoint"] = 1
    contact = any(e.get("beach_contact") for e in edges)
    if contact:
        values["beach_contact"] = 1
    nearby = {s.kind for s in stops}
    prefs = {
        k: (
            float(contact)
            if k == "beach"
            else values[k]
            if k in SETTINGS
            else 1
            if verified[k] or (k == "parking" and parking)
            else 0.4
            if k in nearby
            else 0
        )
        for k in request.prefer
    }
    score = 0
    weight = 0
    if timed and request.kind != "point-to-point":
        score += 0.5 * minutes / movement
        weight += 0.5
    elif request.km:
        score += 0.35 * max(
            0, 1 - abs(request.km - km) / max(request.tolerance_km, 1e-6)
        )
        weight += 0.35
    elif baseline:
        score += 0.6 * min(1, baseline / km)
        weight += 0.6
    if prefs:
        score += 0.5 * sum(prefs.values()) / len(prefs)
        weight += 0.5
    # A shared coastal preference should survive dilution by other checkboxes.
    coastal = COASTAL.intersection(prefs)
    if coastal:
        # Shoreline distance matters more than touching the beach once.
        factors = {k: 4 if k == "coast" else 1 for k in sorted(coastal)}
        score += (
            0.35 * sum(prefs[k] * v for k, v in factors.items()) / sum(factors.values())
        )
        weight += 0.35
    if request.kind != "out-and-back":
        score += 0.15 * max(0, 1 - 2 * repeat)
        weight += 0.15
    reasons = []
    for k, value in prefs.items():
        if k in ("flat", "hills"):
            if up is not None and not (k == "hills" and "flat" in prefs):
                reasons.append(f"{up / km:.0f} m climb per km")
        elif k == "coastal_viewpoint":
            if value:
                reasons.append("Coastal viewpoint")
        elif k == "beach" and contact:
            reasons.append("Path meets mapped beach · check access")
        elif value > 0.01 and k in SETTINGS:
            label = {
                "offroad": "on paths and tracks",
                "water": "near water",
                "coast": "within 250 m of the coast",
            }.get(k, k)
            share = ">99%" if 0.995 <= value < 1 - 1e-9 else f"{value:.0%}"
            reasons.append(f"{share} {label}")
        elif value > 0 and k in POIS:
            reasons.append(k.replace("_", " ") + (" nearby" if value < 1 else ""))
    coast_notes = []
    tidal = any(e.get("tidal") for e in edges)
    if tidal:
        values["tidal"] = 1
        coast_notes.append(
            "Mapped tidal section. Check local crossing times before setting out."
        )
    if (
        tidal
        or contact
        or values["coast"]
        or values["beach"]
        or values["coastal_viewpoint"]
        or set(request.prefer).intersection(("coast", "beach", "coastal_viewpoint"))
        or "tidal" in request.avoid
    ):
        if not getattr(area, "tidal_data", False):
            coast_notes.append("Older map lacks tidal tags.")
        coast_notes.append(
            "Tidal hazards may be unmapped. Check local tides and your return route. No live tide data."
        )
    if any(
        max(abs(a - b) for a, b in zip(p, area.centre)) > area.radius - 100 for p in xy
    ):
        warnings.append("Approaches local map boundary")
    if getattr(area, "old_megalith_index", False):
        warnings.append("This older map may omit megaliths. Reconnect to refresh it.")
    if up is None:
        warnings.append("No complete terrain coverage")
    if any(e["bridge"] or e["tunnel"] for e in edges):
        warnings.append("Ground height may differ on bridges or in tunnels")
    if any(e["highway"] == "steps" for e in edges):
        warnings.append("Includes steps")
    barriers = {
        part.replace("_", " ")
        for n in visited
        if n in area.barriers
        for part in area.barriers[n].split(";")
    }
    if barriers:
        warnings.append("Mapped barriers: " + ", ".join(sorted(barriers)))
    return Walk(
        path,
        km,
        up,
        down,
        grade,
        minutes,
        difficulty,
        repeat,
        dict(values),
        dict(surfaces),
        stops,
        parking,
        (d, z),
        min(1, score / weight) if weight else 1,
        reasons,
        warnings,
        {tuple(sorted(e)) for e in pairwise(path)},
        road_km,
        longest_road_m,
        tuple(coast_notes),
        effort,
        technical,
    )


def single_changes(area, raw, request, terrain, baselines):
    """Prove each proposed cap using one whole walk, never a mix of routes."""
    keys = {
        "max_road_m": "longest_road_m",
        "max_ascent": "ascent",
        "max_minutes": "minutes",
    }
    caps = {k: getattr(request, k) for k in keys if getattr(request, k) is not None}
    if not caps:
        return {}
    # Preserve whether a road cap was requested (this affects directness).
    # Even an unlimited numeric cap rejects missing terrain measurements.
    probe = replace(request, **dict.fromkeys(caps, inf))
    best = {}
    for path, park in raw:
        walk = analyse(area, path, probe, terrain, park, baselines.get(path[0]))
        if walk is None:
            continue
        missed = [
            (k, getattr(walk, keys[k]))
            for k, cap in caps.items()
            if getattr(walk, keys[k]) > cap
        ]
        if len(missed) == 1:
            key, value = missed[0]
            best[key] = min(best.get(key, inf), ceil(value))
    return best


# Label only reductions large enough to matter against every earlier walk.
_TRADEOFFS = (
    ("road_km", 0.2, "Less road walking"),
    ("ascent", 30, "Less climbing"),
    ("grade", 5, "Lower peak gradient"),
    ("repeat", 0.05, "Less retracing"),
    ("km", 0.5, "Shorter walk"),
)


def _advantages(walk, chosen, prefer):
    share = walk.landscape.get("coast", 0)
    if "coast" in prefer and all(
        share - (prior := other.landscape.get("coast", 0)) >= 0.15 - 1e-9
        and share * walk.km - prior * other.km >= 0.05 - 1e-9
        for other in chosen
    ):
        yield "More coastal walking"
    for metric, minimum, label in _TRADEOFFS:
        value = getattr(walk, metric)
        if value is not None and all(
            (prior := getattr(other, metric)) is not None
            and prior - value >= minimum - 1e-9
            and (
                metric != "repeat" or prior * other.km - value * walk.km >= 0.05 - 1e-9
            )
            for other in chosen
        ):
            yield label


def _similarity(G, left, right):
    """Length-weighted Jaccard on unique, direction-independent segments."""
    shared = sum(G.edges[e]["length"] for e in left.edges & right.edges)
    total = sum(G.edges[e]["length"] for e in left.edges | right.edges)
    return shared / total if total else 1.0


def diverse(G, walks, number, prefer=()):
    """Keep the best match, then reward useful differences without changing scores."""
    ranked = sorted(walks, key=lambda w: (-w.score, w.km))
    if not ranked or number <= 0:
        return []
    chosen = [replace(ranked[0], role="Best match")]
    remaining = [(walk, 0.0) for walk in ranked[1:]]
    while remaining and len(chosen) < number:
        pending = []
        best = None
        used = {w.role for w in chosen}
        for walk, previous in remaining:
            gap = ranked[0].score - walk.score
            if gap > 0.35 + 1e-9:
                break  # Later candidates have an equal or lower match.
            similarity = max(previous, _similarity(G, walk, chosen[-1]))
            if similarity >= 0.8:
                continue
            advantages = list(_advantages(walk, chosen, prefer))
            # A shorter or less repetitive walk alone cannot justify a poor match.
            if gap > 0.20 + 1e-9 and not any(
                label not in ("Less retracing", "Shorter walk") for label in advantages
            ):
                continue
            role = next((label for label in advantages if label not in used), None)
            utility = walk.score - 0.12 * similarity + (0.05 if role else 0)
            if best is None or utility > best[0]:
                best = utility, len(pending), role
            pending.append((walk, similarity))
        if best is None:
            break
        _, index, role = best
        choice, _ = pending.pop(index)
        chosen.append(replace(choice, role=role or "Different route"))
        remaining = pending
    return chosen


# Larger windows can still be planned, without a second in-memory graph.
MAX_CACHED_NODES = 25_000


def _map_version(folder):
    path = Path(folder) / "county.sqlite"
    try:
        # WAL commits can leave the main file unchanged.
        if path.with_name("county.sqlite-wal").exists():
            return None
        stat = path.stat()
    except OSError:
        return None
    return (
        path,
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


class Planner:
    def __init__(self, data="data"):
        self.data = Path(data)
        ensure_access_index(self.data)
        self.terrain = Terrain(data)
        self._cache_lock = Lock()
        self._cached_area = None

    def _area(self, db, version, centre, radius, avoid, indexed):
        # Check the pre-open snapshot before a hit and again after construction.
        # An atomic map replacement must never cache old rows under a new key.
        if version is None:
            return Area(db, centre, radius, avoid)
        key = version, centre, radius, frozenset(avoid), indexed
        with self._cache_lock:
            if version != _map_version(version[0].parent):
                return Area(db, centre, radius, avoid)
            if self._cached_area is None or self._cached_area[0] != key:
                self._cached_area = None
                area = Area(db, centre, radius, avoid)
                if len(area.G) > MAX_CACHED_NODES or version != _map_version(
                    version[0].parent
                ):
                    return area
                self._cached_area = key, area
            template = self._cached_area[1]
        # Edge scenery is mutable and callers can edit returned stops and graphs.
        # Copying the template preserves NetworkX neighbour insertion order.
        return deepcopy(template)

    def plan(self, request, number=3):
        r = request
        r.validate()
        if number < 1:
            raise ValueError("Request at least one walk")
        parking = r.parking or r.free_parking
        timed_return = r.total_minutes is not None and r.end is None
        # The fastest possible walk would require no ascent. Use that upper
        # bound for the search, then evaluate each candidate on its terrain.
        target_km = r.km
        if timed_return:
            target_km = min(20, (r.total_minutes - r.break_minutes) * r.speed_kmh / 60)
        version = _map_version(self.data)
        with closing(connect(self.data)) as db:
            lon, lat = locate(self.data, db, r.start)
            start = project(lon, lat)
            end = project(*locate(self.data, db, r.end)) if r.end is not None else None
            reach = (
                target_km
                if timed_return
                else max(
                    (r.km or 0) + r.tolerance_km, dist(start, end) / 700 if end else 0
                )
            )
            radius = 750 + 1000 * (
                (r.radius_km if parking else 0) + reach * (1 if end else 0.5)
            )
            if radius > 30000:
                raise ValueError(
                    "Search exceeds 30 km local radius. Narrow the search."
                )
            # Coordinate and postcode searches need coverage for the complete
            # search window, including paths across a county boundary.
            from shapely.geometry import Point, Polygon

            window = Polygon(
                [
                    unproject(start[0] + i * radius, start[1] + j * radius)
                    for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1))
                ]
            )
            local = county_boundary().covers(window)
            # Keep previously indexed names and postcodes available offline
            # even where the search radius extends beyond the county.
            if (
                not local
                and county_boundary().covers(Point(lon, lat))
                and isinstance(r.start, str)
                and "," not in r.start
            ):
                from .data import locate as bundled_location

                try:
                    bundled_location(db, r.start)
                    if end:
                        bundled_location(db, r.end)
                    local = not end or county_boundary().covers(Point(*unproject(*end)))
                except ValueError:
                    pass
            indexed = local and has_tidal_tags(db)
            if local and "tidal" in r.avoid and not indexed:
                local = False
            if local:
                area = self._area(db, version, start, radius, r.avoid, indexed)
                area.tidal_data = indexed
        if not local:
            from .localmaps import has_megalith_tags, map_folder

            seek_megaliths = "megalith" in r.prefer or "megalith" in r.require

            folder = map_folder(
                self.data,
                start,
                radius,
                refresh_tides="tidal" in r.avoid,
                refresh_megaliths=seek_megaliths,
            )
            version = _map_version(folder)
            with closing(connect(folder)) as db:
                indexed = has_tidal_tags(db)
                if not indexed and "tidal" in r.avoid:
                    raise ValueError(
                        "This older map lacks tidal tags. Reconnect and retry to update it before excluding mapped tidal sections."
                    )
                area = self._area(db, version, start, radius, r.avoid, indexed)
                area.tidal_data = indexed
                if seek_megaliths and not has_megalith_tags(db):
                    if "megalith" in r.require:
                        raise ValueError(
                            "This cached map needs a refresh to find required megaliths. Reconnect and retry."
                        )
                    area.old_megalith_index = True
        area.downloaded = not local
        area.northern = -8.3 <= lon <= -5.4 and 53.95 <= lat <= 55.35
        terrain = self.terrain
        if area.northern:
            from .ni import NorthernTerrain

            terrain = NorthernTerrain(self.data)
        offsets = []
        if parking:
            options = sorted(
                (
                    s
                    for s in area.stops
                    if s.kind == "parking"
                    and s.linked
                    and (not r.free_parking or s.tags.get("fee") == "no")
                    and dist(start, s.xy) <= r.radius_km * 1000
                ),
                key=lambda s: dist(start, s.xy),
            )
            starts = [(s.node, s) for s in options[:4]]
            if not starts:
                raise ValueError(
                    "No connected parking found within the requested radius."
                )
        else:
            n, offset = area.snap(start)
            offsets.append(offset)
            starts = [(n, None)]
        destination = None
        if end:
            destination, offset = area.snap(end)
            offsets.append(offset)
            starts = [(node, park) for node, park in starts if node != destination]
            if not starts:
                raise ValueError(
                    "Start and finish meet at the same path node. Choose a different finish or a circular walk."
                )
        linked = {}
        for stop in _verified_stops(area.stops):
            if stop.kind in r.require:
                linked.setdefault(stop.node, Counter())[stop.kind] += 1
        via = set(linked)
        if not via:
            via = {
                s.node
                for s in area.stops
                if (
                    s.kind in r.prefer
                    or ("coastal_viewpoint" in r.prefer and s.coastal)
                )
                and s.offset <= 40
            }
        if not linked and {"coast", "beach"}.intersection(r.prefer):
            via.update(area.coastal_nodes(r.prefer))
        raw = []
        baselines = {}
        for n, park in starts:
            paths = generate(
                area.G,
                n,
                r.kind,
                target_km * 1000 if target_km else None,
                end=destination,
                distance_ceiling=timed_return,
                via=via,
                limit=r.limit,
                seed=r.seed,
                tolerance_m=r.tolerance_km * 1000,
                max_repeat=r.max_repeat,
                required=r.require,
                linked=linked,
                offroad=("offroad" in r.prefer or r.max_road_m is not None)
                and "roads" not in r.avoid,
            )
            if paths and end and not r.km:
                baselines[n] = (
                    sum(area.G[u][v]["length"] for u, v in pairwise(paths[0])) / 1000
                )
            raw.extend((path, park) for path in paths)
        area.surroundings([p for p, _ in raw])
        rejections = {}
        walks = [
            w
            for p, park in raw
            if (
                w := analyse(area, p, r, terrain, park, baselines.get(p[0]), rejections)
            )
        ]
        return Result(
            r,
            area,
            diverse(area.G, walks, number, r.prefer),
            len(raw),
            offsets,
            [start] + ([end] if end else []),
            rejections,
            {}
            if walks
            or not rejections.keys() & {"max_ascent", "max_road_m", "max_minutes"}
            else single_changes(area, raw, r, terrain, baselines),
        )
