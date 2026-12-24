"""Filter, score and diversify walks generated on a local path network."""

from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field, replace
from itertools import pairwise
from math import ceil, dist, inf, isfinite
from pathlib import Path

from .data import connect, locate
from .elevation import Terrain, profile
from .graph import PATHS, PAVED, POIS, Area, project
from .routing import generate, is_road, overlap

SETTINGS = {
    "woodland",
    "water",
    "urban",
    "countryside",
    "paved",
    "offroad",
    "hills",
    "flat",
    "firm",
}
AVOIDS = {"roads", "stiles", "steps", "soft", "unpaved", "dogs_restricted"}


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

    def validate(self):
        if self.kind not in ("circular", "out-and-back", "point-to-point"):
            raise ValueError("Unknown walk type")
        if (self.kind == "point-to-point") != (self.end is not None):
            raise ValueError("Supply a destination for point-to-point only.")
        if self.km is None and self.end is None:
            raise ValueError("Returning walks need a target in km.")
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


def analyse(area, path, request, terrain, parking, baseline=None, rejections=None):
    def reject(reason):
        if rejections is not None:
            rejections[reason] = rejections.get(reason, 0) + 1

    G = area.G
    edges = [G[u][v] for u, v in pairwise(path)]
    length = sum(e["length"] for e in edges)
    km = length / 1000
    if not length or (
        request.km and abs(km - request.km) > request.tolerance_km + 1e-9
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
    minutes = 12 * km + up / 10 if up is not None else None
    difficulty = (
        "unknown"
        if minutes is None
        else "easy"
        if minutes <= 90 and up <= 150
        else "moderate"
        if minutes <= 210 and up <= 450
        else "hard"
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
    nearby = {s.kind for s in stops}
    prefs = {
        k: (
            values[k]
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
    if request.km:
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
    if request.kind != "out-and-back":
        score += 0.15 * max(0, 1 - 2 * repeat)
        weight += 0.15
    reasons = []
    for k, value in prefs.items():
        if k in ("flat", "hills"):
            if up is not None and not (k == "hills" and "flat" in prefs):
                reasons.append(f"{up / km:.0f} m climb per km")
        elif value > 0.01 and k in SETTINGS:
            label = {"offroad": "on paths and tracks", "water": "near water"}.get(k, k)
            share = ">99%" if 0.995 <= value < 1 - 1e-9 else f"{value:.0%}"
            reasons.append(f"{share} {label}")
        elif value > 0 and k in POIS:
            reasons.append(k.replace("_", " ") + (" nearby" if value < 1 else ""))
    warnings = []
    if any(
        max(abs(a - b) for a, b in zip(p, area.centre)) > area.radius - 100 for p in xy
    ):
        warnings.append("Approaches local map boundary")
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


def diverse(G, walks, number):
    chosen = []
    for w in sorted(walks, key=lambda w: (-w.score, w.km)):
        # Weighted Jaccard ignores traversal direction and minor detours.
        if any(
            sum(G.edges[e]["length"] for e in a.edges & w.edges)
            >= 0.8 * sum(G.edges[e]["length"] for e in a.edges | w.edges)
            for a in chosen
        ):
            continue
        chosen.append(w)
        if len(chosen) == number:
            break
    return chosen


class Planner:
    def __init__(self, data="data"):
        self.data = Path(data)
        self.terrain = Terrain(data)

    def plan(self, request, number=3):
        r = request
        r.validate()
        if number < 1:
            raise ValueError("Request at least one walk")
        parking = r.parking or r.free_parking
        with closing(connect(self.data)) as db:
            start = project(*locate(db, r.start))
            end = project(*locate(db, r.end)) if r.end is not None else None
            reach = max(
                (r.km or 0) + r.tolerance_km, dist(start, end) / 700 if end else 0
            )
            radius = 750 + 1000 * (
                (r.radius_km if parking else 0) + reach * (1 if end else 0.5)
            )
            if radius > 30000:
                raise ValueError(
                    "Search exceeds 30 km local radius. Narrow the search."
                )
            area = Area(db, start, radius, r.avoid)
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
            via = {s.node for s in area.stops if s.kind in r.prefer and s.offset <= 40}
        raw = []
        baselines = {}
        for n, park in starts:
            paths = generate(
                area.G,
                n,
                r.kind,
                r.km * 1000 if r.km else None,
                end=destination,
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
                w := analyse(
                    area, p, r, self.terrain, park, baselines.get(p[0]), rejections
                )
            )
        ]
        return Result(
            r,
            area,
            diverse(area.G, walks, number),
            len(raw),
            offsets,
            [start] + ([end] if end else []),
            rejections,
            {}
            if walks
            or not rejections.keys() & {"max_ascent", "max_road_m", "max_minutes"}
            else single_changes(area, raw, r, self.terrain, baselines),
        )
