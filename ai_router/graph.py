"""Build a bounded pedestrian graph. All distances use British National Grid metres."""

import json
import math
from dataclasses import dataclass
from itertools import pairwise

import networkx as nx
import numpy as np
import shapely as sh
from pyproj import Transformer
from scipy.spatial import cKDTree

project = Transformer.from_crs(4326, 27700, always_xy=True).transform
unproject = Transformer.from_crs(27700, 4326, always_xy=True).transform
MAX_NODES = 150_000
PATHS = {"path", "footway", "bridleway", "pedestrian", "steps", "track", "corridor"}
ROADS = {
    "trunk",
    "trunk_link",
    "residential",
    "living_street",
    "unclassified",
    "service",
    "tertiary",
    "tertiary_link",
    "secondary",
    "primary",
    "secondary_link",
    "primary_link",
    "road",
}
PAVED = {
    "paved",
    "asphalt",
    "paving_stones",
    "concrete",
    "concrete:plates",
    "sett",
    "cobblestone",
    "metal",
    "wood",
}
SOFT = {"mud", "ground", "earth", "dirt", "grass", "sand", "soil"}
BARRIERS = {
    "wall",
    "fence",
    "hedge",
    "block",
    "retaining_wall",
    "ditch",
    "chain",
    "yes",
    "jersey_barrier",
}
STILES = {"stile", "kissing_gate", "turnstile"}
AMENITIES = {
    "parking",
    "bench",
    "drinking_water",
    "toilets",
    "cafe",
    "pub",
    "restaurant",
    "shelter",
    "fast_food",
}
POIS = AMENITIES | {
    "viewpoint",
    "picnic_site",
    "historic",
    "megalith",
    "waterfall",
    "attraction",
    "station",
    "bus_stop",
    "shop",
}
ALLOWED = {"yes", "designated", "permissive", "official"}
DENY = {
    "no",
    "private",
    "customers",
    "permit",
    "destination",
    "agricultural",
    "forestry",
    "use_sidepath",
    "delivery",
}


def blocked(t):
    foot = t.get("foot")
    return (
        foot in DENY
        or (foot not in ALLOWED and t.get("access") in DENY)
        or t.get("locked") == "yes"
        or t.get("foot:conditional")
        or t.get("access:conditional")
        or t.get("crossing") == "no"
        or t.get("ford") not in (None, "no")
        or t.get("highway") == "ford"
        or (
            BARRIERS.intersection(t.get("barrier", "").split(";"))
            and foot not in ALLOWED
        )
    )


def walkable(t):
    h = t.get("highway")
    if (
        blocked(t)
        or t.get("area") == "yes"
        or t.get("oneway:foot", "no") not in ("no", "0", "false")
    ):
        return False
    if h in ("cycleway", "trunk", "trunk_link"):
        return t.get("foot") in ALLOWED
    if (
        h in ("primary", "secondary", "primary_link", "secondary_link")
        and t.get("foot") not in ALLOWED
    ):
        return t.get("sidewalk") in ("yes", "both", "left", "right")
    return h in PATHS | ROADS


_STONE_TYPES = {
    "menhir": "Standing stone",
    "standing_stone": "Standing stone",
    "standing_stones": "Standing stones",
    "stone_circle": "Stone circle",
    "stone_row": "Stone row",
    "stone_alignment": "Stone alignment",
    "dolmen": "Dolmen",
    "passage_grave": "Passage grave",
    "passage_tomb": "Passage tomb",
    "megalithic_tomb": "Megalithic tomb",
    "cromlech": "Cromlech",
}
_STONE_KEYS = (
    "megalith_type",
    "megalithic_type",
    "megalith",
    "archaeological_site",
    "site_type",
    "historic",
)


def megalith_name(t):
    """Use explicit classifications only. Names and generic archaeology are ambiguous."""
    label = None
    for key in _STONE_KEYS:
        if key not in t:
            continue
        for raw in t[key].split(";"):
            value = raw.strip().lower().replace(" ", "_").replace("-", "_")
            if key.startswith("megalith") and value in ("long_barrow", "alignment"):
                return "Long barrow" if value == "long_barrow" else "Stone alignment"
            if value in _STONE_TYPES:
                return _STONE_TYPES[value]
            if value in ("megalith", "megalithic", "megaliths") or (
                key == "megalith" and value == "yes"
            ):
                label = "Megalith"
    return label


def category(t):
    if megalith_name(t):
        return "megalith"
    if t.get("amenity") in AMENITIES:
        return t["amenity"]
    if t.get("tourism") in ("viewpoint", "picnic_site", "attraction"):
        return t["tourism"]
    if t.get("historic"):
        return "historic"
    if t.get("waterway") == "waterfall":
        return "waterfall"
    if t.get("railway") in ("station", "halt"):
        return "station"
    if t.get("highway") == "bus_stop":
        return "bus_stop"
    if t.get("shop") in ("convenience", "supermarket", "bakery"):
        return "shop"


@dataclass
class Stop:
    kind: str
    name: str
    xy: tuple
    node: int
    offset: float
    linked: bool
    tags: dict
    coastal: bool = False


DISTANCES = {"coast": 250, "beach": 50, "water": 50}


def terrain_kind(t):
    if t.get("natural") == "coastline":
        return "coast"
    if t.get("natural") == "beach":
        return "beach"
    if t.get("landuse") == "forest" or t.get("natural") == "wood":
        return "woodland"
    if t.get("natural") == "water" or t.get("waterway") in (
        "canal",
        "river",
        "stream",
        "riverbank",
    ):
        return "water"
    if t.get("landuse") in (
        "farmland",
        "farmyard",
        "meadow",
        "orchard",
        "pasture",
    ) or t.get("natural") in ("heath", "grassland"):
        return "countryside"
    if t.get("landuse") in ("residential", "commercial", "retail", "industrial"):
        return "urban"


class Area:
    def __init__(self, db, centre, radius, avoid=()):
        self.centre = centre
        self.radius = radius
        self.stamp = db.execute("SELECT stamp FROM metadata").fetchone()[0]
        x, y = centre
        corners = [
            unproject(x + i * radius, y + j * radius) for i in (-1, 1) for j in (-1, 1)
        ]
        west, south = np.min(corners, axis=0)
        east, north = np.max(corners, axis=0)
        # The one-column x index causes random reads across half the county.
        # A sequential scan plus a small, stable local sort is cheaper.
        rows = db.execute(
            "SELECT id,tags,coords FROM features NOT INDEXED WHERE x<=? AND east>=? AND y<=? AND north>=? ORDER BY x,rowid",
            tuple(map(float, (east, west, north, south))),
        )
        self.G = G = nx.Graph()
        self.land = {
            name: []
            for name in ("woodland", "water", "urban", "countryside", "coast", "beach")
        }
        self._accessible_beaches = []
        tidal_nodes = set()
        tidal_edges = set()
        blocked_edges = set()
        terrain_tags = []
        self.labels = []
        pending = []
        banned = set()
        self.barriers = {}
        for ident, raw, coords in rows:
            t = json.loads(raw)
            tidal = t.get("tidal") in ("yes", "true", "1")
            if ident > 0:
                if tidal:
                    tidal_nodes.add(ident)
                if blocked(t) or (
                    "stiles" in avoid
                    and STILES.intersection(t.get("barrier", "").split(";"))
                ):
                    banned.add(ident)
                if t.get("barrier"):
                    self.barriers[ident] = t["barrier"]
            h = t.get("highway")
            poi = category(t)
            land = terrain_kind(t)
            walk = ident < 0 and walkable(t)
            place = t.get("place") in (
                "hamlet",
                "town",
                "village",
                "suburb",
                "city",
                "locality",
            )
            sac = t.get("sac_scale")
            informal = t.get("informal") in ("yes", "true", "1")
            restricted_way = ident < 0 and h and blocked(t)
            tagged_way = (
                ident < 0 and h and (tidal or sac or informal or restricted_way)
            )
            if not (walk or land or poi or place or tagged_way):
                continue
            points = json.loads(coords)
            ids, lons, lats = zip(*points)
            # A filtered way may overlap another walkable way exactly.
            if tagged_way:
                if restricted_way:
                    blocked_edges.update(pairwise(ids))
                if tidal:
                    tidal_edges.update(pairwise(ids))
                if sac or informal:
                    terrain_tags.append((ids, sac, informal))
            px, py = project(lons, lats)
            xy = list(zip(px, py))
            if place and t.get("name"):
                self.labels.append((t["name"], xy[0]))
            if land and len(xy) >= 2:
                shape = (
                    sh.Polygon(xy)
                    if land != "coast" and len(xy) > 3 and ids[0] == ids[-1]
                    else sh.LineString(xy)
                )
                if shape.is_valid and (shape.area or land in DISTANCES):
                    self.land[land].append(shape)
                    if land == "beach" and not blocked(t):
                        self._accessible_beaches.append(shape)
            if (
                poi
                and not blocked(t)
                and (poi != "parking" or t.get("access") not in DENY)
            ):
                pending.append((poi, t, ids, xy))
            if not walk:
                continue
            surface = t.get("surface", "unknown")
            if (
                ("steps" in avoid and h == "steps")
                or ("roads" in avoid and h in ROADS)
                or ("soft" in avoid and surface in SOFT)
                or ("unpaved" in avoid and surface not in PAVED)
                or ("dogs_restricted" in avoid and t.get("dog") in ("no", "private"))
            ):
                continue
            for i, (u, v) in enumerate(pairwise(ids)):
                a, b = xy[i : i + 2]
                length = math.dist(a, b)
                if (
                    not length
                    or max(abs(a[0] - x), abs(a[1] - y), abs(b[0] - x), abs(b[1] - y))
                    > radius
                ):
                    continue
                for j in (i, i + 1):
                    if ids[j] not in G:
                        if len(G) >= MAX_NODES:
                            raise ValueError(
                                "This area contains too many paths. Try a shorter walk, closer endpoints or a smaller parking radius."
                            )
                        G.add_node(ids[j], x=lons[j], y=lats[j], xy=xy[j])
                if G.has_edge(u, v) and G[u][v]["highway"] in PATHS:
                    continue
                G.add_edge(
                    u,
                    v,
                    length=length,
                    tidal=False,
                    highway=h,
                    surface=surface,
                    name=t.get("name", ""),
                    way=-ident,
                    bridge=t.get("bridge", "no") != "no",
                    tunnel=t.get("tunnel", "no") != "no",
                )
        # A tidal node may arrive after its ways. Keep warnings when parallel
        # OSM ways share a segment and the graph selects only one of them.
        tidal_edges.update(G.edges(tidal_nodes))
        if "tidal" in avoid:
            G.remove_edges_from(tidal_edges)
        else:
            for edge in tidal_edges:
                if G.has_edge(*edge):
                    G.edges[edge]["tidal"] = True
        G.remove_edges_from(blocked_edges)
        G.remove_nodes_from(banned)
        G.remove_nodes_from(list(nx.isolates(G)))
        if not G:
            raise ValueError(
                "No usable paths in the local map. Check coverage or filters."
            )
        # A single graph edge can represent several overlapping OSM ways.
        # Retain every reported difficulty, regardless of insertion order.
        for ids, sac, informal in terrain_tags:
            for u, v in pairwise(ids):
                if not G.has_edge(u, v):
                    continue
                edge = G[u][v]
                if sac:
                    edge["sac_scale"] = ";".join(
                        filter(None, (edge.get("sac_scale"), sac))
                    )
                if informal:
                    edge["informal"] = "yes"
        self.nodes = list(G)
        self.tree = cKDTree([G.nodes[n]["xy"] for n in self.nodes])
        self.stops = []
        coast = sh.STRtree(self.land["coast"])
        for kind, t, ids, xy in pending:
            # Only shared nodes or paths inside a mapped area count as verified graph connections.
            linked = [n for n in ids if n in G]
            centre = xy[0]
            if len(ids) > 3 and ids[0] == ids[-1]:
                poly = sh.Polygon(xy)
                if not poly.is_valid:
                    continue
                centre = tuple(poly.representative_point().coords[0])
                # A path inside a monument boundary need not reach the stones.
                if not linked and kind != "megalith":
                    radius_m = max(math.dist(centre, p) for p in xy)
                    linked = [
                        self.nodes[i]
                        for i in self.tree.query_ball_point(centre, radius_m)
                        if poly.covers(sh.Point(self.tree.data[i]))
                        and any(
                            not e["bridge"] and not e["tunnel"]
                            for e in G[self.nodes[i]].values()
                        )
                    ]
            if linked:
                n = min(linked, key=lambda n: math.dist(centre, G.nodes[n]["xy"]))
                offset = 0.0
            else:
                offset, i = self.tree.query(centre)
                n = self.nodes[i]
            if offset <= 80:
                self.stops.append(
                    Stop(
                        kind,
                        t.get("name")
                        or (
                            megalith_name(t)
                            if kind == "megalith"
                            else kind.replace("_", " ").title()
                        ),
                        centre,
                        n,
                        offset,
                        bool(linked),
                        t,
                        coastal=kind == "viewpoint"
                        and bool(
                            coast.query(
                                sh.Point(centre),
                                predicate="dwithin",
                                distance=DISTANCES["coast"],
                            ).size
                        ),
                    )
                )

    def snap(self, xy, threshold=100):
        dist, i = self.tree.query(xy)
        if dist > threshold:
            raise ValueError(
                f"Nearest path node is {dist:.0f} m away (limit {threshold} m)."
            )
        return self.nodes[i], float(dist)

    def coastal_nodes(self, prefer):
        """Seed the route search without requiring a coastal detour."""
        nodes = set()
        if "beach" in prefer and self._accessible_beaches:
            edges = list(self.G.edges)
            self._mark_beach_contacts(edges)
            nodes.update(
                n for edge in edges if self.G.edges[edge]["beach_contact"] for n in edge
            )
        if "coast" in prefer and self.land["coast"]:
            # One anchor per grid cell keeps dense promenades from dominating.
            size = max(250, self.radius / 6)
            hits, _ = sh.STRtree(self.land["coast"]).query(
                sh.points(self.tree.data),
                predicate="dwithin",
                distance=DISTANCES["coast"],
            )
            cells = np.floor(self.tree.data[hits] / size)
            _, indices = np.unique(cells, axis=0, return_index=True)
            nodes.update(self.nodes[i] for i in hits[indices])
        return nodes

    def _mark_beach_contacts(self, edges):
        contacts = set()
        if edges and self._accessible_beaches:
            segments = sh.linestrings(
                [[self.G.nodes[n]["xy"] for n in edge] for edge in edges]
            )
            contacts.update(
                sh.STRtree(self._accessible_beaches).query(
                    segments, predicate="intersects"
                )[0]
            )
        for i, edge in enumerate(edges):
            e = self.G.edges[edge]
            e["beach_contact"] = i in contacts and not (e["bridge"] or e["tunnel"])

    def surroundings(self, paths):
        # Sample only the edges used by candidates. Split long segments into <=25 m pieces.
        edges = list({tuple(sorted(edge)) for p in paths for edge in pairwise(p)})
        if not edges:
            return
        self._mark_beach_contacts(
            [edge for edge in edges if "beach_contact" not in self.G.edges[edge]]
        )
        samples = []
        counts = []
        for u, v in edges:
            a, b = self.G.nodes[u]["xy"], self.G.nodes[v]["xy"]
            k = math.ceil(self.G[u][v]["length"] / 25)
            counts.append(k)
            samples.extend(
                (
                    a[0] + (b[0] - a[0]) * (j + 0.5) / k,
                    a[1] + (b[1] - a[1]) * (j + 0.5) / k,
                )
                for j in range(k)
            )
        points = sh.points(samples)
        for name, shapes in self.land.items():
            hit = np.zeros(len(samples))
            if shapes:
                i, _ = sh.STRtree(shapes).query(
                    points, predicate="dwithin", distance=DISTANCES.get(name, 10)
                )
                hit[i] = 1
            fractions = np.add.reduceat(hit, np.cumsum([0] + counts[:-1])) / counts
            for edge, f in zip(edges, fractions):
                self.G.edges[edge][name] = float(f)
