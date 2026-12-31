import collections
import os
import tempfile
import time
from functools import wraps
from unittest.mock import patch

import networkx as nx
from pyproj import Geod

import ai_router.planner as m
from ai_router import Planner, Request

geo = Geod(ellps="WGS84")


def main():
    def wrap(obj, n):
        f = getattr(obj, n)

        @wraps(f)
        def timed(*a, **k):
            t = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                times[n] += time.perf_counter() - t

        setattr(obj, n, timed)

    for n in ["locate", "generate", "analyse", "diverse"]:
        wrap(m, n)
    for n in ["__init__", "surroundings", "coastal_nodes"]:
        wrap(m.Area, n)
    p = Planner()
    prefs = ("offroad", "water", "coast", "beach", "coastal_viewpoint", "viewpoint")
    cases = [
        (
            "base",
            Request(
                os.getenv("WALK_EDIT", "LL53 6NE"),
                km=8,
                max_ascent=300,
                prefer=("offroad", "water", "viewpoint"),
            ),
        ),
        (
            "coast",
            Request(
                os.getenv("WALK_EDIT", "LL53 6NE"), km=8, max_ascent=300, prefer=prefs
            ),
        ),
        (
            "park",
            Request("Watlington", km=8, parking=True, radius_km=1.2, max_ascent=300),
        ),
        ("open", Request("Watlington", kind="point-to-point", end="Pyrton")),
        (
            "back",
            Request(
                "LL53 6NE",
                kind="out-and-back",
                km=7,
                max_road_m=500,
                prefer=prefs,
                avoid=("tidal",),
            ),
        ),
        (
            "time",
            Request(
                "Christmas Common",
                kind="out-and-back",
                total_minutes=90,
                break_minutes=20,
                require={"viewpoint": 1},
            ),
        ),
    ]
    with patch("requests.get", side_effect=AssertionError):
        for i in range(2):
            for label, q in cases:
                times = collections.Counter()
                t = time.perf_counter()
                q.limit = 40
                r = p.plan(q)
                sec = time.perf_counter() - t
                G = r.area.G
                out = []
                for w in r.walks:
                    x, y = zip(*[(G.nodes[n]["x"], G.nodes[n]["y"]) for n in w.path])
                    err = abs(geo.line_length(x, y) - 1000 * w.km)
                    out.append(
                        (
                            round(w.km, 3),
                            round(err, 2),
                            round(w.road_km, 2),
                            round(w.repeat, 2),
                        )
                    )
                t = time.perf_counter()
                if r.walks:
                    with tempfile.TemporaryDirectory() as folder:
                        r.export(folder)
                render = time.perf_counter() - t
                print(
                    i,
                    label,
                    len(G),
                    r.searched,
                    r.rejections,
                    round(sec, 3),
                    {k: round(v, 3) for k, v in times.items()},
                    "render",
                    round(render, 3),
                    out,
                    flush=True,
                )
                if label == "open" and out:
                    print(
                        "shortest",
                        nx.shortest_path_length(
                            G, w.path[0], w.path[-1], weight="length"
                        ),
                    )
                del G, r


if __name__ == "__main__":
    main()
