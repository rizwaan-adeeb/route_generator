"""Compare displayed route diversity and trade-offs on cached maps."""

from dataclasses import replace
from itertools import combinations
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

from ai_router import Planner, Request


def main():
    coastal = Request(
        "LL53 6NE",
        km=8,
        limit=40,
        max_ascent=300,
        prefer=("coast", "beach", "offroad", "coastal_viewpoint"),
        avoid=("tidal",),
    )
    with patch("requests.get", side_effect=AssertionError):
        for name, q in [
            ("coast", coastal),
            (
                "coastal out-and-back",
                replace(coastal, kind="out-and-back", km=7, max_road_m=500),
            ),
            (
                "point-to-point",
                Request("Watlington", kind="point-to-point", end="Pyrton", limit=40),
            ),
            (
                "parking",
                Request(
                    "Watlington",
                    km=8,
                    limit=40,
                    parking=True,
                    radius_km=1.2,
                    max_ascent=300,
                ),
            ),
            (
                "timed",
                Request(
                    "Christmas Common", total_minutes=100, break_minutes=20, limit=40
                ),
            ),
        ]:
            p = Planner()
            times = []
            for _ in range(3):
                t = perf_counter()
                result = p.plan(q)
                times.append(perf_counter() - t)
            graph = result.area.G
            similarities = [
                sum(graph.edges[e]["length"] for e in a.edges & b.edges)
                / sum(graph.edges[e]["length"] for e in a.edges | b.edges)
                for a, b in combinations(result.walks, 2)
            ]
            overlap = (
                f"{mean(similarities):.0%}/{max(similarities):.0%}"
                if similarities
                else "n/a"
            )
            print(
                f"{name} | {median(times):.3f} s | mean/max overlap {overlap}",
                flush=True,
            )
            for w in result.walks:
                print(
                    f"  {getattr(w, 'role', '')} {w.summary()} | {w.road_km:.2f} km road | "
                    f"{w.longest_road_m:.0f} m longest road | {w.landscape.get('coast', 0):.0%} coast",
                    flush=True,
                )


if __name__ == "__main__":
    main()
