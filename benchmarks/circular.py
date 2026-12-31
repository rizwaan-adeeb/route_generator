"""Compare circular searches over the same cached maps."""

from dataclasses import replace
from statistics import median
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
            ("road cap", replace(coastal, max_road_m=500)),
            ("low repeat", replace(coastal, max_repeat=0.05)),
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
            metrics = [
                (round(w.km, 3), round(100 * w.repeat, 1), round(w.longest_road_m))
                for w in result.walks
            ]
            print(
                f"{name} | {median(times):.3f} s | {result.searched} checked | (km, repeat %, longest road m): {metrics}",
                flush=True,
            )


if __name__ == "__main__":
    main()
