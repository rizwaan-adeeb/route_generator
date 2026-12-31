"""Compare fresh planners with consecutive searches on one cached map."""

from dataclasses import replace
from statistics import median
from time import perf_counter
from unittest.mock import patch

from ai_router import Planner, Request


def search(planner, request):
    start = perf_counter()
    result = planner.plan(request)
    elapsed = perf_counter() - start
    if not result.walks:
        raise RuntimeError(f"No benchmark walks for {request.start}")
    signature = [
        (
            walk.path,
            walk.summary(),
            walk.score,
            walk.landscape,
            walk.warnings,
            walk.coastal_notes,
            walk.effort,
            walk.technical,
        )
        for walk in result.walks
    ]
    return elapsed, signature


def main():
    base = Request("LL53 6NE", km=8, limit=40, max_ascent=300)
    edited = replace(base, prefer=("coast", "beach", "offroad", "coastal_viewpoint"))
    cold_times, warm_times = [], []
    with patch(
        "requests.get", side_effect=AssertionError("benchmark must run offline")
    ):
        for _ in range(5):
            cold_time, cold_walks = search(Planner(), edited)
            planner = Planner()
            search(planner, base)
            warm_time, warm_walks = search(planner, edited)
            assert cold_walks == warm_walks, "The warm search changed the result"
            cold_times.append(cold_time)
            warm_times.append(warm_time)
    print(
        f"Median fresh {median(cold_times):.3f} s, after edit {median(warm_times):.3f} s"
    )


if __name__ == "__main__":
    main()
