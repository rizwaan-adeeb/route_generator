"""Compare the bounded walking search with exhaustive synthetic path lengths."""

import argparse
import random
from itertools import pairwise

import networkx as nx

from ai_router.routing import generate

START, END = (0, 0), (3, 2)
# Feasible cases, default hits and all-node anchor hits before search changes.
BASELINE = {
    "out-and-back": (145, 95, 142),
    "circular": (29, 26, 26),
    "point-to-point": (71, 42, 53),
}


def grid(seed):
    rng = random.Random(seed)
    graph = nx.grid_2d_graph(4, 3)
    for x, y in graph:
        graph.nodes[x, y].update(x=x / 300, y=52 + y / 500)
    for u, v in list(graph.edges):
        if rng.random() < 0.18:
            graph.remove_edge(u, v)
        else:
            graph[u][v].update(length=rng.randrange(180, 401, 10), highway="path")
    return graph


def exact_lengths(graph, kind, path=(START,), distance=0):
    """Enumerate every simple outward leg, loop or path to END."""
    u = path[-1]
    if kind == "out-and-back" and distance:
        yield 2 * distance
    if kind == "point-to-point" and u == END:
        yield distance
        return
    for v, edge in graph[u].items():
        length = distance + edge["length"]
        if v not in path:
            yield from exact_lengths(graph, kind, path + (v,), length)
        elif kind == "circular" and v == START and len(path) > 2:
            yield length


def matches(graph, path, kind, target, tolerance):
    if len(path) < 2 or path[0] != START:
        return False
    if kind == "out-and-back":
        if path != path[::-1] or len(path) % 2 == 0:
            return False
        simple = path[: len(path) // 2 + 1]
    elif kind == "circular":
        if len(path) < 4 or path[-1] != START:
            return False
        simple = path[:-1]
    else:
        if path[-1] != END:
            return False
        simple = path
    if len(set(simple)) != len(simple):
        return False
    distance = sum(graph[u][v]["length"] for u, v in pairwise(path))
    return abs(distance - target) <= tolerance


def evaluate(graphs, kind, show_misses):
    feasible = 0
    hits = {"default": 0, "anchors": 0}
    for seed, graph in graphs:
        lengths = set(exact_lengths(graph, kind))
        for target in range(1000, 4500, 500):
            tolerance = target // 10
            if not any(abs(d - target) <= tolerance for d in lengths):
                continue
            feasible += 1
            for mode in hits:
                paths = generate(
                    graph,
                    START,
                    kind,
                    target,
                    end=END if kind == "point-to-point" else None,
                    tolerance_m=tolerance,
                    limit=40,
                    max_repeat=0,
                    offroad=True,
                    via=list(graph) if mode == "anchors" else (),
                    seed=0,
                )
                if any(matches(graph, path, kind, target, tolerance) for path in paths):
                    hits[mode] += 1
                elif show_misses:
                    print(f"miss {kind} {mode} grid={seed} target={target}m")
    return feasible, hits["default"], hits["anchors"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--misses", action="store_true", help="list missed feasible cases"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail on changed feasibility or fewer hits than baseline",
    )
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="check out-and-back on grid seeds 100–174",
    )
    parser.add_argument(
        "--loop-holdout",
        action="store_true",
        help="check circular routes on grid seeds 100–174",
    )
    args = parser.parse_args()
    if args.holdout or args.loop_holdout:
        graphs = [
            (seed, graph)
            for seed in range(100, 175)
            if nx.is_connected(graph := grid(seed))
        ]
        kind = "circular" if args.loop_holdout else "out-and-back"
        expected, baseline, anchored = (
            (117, 85, 85) if args.loop_holdout else (379, 252, 371)
        )
        total, default, anchors = evaluate(graphs, kind, args.misses)
        print(
            f"{len(graphs)} holdout grids, {default}/{total} default hits, {anchors}/{total} anchor hits"
        )
        if args.check and (
            len(graphs) != 58
            or total != expected
            or default < baseline
            or anchors < anchored
        ):
            raise SystemExit("Holdout benchmark fell below its recorded baseline.")
        return
    graphs = [
        (seed, graph) for seed in range(25) if nx.is_connected(graph := grid(seed))
    ]
    print(f"{len(graphs)} connected grids")
    print(f"{'walk':16} {'feasible':>8} {'default':>8} {'anchors':>8}")
    passed = len(graphs) == 23
    for kind, (expected, default, anchors) in BASELINE.items():
        total, usual, anchored = evaluate(graphs, kind, args.misses)
        print(f"{kind:16} {total:8} {usual:8} {anchored:8}")
        passed &= total == expected and usual >= default and anchored >= anchors
    if args.check and not passed:
        raise SystemExit("Benchmark changed. Compare against benchmarks/README.md.")


if __name__ == "__main__":
    main()
