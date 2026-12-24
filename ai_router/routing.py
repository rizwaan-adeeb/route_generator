"""Generate walking candidates on a simple undirected graph with metre lengths.

This is a bounded search, not an exhaustive enumeration. Hard constraints and
final ranking belong to the caller. Nothing here modifies the input graph.
"""

from heapq import heappop, heappush, nsmallest
from itertools import pairwise, zip_longest
from math import atan2, cos, isfinite, pi, radians
from random import Random


def _edge(u, v):
    return (u, v) if u < v else (v, u)


def overlap(G, path):
    """Fraction of walked metres travelled after the first use of each edge.

    Direction is ignored: a simple out-and-back scores 0.5, a simple loop 0.
    """
    seen = set()
    repeated = total = 0.0
    for u, v in pairwise(path):
        length = G[u][v]["length"]
        total += length
        edge = _edge(u, v)
        if edge in seen:
            repeated += length
        seen.add(edge)
    return repeated / total if total else 0.0


def _tree(G, source, cutoff=None):
    """Single-parent Dijkstra tree without materialising a path per node."""
    distance = {source: 0.0}
    parent = {source: None}
    queue = [(0.0, source)]
    while queue:
        cost, u = heappop(queue)
        if cost != distance[u]:
            continue
        for v, data in G[u].items():
            metres = data["length"]
            if not isfinite(metres) or metres < 0:
                raise ValueError("Edge length must be finite and nonnegative")
            new = cost + metres
            if cutoff is not None and new > cutoff:
                continue
            if v not in distance or new < distance[v]:
                parent[v] = u
                distance[v] = new
                heappush(queue, (new, v))
    return distance, parent


def _back(parent, node):
    path = []
    while node is not None:
        path.append(node)
        node = parent[node]
    return path


def generate(G, start, kind, target_m, *, end=None, via=(), limit=80, seed=0):
    """Return up to limit node lists, favouring visits to optional via nodes.

    Out-and-backs reverse the whole outward leg. For loops, join two branches
    of the start tree across an edge or via a third tree rooted at a waypoint.
    For open walks, join start and end trees. Additional trees (at most six)
    let us include POIs that are not on direct routes and vary the loop shape.
    Distances are approximate targets. A targetless open walk always includes
    the shortest path, as does a targeted one, even if longer than requested.
    """
    circular = kind == "circular"
    returning = kind == "out-and-back"
    point = kind == "point-to-point"
    if not (circular or returning or point):
        raise ValueError("Unknown walk kind")
    if start not in G or (point and end not in G):
        raise ValueError("Start and any required destination must be graph nodes")
    if target_m is None and not point:
        raise ValueError("A target distance is required for a returning walk")
    if target_m is not None and (not isfinite(target_m) or target_m <= 0):
        raise ValueError("Target distance must be positive and finite")
    if limit <= 0:
        return []
    rng = Random(seed)
    pois = set(via) - {start, end}
    # A closed walk has to get back, so no node can be beyond half its length.
    d, parent = _tree(G, start, None if point else 0.65 * target_m)
    direct = []
    if point:
        if end not in d:
            return []
        direct = _back(parent, end)[::-1]
        if limit == 1 or start == end:
            return [direct]
        destination, to_end = _tree(G, end)
    else:
        destination, to_end = d, parent
    target = target_m if target_m is not None else d[end]
    if not target:
        return [direct] if direct else []
    origin = G.nodes[start]
    x_scale = cos(radians(origin["y"]))
    offset = rng.random()
    sectors = {}

    def sample(options, goal, count):
        """Choose near-target waypoints in a mix of directions around start."""
        groups = [[] for _ in range(12)]
        for length, u, v in options:
            if u not in sectors:
                node = G.nodes[u]
                angle = atan2(
                    node["y"] - origin["y"], (node["x"] - origin["x"]) * x_scale
                )
                sectors[u] = int((angle / (2 * pi) + 1 + offset) * len(groups)) % len(
                    groups
                )
            groups[sectors[u]].append((abs(length - goal), rng.random(), u, v))
        groups = [nsmallest(count, group) for group in groups]
        groups.sort(key=lambda group: group[0] if group else (float("inf"),))
        chosen = []
        for row in zip_longest(*groups):
            for item in row:
                if item is not None:
                    chosen.append(item[2:])
                    if len(chosen) >= count:
                        return chosen
        return chosen

    candidates = {}
    if direct:
        candidates[tuple(direct)] = (0, 0.0)

    def add(path):
        if len(path) < 2:
            return
        key = tuple(path)
        if circular:
            key = min(key, key[::-1])
        if key in candidates:
            return
        edges = set()
        length = repeated = 0.0
        for u, v in pairwise(path):
            metres = G[u][v]["length"]
            length += metres
            edge = _edge(u, v)
            if edge in edges:
                repeated += metres
            edges.add(edge)
        # A walk confined to a tree is not a loop, even with several spurs.
        if circular and len(edges) < len(set(path)):
            return
        error = abs(length - target) / target
        penalty = 0.0 if returning or not length else repeated / length
        bonus = 0.20 if not pois.isdisjoint(path) else 0.0
        candidates[key] = (1, error + penalty - bonus)

    # Keep ordinary routes even when no requested POI is nearby or reachable.
    if circular:
        crossings = (
            (d[u] + data["length"] + d[v], u, v)
            for u in d
            for v, data in G[u].items()
            if u < v and v in d and parent[u] != v and parent[v] != u
        )
        for u, v in sample(crossings, target, limit * 2):
            add(_back(parent, u)[::-1] + _back(parent, v))
    elif point:
        # Joining across edges also finds alternatives with no interior node,
        # such as a short footbridge parallel to a longer two-edge trail.
        shortest_edges = set(pairwise(direct))
        joins = (
            (d[u] + data["length"] + destination[v], u, v)
            for u in d
            for v, data in G[u].items()
            if u != end
            and v != start
            and parent[u] != v
            and to_end[v] != u
            and (u, v) not in shortest_edges
        )
        for u, v in sample(joins, target, limit * 2):
            path = _back(parent, u)[::-1] + _back(to_end, v)
            if len(set(path)) == len(path):
                add(path)
    else:
        options = ((d[u] + destination[u], u, u) for u in d if u != start)
        for u, _ in sample(options, target, limit * 2):
            add(_back(parent, u)[::-1] + _back(to_end, u)[1:])

    reachable = sorted(u for u in pois if u in d)
    if not circular:
        for u, _ in sample(
            ((d[u] + destination[u], u, u) for u in reachable), target, limit
        ):
            add(_back(parent, u)[::-1] + _back(to_end, u)[1:])
    # Buffer around target for routing around barriers. POIs can be on a spur.
    # Without a target, the two-tree search already includes direct POI visits.
    if target_m is not None:
        anchors = sample(((d[u], u, u) for u in reachable), target / 3, 6)
        if circular and len(anchors) < 6:
            ordinary = ((d[u], u, u) for u in d if u != start and u not in pois)
            anchors.extend(sample(ordinary, target / 3, 6 - len(anchors)))
        base_loops = list(candidates) if circular and reachable else []
        for anchor, _ in anchors:
            remaining = 1.3 * target / (2 if returning else 1) - d[anchor]
            if remaining <= 0:
                continue
            middle, previous = _tree(G, anchor, remaining)
            if circular and anchor in pois:
                # Attach an off-loop POI at its nearest reachable point. This
                # also works when a POI sits on a dead end beside the start.
                for loop in base_loops[: min(16, limit)]:
                    if anchor in loop:
                        continue
                    j = min(
                        range(len(loop)),
                        key=lambda i: middle.get(loop[i], float("inf")),
                    )
                    if loop[j] in middle and middle[loop[j]] <= 0.25 * target:
                        spur = _back(previous, loop[j])
                        add(list(loop[:j]) + spur + spur[-2::-1] + list(loop[j + 1 :]))
            prefix = _back(parent, anchor)[::-1]
            options = (
                (
                    (d[anchor] + cost) * 2
                    if returning
                    else d[anchor] + cost + destination[u],
                    u,
                    u,
                )
                for u, cost in middle.items()
                if u in destination and u != start
            )
            for u, _ in sample(options, target, max(12, limit // 2)):
                outward = prefix + _back(previous, u)[-2::-1]
                if returning:
                    if len(set(outward)) != len(outward):
                        continue
                    add(outward + outward[-2::-1])
                else:
                    add(outward + _back(to_end, u)[1:])

    return [list(path) for path in sorted(candidates, key=candidates.get)[:limit]]
