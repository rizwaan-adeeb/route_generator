"""Generate walking candidates on a simple undirected graph with metre lengths.

This is a bounded search, not an exhaustive enumeration. Hard constraints and
final ranking belong to the caller. Nothing here modifies the input graph.
"""

from bisect import bisect_left
from collections import Counter
from heapq import heappop, heappush, nsmallest
from itertools import pairwise, zip_longest
from math import atan2, cos, isfinite, pi, radians
from random import Random

import networkx as nx

from .graph import ROADS


def is_road(edge_data):
    """Road-class highway, including trunks with explicit pedestrian access."""
    return edge_data.get("highway") in ROADS


def _cost(u, v, data):
    return data["length"] * (3 if is_road(data) else 1)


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


def _tree(G, source, cutoff=None, *, offroad=False):
    """Single-parent Dijkstra tree without materialising a path per node."""
    return _search(G, [source], cutoff, offroad)[:2]


def _search(G, sources, cutoff, offroad, targets=()):
    distance = dict.fromkeys(sources, 0.0)
    parent = dict.fromkeys(sources)
    queue = [(0.0, node) for node in sorted(sources)]
    costs = distance.copy() if offroad else distance
    while queue:
        cost, u = heappop(queue)
        if cost != costs[u]:
            continue
        if u in targets:
            return distance, parent, u
        for v, data in G[u].items():
            metres = data["length"]
            if not isfinite(metres) or metres < 0:
                raise ValueError("Edge length must be finite and nonnegative")
            new = cost + (_cost(u, v, data) if offroad else metres)
            length = distance[u] + metres
            if cutoff is not None and length > cutoff:
                continue
            if v not in costs or new < costs[v]:
                parent[v] = u
                costs[v] = new
                distance[v] = length
                heappush(queue, (new, v))
    return distance, parent, None


def _back(parent, node):
    path = []
    while node is not None:
        path.append(node)
        node = parent[node]
    return path


def _complete_stops(G, paths, required, linked, returning, offroad):
    """Insert missing linked stops, then try joining their nodes directly.

    Nearest-stop searches start anywhere along a seed walk, so detours follow
    paths even across rivers. Bound the work independently of requested counts.
    """
    available = Counter()
    for counts in linked.values():
        available.update(counts)
    if any(available[k] < n for k, n in required.items()):
        return
    budget = 32
    for i, seed in enumerate(paths[:8]):
        path = list(seed[: len(seed) // 2 + 1] if returning else seed)
        weight = _cost if offroad and i % 2 == 0 else "length"
        while budget:
            visited = set(path)
            counts = Counter()
            for node in visited.intersection(linked):
                counts.update(linked[node])
            missing = {k for k, n in required.items() if counts[k] < n}
            if not missing:
                break
            targets = {
                n
                for n, kinds in linked.items()
                if n not in visited and not missing.isdisjoint(kinds)
            }
            # Stop at the first target extracted from the multi-source heap.
            budget -= 1
            _, parents, node = _search(G, visited, None, weight == _cost, targets)
            if node is None:
                return
            spur = _back(parents, node)
            j = path.index(spur[-1])
            path[j : j + 1] = spur[::-1] + spur[1:]
        else:
            return
        yield path + path[-2::-1] if returning else path
        # Shortcuts can turn two separate spurs into a continuous path through
        # both stops. Preserve their visit order and the requested endpoints.
        stops = list(dict.fromkeys(n for n in path if n in linked))
        if len(stops) + 1 > min(10, budget):
            continue
        direct = [path[0]]
        for node in stops + [path[-1]]:
            if node != direct[-1]:
                budget -= 1
                direct.extend(
                    nx.bidirectional_dijkstra(G, direct[-1], node, weight=weight)[1][1:]
                )
                if returning and node == stops[-1]:
                    yield direct + direct[-2::-1]
        yield direct + direct[-2::-1] if returning else direct


def _join_arms(G, loops, target, tolerance):
    """Join two simple approaches at a junction without a new graph search."""
    arms = []
    for loop in loops:
        for leg in (loop, loop[::-1]):
            prefix = {leg[0]: (0, 0.0)}
            length = 0.0
            for i, (u, v) in enumerate(pairwise(leg), 1):
                if v in prefix:
                    break
                length += G[u][v]["length"]
                prefix[v] = (i, length)
            for other, back in arms:
                if leg[1] == other[1]:
                    continue
                # A junction only works if no earlier outward vertex is also
                # on the return. Keep the nearest matching split per pair.
                stop = len(back)
                best = None
                for node, (i, dist) in prefix.items():
                    if not i or node not in back:
                        continue
                    j, tail = back[node]
                    if j < stop:
                        stop = j
                        error = abs(dist + tail - target)
                        if error <= tolerance + 1e-6 and (not best or error < best[0]):
                            best = error, i, j
                        if j == 1:
                            break
                if best:
                    _, i, j = best
                    yield leg[:i] + other[j::-1]
            arms.append((leg, prefix))


def generate(
    G,
    start,
    kind,
    target_m,
    *,
    end=None,
    via=(),
    limit=80,
    seed=0,
    required=None,
    linked=None,
    offroad=False,
    tolerance_m=0,
    max_repeat=None,
    distance_ceiling=False,
):
    """Return up to limit node lists, favouring visits to optional via nodes.

    Out-and-backs reverse the whole outward leg. For loops, join two branches
    of the start tree across an edge or via a third tree rooted at a waypoint.
    Open walks join start and end trees. linked maps each graph node to
    counts of verified POI kinds. required specifies the minimum counts to
    seek. Filtering against hard constraints remains the caller's job.
    In distance_ceiling mode a returning walk samples shorter distances too,
    leaving time for climbs. A targetless open walk always includes
    the shortest path, as does a targeted one, even if longer than requested.
    """
    circular = kind == "circular"
    returning = kind == "out-and-back"
    point = kind == "point-to-point"
    if not (circular or returning or point):
        raise ValueError("Unknown walk kind")
    if start not in G or (point and end not in G):
        raise ValueError("Start and any required destination must be graph nodes")
    if point and distance_ceiling:
        raise ValueError("Distance ceiling sampling requires a returning walk")
    if target_m is None and not point:
        raise ValueError("A target distance is required for a returning walk")
    if target_m is not None and (not isfinite(target_m) or target_m <= 0):
        raise ValueError("Target distance must be positive and finite")
    if limit <= 0:
        return []
    rng = Random(seed)
    required = required or {}
    linked = linked or {}
    pois = (set(via) | set(linked)) - {start, end}
    # A closed walk has to get back, so no node can be beyond half its length.
    cutoff = None if point else max(0.65 * target_m, (target_m + tolerance_m) / 2)
    if distance_ceiling:
        cutoff = target_m / 2
    d, parent = _tree(G, start, cutoff)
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
    # Sample paths from shorter to near-flat-limit distances in a single
    # set of search trees. Reserve slots for shorter walks on steep terrain.
    bands = (
        [target * f for f in (0.40, 0.60, 0.75, 0.85, 0.93)] if distance_ceiling else []
    )
    by_length = {}

    def sample(options, goal, count):
        """Choose near-target waypoints in a mix of directions around start."""
        spread = bands if goal == target else []
        groups = [[] for _ in range(12 * (1 + len(spread)))]
        for length, u, v in options:
            if u not in sectors:
                node = G.nodes[u]
                angle = atan2(
                    node["y"] - origin["y"], (node["x"] - origin["x"]) * x_scale
                )
                sectors[u] = int((angle / (2 * pi) + 1 + offset) * 12) % 12
            index = sectors[u] + 12 * bisect_left(spread, length)
            groups[index].append((abs(length - goal), rng.random(), u, v))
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
        if returning:
            outward = path[: len(path) // 2 + 1]
            if len(set(outward)) != len(outward):
                return
        key = tuple(path)
        if circular:
            key = min(key, key[::-1])
        if key in candidates:
            return
        edges = set()
        length = repeated = road = 0.0
        for u, v in pairwise(path):
            metres = G[u][v]["length"]
            length += metres
            if offroad and is_road(G[u][v]):
                road += metres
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
        counts = Counter()
        if required:
            for n in set(path).intersection(linked):
                counts.update(linked[n])
        # Reserve the evaluation budget for routes that can still pass. Otherwise
        # a short off-road spur can crowd out a usable circular walk.
        in_range = target_m is None or abs(length - target) <= tolerance_m + 1e-6
        if distance_ceiling:
            in_range = length <= target + 1e-6
            by_length[key] = bisect_left(bands, length)
        valid_loop = not circular or max_repeat is None or penalty <= max_repeat
        complete = all(counts[k] >= v for k, v in required.items())
        candidates[key] = (
            1 if in_range and valid_loop and complete else 2 if complete else 3,
            error + penalty - bonus + (road / length if length else 0),
        )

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
        # A shorter direct approach to every turnaround can hide a valid
        # longer outward leg. Only spend spare waypoint searches when no
        # direct distance candidate fits. Leave timed sampling unchanged.
        need_detour = (
            returning
            and not distance_ceiling
            and not any(rank == 1 for rank, _ in candidates.values())
        )
        if (circular or need_detour) and len(anchors) < 6:
            ordinary = ((d[u], u, u) for u in d if u != start and u not in pois)
            anchors.extend(sample(ordinary, target / 3, 6 - len(anchors)))
        base_loops = list(candidates) if circular and reachable else []
        for anchor, _ in anchors:
            upper = (
                target if distance_ceiling else max(1.3 * target, target + tolerance_m)
            )
            remaining = upper / (2 if returning else 1) - d[anchor]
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
                    add(outward + outward[-2::-1])
                else:
                    add(outward + _back(to_end, u)[1:])

    if offroad:
        # Penalise roads for path choice only. All distance targets and
        # reported totals still use physical metres, including detours.
        alt, prev = _tree(G, start, cutoff, offroad=True)
        if point:
            add(_back(prev, end)[::-1])
            tail_dist, tail = _tree(G, end, offroad=True) if reachable else ({}, {})
            for u, _ in sample(
                ((alt[u] + tail_dist[u], u, u) for u in reachable), target, limit
            ):
                add(_back(prev, u)[::-1] + _back(tail, u)[1:])
        elif returning:
            for u, _ in sample(
                ((2 * cost, u, u) for u, cost in alt.items() if u != start),
                target,
                limit,
            ):
                leg = _back(prev, u)
                add(leg[::-1] + leg[1:])
        else:
            chords = (
                (alt[u] + data["length"] + alt[v], u, v)
                for u in alt
                for v, data in G[u].items()
                if u < v and v in alt and prev[u] != v and prev[v] != u
            )
            for u, v in sample(chords, target, limit):
                add(_back(prev, u)[::-1] + _back(prev, v))
    if circular and sum(rank == 1 for rank, _ in candidates.values()) < 5:
        # A single shortest-path tree often shares a long approach on both
        # legs. Try a few returns that penalise the actual outward edges.
        tree, back = (alt, prev) if offroad else (d, parent)
        tips = sample(
            ((cost, n, n) for n, cost in tree.items() if n != start),
            0.4 * target,
            min(12, limit),
        )
        for tip, _ in tips:
            leg = _back(back, tip)[::-1]
            used = {_edge(u, v) for u, v in pairwise(leg)}

            def returning_cost(u, v, data, used=used):
                cost = _cost(u, v, data) if offroad else data["length"]
                return cost * (10 if _edge(u, v) in used else 1)

            tail = nx.bidirectional_dijkstra(G, tip, start, weight=returning_cost)[1]
            add(leg + tail[1:])

    if (
        circular
        and not distance_ceiling
        and sum(rank == 1 for rank, _ in candidates.values()) < 5
    ):
        seeds = nsmallest(12, candidates, key=candidates.get)
        for loop in _join_arms(G, seeds, target, tolerance_m):
            add(loop)

    if sum(required.values()) > 1:
        seeds = sorted(candidates, key=candidates.get)
        for path in _complete_stops(G, seeds, required, linked, returning, offroad):
            add(path)
    ordered = sorted(candidates, key=candidates.get)
    if distance_ceiling and len(ordered) > limit:
        # Interleave length bands within each feasibility tier. Hard stop
        # requirements and repeat limits still take priority over diversity.
        counts = Counter()

        def priority(path):
            tier = candidates[path][0]
            key = (tier, by_length[path])
            counts[key] += 1
            return tier, counts[key]

        ordered.sort(key=priority)
    return [list(path) for path in ordered[:limit]]
