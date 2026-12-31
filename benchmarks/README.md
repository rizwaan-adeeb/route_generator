# Walking candidate benchmark

From the repository root, use the planner's Python environment. This takes a few seconds and needs no maps, postcodes, or network access.

```sh
.venv/bin/python -m benchmarks.exact --check
.venv/bin/python -m benchmarks.exact --misses
```

The first command checks aggregate coverage against the baseline. It exits with an error if the number of connected grids or feasible cases changes, or if either search mode produces fewer hits for any route type. The second command lists each missed grid seed and distance. Compare these lists when changing search logic, since a gain on one case can hide a loss on another.

## Baseline

Measured at commit `68d913a` with Python 3.12.10 and NetworkX 3.4.2. Use these versions when reproducing the baseline. The random draws follow NetworkX grid edge insertion order, which can vary between releases.

| Walk | Feasible cases | Default hits | All-node anchor hits |
| --- | ---: | ---: | ---: |
| Out-and-back | 145 | 95 | 142 |
| Circular | 29 | 26 | 26 |
| Point-to-point | 71 | 42 | 53 |

Each case combines one connected grid, walk type and distance. Seeds 0–24 produce 4 × 3 grids with a 0.18 edge removal probability and synthetic lengths of 180–400 m in 10 m steps. We keep 23 connected grids. From one corner, we enumerate all simple outward legs, simple loops and simple paths to the opposite corner. Out-and-back distances include the exact reverse leg. A target from 1 to 4 km in 500 m steps is feasible if any such walk falls within ±10%.

A hit means at least one of up to 40 candidates has the correct endpoints, shape and distance. Both modes use search seed 0 and only path edges. Default supplies no optional waypoints. The anchor diagnostic supplies every grid node as an optional waypoint, affecting both sampling and preliminary scoring.

This measures candidate coverage on small synthetic networks. It omits real terrain, barriers, road limits, facilities, ranking, and planner filtering. A missed target here is possible by construction. A failed real-world search may also reflect a genuinely infeasible request.

Run `.venv/bin/python -m benchmarks.timing` from the project root to
time planning and export separately on prepared Oxfordshire and cached Nefyn
maps. It runs two passes with one planner, with HTTP downloads disabled.
Override the two circular walks' starting postcode with `WALK_EDIT` if its
map and postcode are already cached. Timings are observations for the local
cache and hardware. Compare like-for-like maps and settings.

Run `.venv/bin/python -m benchmarks.edits` to compare a fresh Nefyn search
with a preference edit in the same planner. It checks that both return the
same ordered paths, scores and warnings, then reports median planning times.
The postcode and map must already be cached.
