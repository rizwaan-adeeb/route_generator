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

## Phase 4 out-and-back results

When direct candidates miss the distance range or required stops, the
planner uses spare slots in its six-waypoint search to try longer outward
legs. Timed walks retain their existing search. A direct distance match
that later fails the road or terrain limit can still prevent the fallback.

| Test | Phase 3 default | Phase 4 default |
| --- | ---: | ---: |
| Original out-and-back grids | 95/145 | 142/145 |
| Separate holdout grids | 252/379 | 371/379 |
| Original circular grids | 26/29 | 26/29 |
| Original targeted point-to-point grids | 42/71 | 42/71 |

Run `.venv/bin/python -m benchmarks.exact --check --holdout` for seeds
100–174. Both comparisons use the same 40-candidate budget. The cached
7 km Nefyn and 90-minute Christmas Common cases returned the same
ordered walks and rejection counts in both versions.

## Phase 5 circular route results

When a distance-based circular search has fewer than five qualifying
candidates, it can join two legs from its existing candidates at a shared
junction. Each joined route is a simple loop with no repeated edges.
The search pairs at most 24 directed legs and adds at most one candidate
per pair. It uses the existing candidate budget and performs no extra
graph traversals. Timed searches keep their previous sampling.

| Simple loop discovery | Phase 4 | Phase 5 |
| --- | ---: | ---: |
| Original grids, default search | 26/29 | 29/29 |
| Holdout grids, default search | 85/117 | 110/117 |
| Holdout grids, all-node anchor diagnostic | 85/117 | 108/117 |

Run `.venv/bin/python -m benchmarks.exact --check --loop-holdout` for the
circular holdout on seeds 100–174. Run `.venv/bin/python -m benchmarks.circular`
to compare cached-map search time, displayed distances, repeated distance
and longest road sections. The sampled Nefyn and Watlington searches
kept the same displayed routes. The 500 m road cap on the 8 km Nefyn loop
still produced zero matches. This benchmark does not establish feasibility
when the planner returns no walk.

## Phase 6 displayed route diversity

Run `.venv/bin/python -m benchmarks.ranking` with cached Oxfordshire and
Nefyn maps. The benchmark prints planning time, mean and maximum pairwise
overlap, and each displayed walk's score, ascent, road exposure and shoreline
share. Overlap divides shared mapped edge length by the combined length of
unique edges, ignoring direction.

Alternatives compete on match, overlap and measurable advantages such as
lower ascent or less road walking. The app can show fewer than three walks
if candidates are too similar or score poorly. Selection is greedy, so the
displayed set need not be the largest set of distinct candidates. Separate
footways along one road can count as distinct edges in the overlap metric.

| Cached search | Phase 5 mean overlap | Phase 6 mean overlap |
| --- | ---: | ---: |
| Nefyn circular | 29% | 8% |
| Nefyn out-and-back | 68% | 68% |
| Watlington to Pyrton | 69% | 48% |
| Watlington with parking | 16% | 9% |
| Christmas Common timed | 22% | 9% |

All five kept the same highest-scoring walk. The Watlington parking
shortlist's third walk went from 163 m to 135 m of ascent and from 4.45 km
to 2.60 km on mapped roads. Timing runs on this Mac took roughly 0.1–2.6 s
per search across both versions.
