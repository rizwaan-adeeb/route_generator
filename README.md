# AI_router · Oxfordshire walks

Generate up to three distinct walking routes around a place, a mapped postcode or
a latitude/longitude pair. Compare surfaces, scenery, ascent and stops on a
self-contained HTML map and take the GPX tracks with you. This is a planning
prototype. Check the route against current signs, access and conditions.

## Run a walk

From the repository root, with the prepared local environment and datasets:

```sh
.venv/bin/python -m ai_router plan Watlington --km 8 --parking --radius-km 1.2 \
  --max-ascent 300 --require viewpoint --prefer viewpoint woodland pub offroad \
  --output outputs/watlington

.venv/bin/python -m ai_router plan Watlington --kind out-and-back --km 5 \
  --output outputs/return

.venv/bin/python -m ai_router plan Watlington --kind point-to-point --end Pyrton \
  --output outputs/pyrton
```

Open the resulting `walks.html` in a browser. Select a route, drag the map, use
the zoom buttons and match numbered markers to the stops list. GPX exports use
the exact routed nodes and interpolated, smoothed terrain heights. The HTML,
including the download links, works offline. Use a separate output folder for
each search to keep previous reports. An unsuccessful search writes no files.

See `notebooks/phase1_demo.ipynb` for the same example in Python. The original
`model_dev.ipynb` is the earlier network exploration and is independent of the planner.

## Set up from a fresh checkout

Python 3.12 is recommended. The two source downloads and SQLite index together
use about 350 MiB. Allow extra space for packages and temporary files. No keys
are needed. Use a new virtual environment for a fresh checkout.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[demo]'
.venv/bin/python -m ai_router prepare
.venv/bin/python -m ai_router plan --help
```

Preparation downloads missing source files and builds a county-wide index of
nodes, ways, path attributes, places, facilities and landscape features. Rebuild
with the same files to stay on the same snapshot. For a refresh, use a fresh
folder with `--data data/new` before both `prepare` and `plan`. Keep the previous
snapshot until you have checked the new one. The index and downloads are ignored
by Git. Earlier all-mode OSMnx responses in the original repository are preserved.

## Choose the walk

- Circular and out-and-back walks take a target in km with a default tolerance
  of ±1 km. Circular walks reject repeated distance above 20% by default.
  Repeated distance counts each traversal after the first in either direction.
  An out-and-back retraces exactly and usually reports 50%.
- Point-to-point walks need an end. Without a distance target, the planner
  favours short routes and excludes detours over 1.5 times the shortest distance
  unless a mandatory stop is specified. A target permits scenic detours.
- Supply an exact local place or feature name, a mapped postcode or
  `"51.65,-1.00"`. Lookup is offline. Missing or ambiguous results need coordinates.
  Inputs snap to the closest surviving path node within 100 m. Check the gap on
  the map, especially near rivers and divided roads. Totals exclude this gap.
- `--parking` searches the nearest four connected parking features within
  `--radius-km` (default 2.5). The actual walk starts at a mapped path node.
  `--free-parking` requires an explicit no-fee tag. Verify availability, charges
  and opening hours locally. No vehicle route is calculated.
- Use `--require viewpoint --require viewpoint` for two mapped viewpoints.
  Required stops need a shared route node or a walking node inside a mapped
  area. A site across a river that is only geographically close cannot qualify
  by proximity alone. All routed spurs and return legs count towards totals.
  Other stops within 40 m of a visited node can appear as **nearby**. Access
  and extra walking distance to those stops are unverified and excluded.
- `--prefer` accepts scenery (woodland, water, countryside, urban, hills, flat),
  surface preferences (firm, paved, offroad) and amenities including pubs, cafés
  (`cafe`), toilets, benches (`bench`), picnic sites and water (`drinking_water`).
  Water scenery means within 50 m of mapped water. Other land types use a 10 m
  buffer. Offroad is a path-type proxy and can include roadside footways.
- `--avoid` supports steps, stiles (includes kissing gates), roads, soft
  surfaces, unpaved sections and explicit dog restrictions (`dogs_restricted`).
  Avoiding unpaved sections also excludes unknown surfaces. These filters cannot
  establish wheelchair, pushchair or dog suitability.
- Upper limits include ascent in metres, absolute grade in percent and minutes.
  Elevation is sampled at most 25 m apart using bilinear interpolation on the
  50 m grid and smoothed with a one-sample Gaussian. Missing heights fail any
  terrain/time requirement. Small hills, steep steps, bridges and tunnels can
  be misrepresented. Estimated time is 12 minutes/km plus 10 minutes per 100 m
  climbed, excluding breaks. Easy means at most 90 min and 150 m up,
  moderate at most 210 min and 450 m up, hard otherwise.

## Search and limitations

A local undirected walking graph is built from the indexed extract for each
search, up to a 30 km half-width. Pedestrian permissions override general access
where explicit. Conditional and foot-one-way segments, locked barriers, fords,
motorways and other excluded ways are omitted. A mapped footpath is not proof
of a public right of way. Boundaries, missing tags and unmodelled restrictions
can affect results. The index uses OSM nodes and ways, without relation-only
features or a separate definitive rights-of-way layer. No live conditions apply.

Bounded Dijkstra trees generate loops, spurs and alternatives in different
directions. Up to 80 candidates per start are evaluated by default. Try a
different `--seed` or raise `--limit` to 500. No match within the search limit
does not establish impossibility. Hard limits are applied before scoring.
Target distance fit, average preference satisfaction and low repetition carry
weights 35, 50 and 15, normalised over applicable components. Untargeted open
walks use directness with weight 60 instead of distance fit. Nearby unverified
stops receive 40% preference credit. A score is a heuristic, not a probability.
Walks sharing at least 80% of weighted edge union are collapsed.

## Verification

```sh
.venv/bin/python -m unittest discover -v
WALK_INTEGRATION=1 .venv/bin/python -m unittest discover -v
```

The second command includes snapshot-dependent Watlington and Pyrton checks.
For a new data vintage inspect changes to access, parking and viewpoint links
before updating expected results.

## Sources

- [Oxfordshire extract from Geofabrik](https://download.geofabrik.de/europe/united-kingdom/england/oxfordshire.html).
  © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL.
- [OS Terrain 50](https://osdatahub.os.uk/downloads/open/Terrain50).
  Contains OS data © Crown copyright and database right 2026.
