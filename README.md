# AI_router · UK walks

Generate up to three distinct walking routes around a place, a full UK postcode or
a latitude/longitude pair. Compare surfaces, scenery, ascent and stops on a
self-contained HTML map and take the GPX tracks with you. This is a planning
prototype. Check the route against current signs, access and conditions.

## Open the planner on this Mac

Double-click **Plan a walk.command** in Finder. Keep its Terminal window open
while you use the app. Stop it with Control-C. Alternatively run
`.venv/bin/python -m ai_router.app` from this folder. The launcher opens an
address on this Mac only. For a new area, enter a full UK postcode or latitude,longitude. The first search needs internet access. Try nearby parking if the nearest path does not connect to a loop.

The existing Oxfordshire index still works offline. Searches elsewhere automatically fetch a square of walking data around the start. A larger walk may require another download. Very large or dense searches can exceed the 96 MiB response limit or time out. Try a shorter walk or retry later. Coverage depends on mapped paths and access tags.

Unmatched UK postcodes go to [Postcodes.io](https://postcodes.io/docs/licences/), map bounds to OpenStreetMap Overpass, and Northern Ireland elevation tile requests to [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/). Free-text names stay local. Postcodes and maps are cached under data/postcodes and data/regions. Cached maps are snapshots and can become stale. Close the planner and remove the corresponding region folder to fetch an updated map.

Data credits include © OpenStreetMap contributors (ODbL), [Geofabrik boundary](https://download.geofabrik.de/europe/united-kingdom/england/oxfordshire.poly), OS, Royal Mail, National Statistics, NRS and [Mapzen terrain sources](https://github.com/tilezen/joerd/blob/master/docs/attribution.md). Northern Ireland postcode data is for non-commercial use only.

1. Try the Watlington loop, the woodland walk at Badbury, an out-and-back at
   Rushy Common or the path to Pyrton. Badbury and Rushy Common start at
   nearby parking and cap continuous road sections at 300 m. Type a town or
   village for suggestions, or enter coordinates. Pick whether to start there
   or look for nearby parking.
2. Choose what you prefer. Open **Limits, required stops and paths to avoid**
   to set firm requirements, including one to five stops of each type.
3. Click **Find walks**. The tabs compare distance, ascent and the longest
   mapped road section. Purple segments show where the route follows a road.
4. On a loop, **Which way round?** compares climbing in the final third by
   distance and the first connected viewpoint. Switch direction to reverse
   the arrows, profile, order of stops and GPX. The start stays the same.
5. Open **Plan your time & break** under the walk tabs. Set a start, optional
   same-day finish deadline, pace and one break. Compare finish times on the
   tabs. A late finish includes an earlier start suggestion when possible.
6. Download the GPX for the selected direction or **Save all walks** for an
   offline HTML report containing every route and direction. The saved report
   reopens on the selected walk and direction with your timing settings.

If no walk fits, the app counts the first failed check for each candidate.
It can offer a new road, ascent or time limit when that one change would have
let a candidate through. Select **Retry** to apply a suggestion. Required
stops and exclusions stay in force. Limits never change automatically.

The browser checks up to 40 candidates per start. It accepts 0.5–20 km targets
and parking radii of 0.1–5 km. Point-to-point targets are capped at 12 km with
endpoints up to 8.5 km apart in a straight line. The CLI exposes more options.

## Plan by available time

Select **Time available** or try **Viewpoint break · 90 min** at Christmas
Common. Enter 15–480 minutes including one optional break. Keep at least
10 minutes for walking. The form defaults to 4 km/h on flat ground and a
20-minute break. A break reserves time. Use **Required stops** to insist on
a facility, and check its location and opening hours.

The planner adds 10 minutes per 100 m of ascent to the walking time, rounds
up to a whole minute, then adds the break. It rejects walks without complete
terrain or over the time limit. Circular and out-and-back searches sample
different distances up to 20 km and favour walks that use the available time.
Point-to-point walks favour direct routes up to 12 km. Hard limits, required
stops and exclusions still apply. The bounded search may miss possible walks.

The results show the estimated total and spare minutes for each route.
Changing pace or break in the timetable previews the difference, including
overruns. To recalculate the routes, choose **Edit search**, adjust the
inputs and click **Find walks**.
These estimates exclude any walk to the start and unplanned detours. Leave
a buffer for conditions and delays.

## Plan a break

Timing estimates use a flat walking speed of 3–6 km/h plus 10 minutes per
100 m climbed. The default start is rounded up to a quarter hour on your
device. Finish estimates round walking time up to the next whole minute.
The comparison changes neither the route ranking nor the original walking
time filter. Leave a buffer for conditions, rest and delays.

The ring marks a suggested break at an on-route stop nearest to halfway by
walking time, including return visits. The planner considers the middle half
of the walk by time. Choose a particular type or let it consider benches,
picnic sites, viewpoints, cafés, pubs and shelters. If none qualify, the ring
shows halfway by time without assuming a facility exists. With **No break**
it shows that midpoint and adds no pause. Missing elevations disable timing.
Stop times refer to first encounters and flag a planned break on a later pass.
Nearby unverified places have no arrival times. Check access and opening hours.

Timing and the break marker stay in the report.
Garmin receives the selected GPX track without a schedule.

## Take a walk on a Garmin

### From a Mac to an iPhone

1. Connect both devices to the same trusted Wi-Fi. Choose your walk and
   direction, then open **Garmin Connect** above the map and click
   **Show iPhone QR code**. Keep the planner open.
2. Scan with the iPhone Camera, tap the link and download the GPX. Find it
   in Safari’s Downloads or the Files app. From the share sheet choose
   **Garmin Connect** (look under **More** if necessary).
3. Select **Hiking**, review and save the course, then **Send to Device**
   and sync. On a fēnix 7S, select **Hike**, hold **MENU** and choose
   **Navigate → Courses**. Select the course and **Do Course**.

The QR code is made locally. Only when requested, a separate server makes
the selected GPX available over unencrypted HTTP on the Mac’s private Wi-Fi
address for two minutes. Anyone who can reach it with the link can download
the route. Use **Stop sharing** to end access early. Changing the walk or
direction, closing the Garmin panel or starting a search also stops sharing.
The planner itself stays on the Mac.

If asked, allow incoming connections only on a trusted network. If the
network isolates devices, Wi-Fi is unavailable or you prefer to avoid local
HTTP, use **Download GPX only** and AirDrop the file to your iPhone.

### Using Garmin Connect on the web

1. In the local planner, choose the walk and, for a loop, the direction.
   Open **Garmin Connect** above the map. **Download GPX & open Garmin**
   saves the selected track and opens [Garmin Courses](https://connect.garmin.com/app/courses)
   in a new tab. If the browser blocks the download, use **Download GPX only**.
2. Sign in on Garmin's website, choose **Import** and select the filename shown
   in the planner. For example, `W1R 8.3km 362e.gpx` means walk 1 in reverse.
   The last four characters help distinguish walks of similar length.
3. Choose **Hiking**, review the map, save and select **Send to Device**.
   Sync a compatible watch with Garmin Connect.

The GPX contains the route coordinates and available elevations. Importing it
shares that track with Garmin. Search text stays out of the GPX name. The
planner never asks for Garmin credentials or uploads a route automatically.
Garmin lists the [Courses API](https://developer.garmin.com/gc-developer-program/enterprise/courses-api/)
under its business programme. The [Personal API](https://developer.garmin.com/gc-developer-program/personal/swagger-docs/)
does not list course publishing.

## Run a walk from the command line

From the repository root, with the prepared local environment and datasets:

```sh
.venv/bin/python -m ai_router plan Watlington --km 8 --parking --radius-km 1.2 \
  --max-ascent 300 --require viewpoint --prefer viewpoint woodland pub offroad \
  --output outputs/watlington

.venv/bin/python -m ai_router plan Watlington --total-minutes 120 \
  --speed-kmh 4 --break-minutes 20 --parking --output outputs/timed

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

On first launch after the access update, the planner rebuilds older Oxfordshire
indexes from the local PBF. This needs temporary disk space for a second index.
The old file stays in place until the new one is complete. If the source is
missing, run the preparation command above. Regional downloads already included
standalone access nodes. Regenerate saved walks to apply the new checks.

Preparation downloads missing source files and builds a county-wide index of
nodes, ways, path attributes, places, facilities and landscape features. Rebuild
with the same files to stay on the same snapshot. For a refresh, use a fresh
folder with `--data data/new` before both `prepare` and `plan`. Keep the previous
snapshot until you have checked the new one. The index and downloads are ignored
by Git. Earlier all-mode OSMnx responses in the original repository are preserved.

## Choose the walk

- In distance mode, circular and out-and-back walks take a target in km
  with a default tolerance of ±1 km. Circular walks reject repeated distance above 20% by default.
  Repeated distance counts each traversal after the first in either direction.
  An out-and-back retraces exactly and usually reports 50%.
- Point-to-point walks need an end. Without a distance target, the planner
  favours short routes and excludes detours over 1.5 times the shortest distance
  unless a mandatory stop or road length cap is specified. A target permits scenic detours.
- Supply an exact local place or feature name, a full UK postcode or
  `"51.65,-1.00"`. Place names require local data. Use coordinates for ambiguous names.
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
- `--max-road-m 500` limits the longest continuous run of mapped road edges
  to 500 metres. A loop conservatively counts road sections touching at the
  start and finish as one stretch. This measures mapped road types. It cannot
  measure traffic, pavement quality or separation from cars. Service roads
  count, while a separately mapped footway alongside a road does not.
- `--avoid` supports steps, stiles (includes kissing gates), roads, soft
  surfaces, unpaved sections and explicit dog restrictions (`dogs_restricted`).
  Avoiding unpaved sections also excludes unknown surfaces. These filters cannot
  establish wheelchair, pushchair or dog suitability.
- Upper limits include ascent in metres, absolute grade in percent and minutes.
  Elevation is sampled at most 25 m apart using bilinear interpolation on the
  50 m grid and smoothed with a one-sample Gaussian. Missing heights fail any
  terrain/time requirement. Small hills, steep steps, bridges and tunnels can
  be misrepresented. In distance mode time is 12 minutes/km plus 10 minutes per 100 m
  climbed, excluding breaks. Set **Maximum estimated gradient (%)** in the
  advanced limits to filter both climbs and descents. This is a percentage
  slope, so 10% means 10 metres of height change per 100 horizontal metres.

## Reading the difficulty estimate

- **Physical effort** uses estimated moving time and ascent. Easy allows up
  to 90 minutes and 150 m up. Moderate allows up to 210 minutes and 450 m up.
  Anything beyond those limits is hard.
- **Terrain** uses the steepest estimated gradient in either direction. At
  12% it becomes at least moderate and at 25% it becomes hard. A mapped
  informal path or mountain hiking grade raises the minimum to moderate.
  Demanding mountain hiking or any alpine hiking grade means hard.
- **Overall difficulty** uses the higher of the two ratings. Missing heights
  or an unrecognised mapped hiking grade make the overall rating unknown.
  The CLI `--difficulty` matches the overall rating exactly.

These thresholds are planner heuristics. Without a mapped hiking grade, the
estimate relies on slope and any informal path tags. Short steep pitches,
exposure, obstructions and surface conditions may be missing. Read the route
checks before exporting. GPX descriptions include the warnings, but watches
may omit them.

## Search and limitations

A local undirected walking graph is built from the indexed extract for each
search, up to a 30 km half-width and 150,000 nodes. Pedestrian permissions override general access
where explicit. Conditional and foot-one-way segments, locked barriers, fords,
motorways and other excluded ways are omitted. A mapped footpath is not proof
of a public right of way. Boundaries, missing tags and unmodelled restrictions
can affect results. The index uses OSM nodes and ways, without relation-only
features or a separate definitive rights-of-way layer. No live conditions apply.

Bounded Dijkstra trees generate loops, spurs and alternatives in different
directions. A second search penalises road edges if footpaths are preferred
or the road limit is set. This changes path choice while retaining actual
distance. If few loops fit, a return search penalises already walked edges.
For multiple required stops the search tries up to eight seed walks and 32
connector searches per start. The CLI evaluates up to 80 candidates per start
by default. Try a
different `--seed` or raise `--limit` to 500. No match within the search limit
does not establish impossibility. Hard limits are applied before scoring.
In distance mode, target distance fit, average preference satisfaction and low
repetition carry weights 35, 50 and 15, normalised over applicable components.
When coastal preferences are selected, they receive an additional combined weight of 35. Within that group, coastline coverage counts four times as much as a single beach or viewpoint encounter.
Timed returning walks replace distance fit with the fraction of walking time
used, weighted 50. Untargeted open walks use directness with weight 60. Nearby unverified
stops receive 40% preference credit. A score is a heuristic, not a probability.
Walks sharing at least 80% of weighted edge union are collapsed.

## Verification

```sh
.venv/bin/python -m unittest discover -v
WALK_INTEGRATION=1 .venv/bin/python -m unittest discover -v
```

The timing calculations also have independent tests. Run `node --test tests/timing.test.cjs` with Node installed. The app needs no Node runtime.

The HTTP tests use a temporary loopback port. The second command includes snapshot-dependent Watlington and Pyrton checks.
For a new data vintage inspect changes to access, parking and viewpoint links
before updating expected results.

## Sources

- [Oxfordshire extract from Geofabrik](https://download.geofabrik.de/europe/united-kingdom/england/oxfordshire.html).
  © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL.
- [OS Terrain 50](https://osdatahub.os.uk/downloads/open/Terrain50).
  Contains OS data © Crown copyright and database right 2026.

## Coastal walks

Choose **Nefyn coast · 7 km** and plan the walk, or use the preferences with another UK start. The example excludes mapped tidal sections. In the CLI use `--prefer coast beach coastal_viewpoint offroad --avoid tidal`.

- Coastal paths are ranked by the share of walking distance sampled within 250 m of a mapped shoreline. The blue line shows that shoreline. This does not establish a signed coast path or a clear view.
- Coastal viewpoints must be linked to the route and within 250 m of the shoreline. Sightlines are unknown.
- Amber marks where a path meets a mapped beach. Check actual access, signs and conditions. A nearby beach alone earns no access credit.
- Red marks sections tagged tidal on a path or node. Avoiding these sections may require a one-time map refresh. If that fails, the planner cannot apply this filter to an old map. Ordinary searches still work offline.
- The planner has no live tide information. Missing tags and incomplete mapping can hide tidal crossings. Check official local tide times for the walk and return, and read the [RNLI tide guidance](https://rnli.org/water-safety/know-the-risks/tides). Check warnings in the planner before export. A device may omit the GPX description.

## Streamlit route generator

The separate web application in `web_app.py` generates routes between an origin and a destination. Install its dependencies from `requirements.txt` and run `streamlit run web_app.py`.

## Megaliths

Choose **Megaliths** under **Prefer along the way** or make it a required
stop. The planner uses [OpenStreetMap's megalith tags](https://wiki.openstreetmap.org/wiki/Key:megalith_type)
for sites such as standing stones, stone circles and dolmens. A mapped path
can meet a site without entering it. Check local access before visiting.

Megalith searches can refresh an older regional cache. The
[Megalithic Portal](https://www.megalithic.co.uk/) remains a separate reference.
