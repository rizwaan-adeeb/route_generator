"""Standalone route cards, interactive offline vector map, elevation plot and GPX."""

import base64
import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from html import escape
from itertools import pairwise
from math import dist
from pathlib import Path

import numpy as np
from shapely.geometry import box

from .graph import PATHS
from .routing import is_road


def gpx(G, w, title):
    root = ET.Element(
        "gpx",
        version="1.1",
        creator="AI_router",
        xmlns="http://www.topografix.com/GPX/1/1",
    )
    trk = ET.SubElement(root, "trk")
    ET.SubElement(trk, "name").text = title
    ET.SubElement(trk, "desc").text = " · ".join(
        [
            f"Estimated effort {w.effort}",
            f"Terrain {w.technical}",
            *w.coastal_notes,
            *w.warnings,
        ]
    )
    seg = ET.SubElement(trk, "trkseg")
    d, z = w.profile
    walked = 0
    for i, n in enumerate(w.path):
        if i:
            walked += G[w.path[i - 1]][n]["length"]
        p = ET.SubElement(
            seg, "trkpt", lat=str(G.nodes[n]["y"]), lon=str(G.nodes[n]["x"])
        )
        if z is not None:
            ET.SubElement(p, "ele").text = f"{np.interp(walked, d, z):.1f}"
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def chart(w):
    d, z = w.profile
    if z is None:
        return "<p>Terrain unavailable</p>"
    lo, hi = int(min(z) // 10) * 10, int(max(z) // 10 + 1) * 10
    points = " ".join(
        f"{50 + 440 * x / d[-1]:.1f},{98 - 82 * (y - lo) / (hi - lo):.1f}"
        for x, y in zip(d, z)
    )
    return f'''<svg viewBox="0 0 510 124" class="chart" role="img" aria-label="Elevation from {min(z):.0f} to {max(z):.0f} metres">
    <path d="M50 16H490M50 98H490" stroke="#b9cec3" stroke-dasharray="4 4"/>
    <polygon points="50,98 {points} 490,98" fill="#d3e9cc"/>
    <polyline points="{points}" fill="none" stroke="#217653" stroke-width="2.3"/>
    <text x="0" y="21">{hi} m</text><text x="0" y="99">{lo} m</text>
    <text x="50" y="119">0</text><text x="490" y="119" text-anchor="end">{w.km:.2f} km</text></svg>'''


def reverse_loop(w):
    """Keep each terrain sample attached to the same point on the path."""
    d, z = w.profile
    return replace(
        w, path=w.path[::-1], profile=(d[-1] - d[::-1], None if z is None else z[::-1])
    )


def final_climb(w):
    """Ascent after the two-thirds mark, interpolating across its boundary."""
    d, z = w.profile
    if z is None:
        return None
    cut = d[-1] * 2 / 3
    heights = np.r_[np.interp(cut, d, z), z[d > cut]]
    return float(np.maximum(np.diff(heights), 0).sum())


def arrivals(G, w, *, again=None):
    """Compute first encounters afresh for each direction, including repeated nodes."""
    first = {w.path[0]: 0.0}
    distance = 0.0
    for u, v in pairwise(w.path):
        distance += G[u][v]["length"]
        if again is not None and v in first:
            again.setdefault(v, []).append(distance / 1000)
        first.setdefault(v, distance / 1000)
    return sorted(((first[s.node], i) for i, s in enumerate(w.stops)))


def direction_picker(walks, visits):
    if len(walks) == 1:
        return ""
    buttons = []
    for i, w in enumerate(walks):
        climb = final_climb(w)
        details = []
        if climb is not None:
            details.append(f"{climb:.0f} m up in last third")
        for km, idx in visits[i]:
            s = w.stops[idx]
            if s.linked and s.kind == "viewpoint":
                details.append(f"First viewpoint at {km:.1f} km")
                break
        label = "Reverse" if i else "Original"
        buttons.append(
            f'<button aria-pressed="{str(not i).lower()}" onclick="chooseDirection(this,{i})">{label}<span>{"<br>".join(details)}</span></button>'
        )
    return (
        '<h3>Which way round?</h3><div class="directions" role="group" aria-label="Loop direction">'
        + "".join(buttons)
        + "</div>"
    )


def stop_text(s):
    label = escape(s.name)
    if s.name.lower() != s.kind.replace("_", " "):
        label += " · " + s.kind.replace("_", " ")
    if s.kind == "viewpoint" and s.coastal:
        label += " · coastal viewpoint"
    note = (
        "on route" if s.linked else f"nearby · {s.offset:.0f} m gap · access unverified"
    )
    return label, note


def itinerary(walk, visits, again=None):
    """Attach unrounded distance and positive climb for first and later encounters."""
    d, z = walk.profile
    # Interpolating the cumulative ascent charges only the uphill part of a
    # partially traversed segment. Downhill segments have zero additional cost.
    climb = None if z is None else np.r_[0, np.cumsum(np.maximum(np.diff(z), 0))]
    halfway = []
    if climb is not None:
        for speed in (3, 4, 5, 6):
            minutes = d * (0.06 / speed) + climb / 10
            halfway.append(str(np.interp(minutes[-1] / 2, minutes, d) / 1000))
    items = []
    for number, (km, idx) in enumerate(visits, 1):
        stop = walk.stops[idx]
        label, note = stop_text(stop)
        kind = stop.kind if stop.linked and stop.offset <= 40 else ""
        up = "" if climb is None else np.interp(km * 1000, d, climb)
        later = ""
        if kind and climb is not None and again and stop.node in again:
            distances = again[stop.node]
            ups = np.interp(np.multiply(distances, 1000), d, climb)
            pairs = json.dumps(
                list(zip(distances, ups.tolist())), separators=(",", ":")
            )
            later = f' data-again="{pairs}"'
        items.append(
            f'<li data-km="{km}" data-up="{up}" data-kind="{escape(kind)}" data-name="{escape(stop.name)}"{later}>'
            f'<b>{number}</b><div>{label}<small>{km:.1f} km · {note}<span class="eta"></span></small></div></li>'
        )
    return "".join(items) or "No mapped stops found.", ",".join(halfway)


def map_svg(result, w, visits):
    area = result.area
    G = area.G
    coords = np.array([G.nodes[n]["xy"] for n in w.path])
    x, y = (coords.min(0) + coords.max(0)) / 2
    scale = min(690 / max(1, np.ptp(coords[:, 0])), 520 / max(1, np.ptp(coords[:, 1])))
    frame = box(x - 430 / scale, y - 340 / scale, x + 430 / scale, y + 340 / scale)

    def xy(point):
        a, b = point
        return f"{400 + (a - x) * scale:.1f},{315 - (b - y) * scale:.1f}"

    def line(points):
        return "M" + "L".join(map(xy, points))

    out = [
        '<svg class="map" viewBox="0 0 800 630" aria-label="Interactive walking route"><g>'
    ]
    for name, colour in [
        ("urban", "#e5ded2"),
        ("countryside", "#ebeccf"),
        ("woodland", "#c5ddbe"),
        ("water", "#9bcbdc"),
        ("beach", "#f4d998"),
        ("coast", "#167b99"),
    ]:
        for shape in area.land.get(name, ()):
            if not frame.intersects(shape):
                continue
            s = shape.simplify(2 / scale)
            if s.geom_type == "Polygon":
                out.append(f'<path d="{line(s.exterior.coords)}Z" fill="{colour}"/>')
            elif name in ("water", "coast", "beach"):
                out.append(
                    f'<path d="{line(s.coords)}" stroke="{colour}" stroke-width="2" fill="none"/>'
                )
    ways = {True: [], False: []}
    for u, v, e in G.edges(data=True):
        a, b = G.nodes[u]["xy"], G.nodes[v]["xy"]
        if abs(a[0] - x) < 450 / scale and abs(a[1] - y) < 360 / scale:
            ways[e["highway"] in PATHS].append("M" + xy(a) + "L" + xy(b))
    out.append(
        f'<path d="{"".join(ways[False])}" stroke="#fff" stroke-width="3" fill="none"/>'
    )
    out.append(
        f'<path d="{"".join(ways[True])}" stroke="#a3af98" stroke-width="1.2" stroke-dasharray="3 3" fill="none"/>'
    )
    for name, p in area.labels:
        if abs(p[0] - x) < 380 / scale and abs(p[1] - y) < 300 / scale:
            out.append(
                f'<text transform="translate({xy(p)})" text-anchor="middle" class="town">{escape(name)}</text>'
            )
    for col, width in [("#fff", 10), ("#126549", 6)]:
        route_class = ' class="route-line"' if col == "#126549" else ""
        out.append(
            f'<path{route_class} d="{line(coords)}" stroke="{col}" stroke-width="{width}" stroke-linejoin="round" fill="none" vector-effect="non-scaling-stroke"/>'
        )
    roads = "".join(
        line(coords[i : i + 2])
        for i, (u, v) in enumerate(pairwise(w.path))
        if is_road(G[u][v])
    )
    if roads:
        out.append(
            f'<path d="{roads}" stroke="#74478b" stroke-width="6" stroke-linecap="round" fill="none" vector-effect="non-scaling-stroke"/>'
        )
    for key, colour in (("beach_contact", "#a86200"), ("tidal", "#c32d19")):
        segments = "".join(
            line(coords[i : i + 2])
            for i, (u, v) in enumerate(pairwise(w.path))
            if G[u][v].get(key)
        )
        if segments:
            out.append(
                f'<path d="{segments}" stroke="{colour}" stroke-width="7" stroke-linecap="round" fill="none" vector-effect="non-scaling-stroke"/>'
            )
    if result.request.kind != "out-and-back":
        # Draw arrows along the actual edges and skip ambiguous retraced portions.
        edges = list(pairwise(w.path))
        directed = set(edges)
        deltas = np.diff(coords, axis=0)
        eligible = np.array([(v, u) not in directed for u, v in edges])
        distances = np.r_[0, np.cumsum(np.linalg.norm(deltas, axis=1) * eligible)]
        positions = np.arange(0.05, 1, 0.1) * distances[-1] if distances[-1] else ()
        for pos in positions:
            j = np.searchsorted(distances, pos, side="right") - 1
            dx, dy = deltas[j]
            point = coords[j] + deltas[j] * (pos - distances[j]) / (
                distances[j + 1] - distances[j]
            )
            angle = np.degrees(np.arctan2(-dy, dx))
            out.append(
                f'<g transform="translate({xy(point)}) rotate({angle:.1f})"><path class="arrow" d="M-5 -6L5 0L-5 6Z" fill="white" stroke="#153f34" stroke-width="1.6"/></g>'
            )
    numbers = [{idx: i for i, (_, idx) in enumerate(order, 1)} for order in visits]
    used = [coords[0], coords[-1]]

    # Keep clustered markers legible at the initial zoom, with leader lines.
    def marker(point):
        centre = np.array([x, y])
        # Nearby sites may sit beyond the fitted route. Keep their number in
        # view and let the leader line point to the actual mapped location.
        inset = np.array([378, 293]) / scale
        anchor = np.clip(point, centre - inset, centre + inset)
        for radius in (0, 32, 52, 76, 100, 135, 175, 210):
            for angle in np.arange(12) * np.pi / 6:
                candidate = anchor + radius / scale * np.array(
                    [np.cos(angle), np.sin(angle)]
                )
                if np.any(np.abs(candidate - centre) > inset):
                    continue
                if all(dist(candidate, q) * scale > 29 for q in used):
                    used.append(candidate)
                    return candidate
        return anchor

    for idx, s in enumerate(w.stops):
        label, note = stop_text(s)
        pin = marker(s.xy)
        if dist(s.xy, pin) > 0:
            out.append(
                f'<path d="{line([s.xy, pin])}" stroke="#7b472f" stroke-width="1.5"/>'
            )
        pin_numbers = "".join(
            f'<text class="way{i}" y="5">{order[idx]}</text>'
            for i, order in enumerate(numbers)
        )
        if not s.linked:
            out.append(
                f'<path d="{line([G.nodes[s.node]["xy"], s.xy])}" stroke="#ab6529" stroke-dasharray="2 2"/>'
            )
        out.append(
            f'<g transform="translate({xy(pin)})" class="pin"><title>{label} · {note}</title><circle r="12" fill="#b55225"/>{pin_numbers}</g>'
        )
    if result.offsets:
        for p, a in zip(
            result.requested[int(bool(w.parking)) :],
            [coords[-1]] if w.parking else [coords[0], coords[-1]],
        ):
            out.append(
                f'<path d="{line([p, a])}" stroke="#555" stroke-dasharray="3 3"/><circle transform="translate({xy(p)})" r="4" fill="white" stroke="#192f27"/>'
            )
    for p, s in [(coords[0], "P" if w.parking else "S")] + (
        [(coords[-1], "F")] if w.path[-1] != w.path[0] else []
    ):
        out.append(
            f'<g transform="translate({xy(p)})" class="pin"><circle r="15" fill="#153f34"/><text y="5">{s}</text></g>'
        )
    out.append("</g></svg>")
    return "".join(out)


def export(result, folder):
    folder.mkdir(exist_ok=True, parents=True)
    r = result.request
    title = str(r.start) + (f" to {r.end}" if r.end else "")
    tabs = []
    panels = []
    for i, w in enumerate(result.walks, 1):
        walks = [w]
        if r.kind == "circular":
            walks.append(reverse_loop(w))
        repeats = [{} for _ in walks]
        visits = [
            arrivals(result.area.G, walk, again=repeats[way])
            for way, walk in enumerate(walks)
        ]
        svg = map_svg(result, w, visits)
        directions = direction_picker(walks, visits)
        charts = []
        itineraries = []
        for way, walk in enumerate(walks):
            suffix = "-reverse" if way else ""
            # Distinguish local files without copying a postcode or search into GPX.
            nodes = ",".join(map(str, walk.path)).encode()
            tag = hashlib.blake2s(nodes, digest_size=2).hexdigest()
            course = f"W{i}{'R' if way else 'F'} {walk.km:.1f}km {tag}"
            raw = gpx(result.area.G, walk, course)
            fname = f"walk-{i}{suffix}.gpx"
            (folder / fname).write_bytes(raw)
            data = base64.b64encode(raw).decode()
            track_id = hashlib.sha256(raw).hexdigest()
            charts.append(f'<div class="way{way}">{chart(walk)}</div>')
            items, halfway = itinerary(walk, visits[way], repeats[way])
            text = "Download reverse GPX" if way else "Download GPX"
            itineraries.append(
                f'<div class="way{way}" data-half="{halfway}"><ol>{items}</ol><a data-track="{track_id}" data-course="{course}" download="{fname}" href="data:application/gpx+xml;base64,{data}">{text} ↓</a></div>'
            )
        ascent = f"{w.ascent:.0f} m up" if w.ascent is not None else "Ascent unknown"
        duration = ""
        if r.total_minutes:
            total = int(w.minutes) + r.break_minutes
            duration = f'<span class="duration">{total} min total · {r.total_minutes - total} min spare</span>'
        shore = []
        missing = []
        if "coast" in r.prefer:
            shore.append(f"{w.landscape.get('coast', 0):.0%} coastal")
        for key, metric, label in (
            ("beach", "beach_contact", "beach contact"),
            ("coastal_viewpoint", "coastal_viewpoint", "coastal viewpoint"),
        ):
            if key in r.prefer:
                (shore if w.landscape.get(metric) else missing).append(label)
        shore_line = "<span>" + " · ".join(shore) + "</span>" if shore else ""
        unmet = (
            "<p>No mapped " + " or ".join(missing) + " on this walk.</p>"
            if missing
            else ""
        )
        role = f"<span><strong>{escape(w.role)}</strong></span>" if w.role else ""
        tabs.append(
            f'<button onclick="showWalk({i - 1})">Walk {i} · {w.km:.2f} km'
            f"{role}<span>{w.difficulty.capitalize()} · {ascent} · longest road {w.longest_road_m:.0f} m</span>"
            f'{shore_line}{duration}<span class="finish" hidden></span></button>'
        )
        start = result.area.G.nodes[w.path[0]]
        info = f"Start at {start['y']:.5f}, {start['x']:.5f}"
        if w.parking:
            s = w.parking
            fee = {"yes": "fee applies", "no": "mapped free"}.get(
                s.tags.get("fee"), "fee unknown"
            )
            info = (
                f"{escape(s.name)} · {fee} · {dist(result.requested[0], s.xy) / 1000:.2f} km from search centre<br>"
                + info
            )
        if result.offsets:
            info += "<br>Path snap distances · " + ", ".join(
                f"{x:.0f} m" for x in result.offsets
            )
        stats = [
            (f"{w.km:.2f}", "km"),
            (f"{w.ascent:.0f} m" if w.ascent is not None else "—", "ascent"),
            (f"{w.minutes:.0f} min" if w.minutes is not None else "—", "walking"),
            (f"{w.repeat:.0%}", "repeated"),
        ]
        facts = "".join(
            f'<div><strong class="{b}">{a}</strong><small>{b}</small></div>'
            for a, b in stats
        )
        surfaces = " · ".join(
            f"{escape(k)} {v:.0%}"
            for k, v in sorted(w.surfaces.items(), key=lambda kv: -kv[1])
            if v >= 0.005
        )
        checks = " · ".join(map(escape, w.warnings))
        if checks:
            checks = f'<p class="caution"><strong>Route checks</strong><br>{checks}</p>'
        coast = list(map(escape, w.coastal_notes))
        if w.landscape.get("beach_contact"):
            coast.insert(0, "Amber marks possible beach access. Check signs.")
        if w.landscape.get("tidal"):
            coast.insert(0, "Red marks mapped tidal sections.")
        caution = '<p class="caution">' + " ".join(coast) + "</p>" if coast else ""
        detail = (
            f"{w.descent:.0f} m descent · {w.grade:.1f}% peak estimated grade"
            if w.grade is not None
            else ""
        )
        up = "" if w.ascent is None else w.ascent
        path_key = min(w.path, w.path[::-1]) if r.kind == "circular" else w.path
        fingerprint = hashlib.sha256(",".join(map(str, path_key)).encode()).hexdigest()
        panels.append(f"""<section data-km="{w.km}" data-up="{up}"><div data-path="{fingerprint}"><div class="canvas">{svg}</div><div class="controls"><button aria-label="Zoom in" onclick="zoom(1.35)">+</button><button aria-label="Zoom out" onclick="zoom(.74)">−</button><button onclick="resetMap()">Fit</button><div class="north">↑ N</div></div>
        <p class="road"><span></span>Mapped roads · {w.road_km:.2f} km total · longest stretch {w.longest_road_m:.0f} m</p>
        <p>{info}</p><small>Drag to pan · P parking · S start · F finish · numbers mark stops</small></div>
        <aside><div class="eyebrow">{w.difficulty} &nbsp; / &nbsp; {w.score:.0%} match</div>
        <div class="stats">{facts}</div><p>{" · ".join(w.reasons)}</p>
        <p>Physical effort <strong>{w.effort}</strong> · Terrain <strong>{w.technical}</strong></p>
        <small>Estimates use time, ascent, mapped path tags and slopes in both directions. Check local conditions and access.</small>
        {unmet}{caution}{checks}{directions}<h3>Elevation</h3>{"".join(charts)}<small>{detail}</small>
        <h3>Underfoot</h3><p>{surfaces}</p>
        <h3>Along the way</h3>{"".join(itineraries)}</aside></section>""")
    template = Path(__file__).with_name("map.html").read_text()
    values = {
        "TIMING": Path(__file__).with_name("timing.js").read_text(encoding="utf-8"),
        "TITLE": escape(title),
        "KIND": r.kind,
        "BUDGET": str(r.total_minutes or ""),
        "SPEED": str(r.speed_kmh),
        "BREAK": str(r.break_minutes if r.total_minutes else 20),
        "SEARCH": (
            f'<p class="searchTime">Search · {r.total_minutes} min available · {r.speed_kmh} km/h on flat ground · '
            + (f"{r.break_minutes} min break" if r.break_minutes else "no break")
            + "</p>"
            if r.total_minutes
            else ""
        ),
        "TABS": "".join(tabs),
        "PANELS": "".join(panels),
        "DATE": escape(result.area.stamp[:10]),
        "COUNT": str(result.searched),
        "SOURCE": "Overpass"
        if getattr(result.area, "downloaded", False)
        else "Geofabrik",
        "TERRAIN": (
            "Mapzen Terrain Tiles on AWS · EU-DEM produced using Copernicus data and information funded by the European Union. © Environment Agency copyright and/or database right 2015. All rights reserved. GMTED2010 and SRTM courtesy of USGS. ETOPO1 courtesy of NOAA."
            if getattr(result.area, "northern", False)
            else "Contains OS data © Crown copyright and database right 2026."
        ),
    }
    import re

    report = re.sub(r"@@([A-Z]+)@@", lambda m: values[m[1]], template)
    path = folder / "walks.html"
    path.write_text(report, encoding="utf-8")
    return path
