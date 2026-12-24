"""Standalone route cards, interactive offline vector map, elevation plot and GPX."""

import base64
import xml.etree.ElementTree as ET
from html import escape
from itertools import pairwise
from math import dist
from pathlib import Path

import numpy as np
from shapely.geometry import box

from .graph import PATHS


def gpx(G, w, title):
    root = ET.Element(
        "gpx",
        version="1.1",
        creator="AI_router",
        xmlns="http://www.topografix.com/GPX/1/1",
    )
    trk = ET.SubElement(root, "trk")
    ET.SubElement(trk, "name").text = title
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


def map_svg(result, w):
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
    ]:
        for shape in area.land.get(name, ()):
            if not frame.intersects(shape):
                continue
            s = shape.simplify(2 / scale)
            if s.geom_type == "Polygon":
                out.append(f'<path d="{line(s.exterior.coords)}Z" fill="{colour}"/>')
            elif name == "water":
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
        out.append(
            f'<path d="{line(coords)}" stroke="{col}" stroke-width="{width}" stroke-linejoin="round" fill="none" vector-effect="non-scaling-stroke"/>'
        )
    stops = sorted(w.stops, key=lambda s: w.path.index(s.node))
    items = []
    used = [coords[0], coords[-1]]

    # Keep clustered markers legible at the initial zoom, with leader lines.
    def marker(point):
        for radius in (0, 32, 52, 76, 100, 135):
            for angle in np.arange(12) * np.pi / 6:
                candidate = point + radius / scale * np.array(
                    [np.cos(angle), np.sin(angle)]
                )
                if all(dist(candidate, q) * scale > 29 for q in used):
                    used.append(candidate)
                    return candidate
        return point

    for i, s in enumerate(stops, 1):
        label = escape(s.name)
        pin = marker(s.xy)
        if dist(s.xy, pin) > 0:
            out.append(
                f'<path d="{line([s.xy, pin])}" stroke="#7b472f" stroke-width="1.5"/>'
            )
        note = (
            "on route"
            if s.linked
            else f"nearby · {s.offset:.0f} m gap · access unverified"
        )
        km = (
            sum(
                G[a][b]["length"]
                for a, b in pairwise(w.path[: w.path.index(s.node) + 1])
            )
            / 1000
        )
        if s.name.lower() != s.kind.replace("_", " "):
            label += " · " + s.kind.replace("_", " ")
        items.append(
            f"<li><b>{i}</b><div>{label}<small>{km:.1f} km · {note}</small></div></li>"
        )
        if not s.linked:
            out.append(
                f'<path d="{line([G.nodes[s.node]["xy"], s.xy])}" stroke="#ab6529" stroke-dasharray="2 2"/>'
            )
        out.append(
            f'<g transform="translate({xy(pin)})" class="pin"><title>{label} · {note}</title><circle r="12" fill="#b55225"/><text y="5">{i}</text></g>'
        )
    if not w.parking:
        for p, a in zip(result.requested, [coords[0], coords[-1]]):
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
    return "".join(out), "".join(items)


def export(result, folder):
    folder.mkdir(exist_ok=True, parents=True)
    r = result.request
    title = str(r.start) + (f" to {r.end}" if r.end else "")
    tabs = []
    panels = []
    for i, w in enumerate(result.walks, 1):
        raw = gpx(result.area.G, w, f"{title} · Walk {i}")
        fname = f"walk-{i}.gpx"
        (folder / fname).write_bytes(raw)
        data = base64.b64encode(raw).decode()
        svg, stops = map_svg(result, w)
        tabs.append(
            f'<button onclick="showWalk({i - 1})">Walk {i} &nbsp; {w.km:.2f} km</button>'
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
            f"<div><strong>{a}</strong><small>{b}</small></div>" for a, b in stats
        )
        surfaces = " · ".join(
            f"{escape(k)} {v:.0%}"
            for k, v in sorted(w.surfaces.items(), key=lambda kv: -kv[1])
            if v >= 0.005
        )
        note = " · ".join(map(escape, w.warnings))
        detail = (
            f"{w.descent:.0f} m descent · {w.grade:.1f}% peak estimated grade"
            if w.grade is not None
            else ""
        )
        panels.append(f'''<section><div><div class="canvas">{svg}<div class="controls"><button onclick="zoom(1.35)">+</button><button onclick="zoom(.74)">−</button><button onclick="resetMap()">Fit</button></div><div class="north">↑ N</div></div>
        <p>{info}</p><small>Drag to pan · P parking · S start · F finish · numbers mark stops</small></div>
        <aside><div class="eyebrow">{w.difficulty} &nbsp; / &nbsp; {w.score:.0%} match</div>
        <div class="stats">{facts}</div><p>{" · ".join(w.reasons)}</p>
        <h3>Elevation</h3>{chart(w)}<small>{detail}</small>
        <h3>Underfoot</h3><p>{surfaces}</p><small>{note}</small>
        <h3>Along the way</h3><ol>{stops or "No mapped stops found."}</ol>
        <a download="{fname}" href="data:application/gpx+xml;base64,{data}">Download GPX ↓</a></aside></section>''')
    template = Path(__file__).with_name("map.html").read_text()
    values = {
        "TITLE": escape(title),
        "KIND": r.kind,
        "TABS": "".join(tabs),
        "PANELS": "".join(panels),
        "DATE": escape(result.area.stamp[:10]),
        "COUNT": str(result.searched),
    }
    import re

    report = re.sub(r"@@([A-Z]+)@@", lambda m: values[m[1]], template)
    path = folder / "walks.html"
    path.write_text(report, encoding="utf-8")
    return path
