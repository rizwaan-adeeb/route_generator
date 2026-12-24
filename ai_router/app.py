"""Small, offline, loopback-only front end. Run with python -m ai_router.app."""

import json
import threading
import webbrowser
from collections import Counter
from contextlib import closing
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import dist, isfinite
from pathlib import Path
from sqlite3 import Error as DatabaseError
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs
from zipfile import BadZipFile
from zlib import error as CompressionError

from .data import connect, locate, place_names
from .graph import project
from .planner import Planner, Request

DATA_ERRORS = (
    OSError,
    DatabaseError,
    BadZipFile,
    CompressionError,
    EOFError,
    StopIteration,
    json.JSONDecodeError,
)
DATA_HELP = (
    "Could not read the local map files. Check data/terrain.zip and data/county.sqlite. "
    "Move any damaged download aside, then run .venv/bin/python -m ai_router prepare and reopen the planner."
)

REASONS = {
    "distance": "distance range",
    "max_repeat": "repeated paths",
    "max_road_m": "continuous road walking",
    "require": "missing required stops",
    "max_ascent": "ascent",
    "max_grade": "gradient",
    "max_minutes": "walking time",
    "difficulty": "difficulty",
    "detour": "excessive detour",
}


class NoMatches(ValueError):
    def __init__(self, message, alternatives):
        super().__init__(message)
        self.alternatives = alternatives


def parse_request(body):
    values = parse_qs(body.decode("utf-8"), max_num_fields=80, errors="strict")

    def field(key, default=""):
        options = values.get(key, [default])
        if len(options) != 1:
            raise ValueError("Please enter one value per field.")
        return options[0].strip()

    def place(key):
        name = field(key)
        if not name or len(name) > 120 or not name.isprintable():
            raise ValueError("Enter a place, postcode or latitude,longitude.")
        if "," in name:
            try:
                lat, lon = map(float, name.split(","))
            except ValueError:
                raise ValueError("Enter coordinates as latitude,longitude.") from None
            if not (51.4 < lat < 52.3 and -1.9 < lon < -0.7):
                raise ValueError("Choose coordinates within Oxfordshire.")
        return name

    def number(key, low, high, default=None):
        if not field(key):
            return default
        try:
            value = float(field(key))
        except ValueError:
            value = None
        if value is None or not isfinite(value) or not low <= value <= high:
            raise ValueError(
                f"Enter a number between {low} and {high} for {key.replace('_', ' ')}."
            )
        return value

    parking = field("parking", "none")
    if parking not in ("none", "any", "free"):
        raise ValueError("Choose a parking option.")
    kind = field("kind", "circular")
    request = Request(
        start=place("start"),
        kind=kind,
        end=place("end") if kind == "point-to-point" else None,
        km=number("km", 0.5, 20),
        limit=40,
        tolerance_km=number("tolerance_km", 0.1, 3, 1),
        max_ascent=number("max_ascent", 0, 5000),
        max_minutes=number("max_minutes", 1, 1440),
        max_road_m=number("max_road_m", 0, 20000),
        parking=parking != "none",
        free_parking=parking == "free",
        radius_km=number("radius_km", 0.1, 5, 1.2),
        require=Counter(values.get("require", [])),
        prefer=tuple(values.get("prefer", [])),
        avoid=tuple(values.get("avoid", [])),
    )
    if any(n > 5 for n in request.require.values()):
        raise ValueError("Choose up to five stops of each kind.")
    request.validate()
    return request


def report(planner, body):
    request = parse_request(body)
    if request.end:
        # Bound the area before loading a dense local map on a laptop.
        with closing(connect(planner.data)) as db:
            start = project(*locate(db, request.start))
            end = project(*locate(db, request.end))
        if start == end and not request.parking:
            raise ValueError(
                "The start and finish are the same. Choose a different finish or switch to a circular walk."
            )
        if dist(start, end) > 8500 or (request.km or 0) > 12:
            raise ValueError(
                "For a point-to-point walk choose places within 8.5 km of each other and a target up to 12 km."
            )
    result = planner.plan(request)
    if not result.walks:
        frequencies = Counter(result.rejections).most_common(3)
        if frequencies:
            causes = ", ".join(
                f"{REASONS.get(k, 'another filter')} ({n})" for k, n in frequencies
            )
            limits = {"max_road_m": 20000, "max_ascent": 5000, "max_minutes": 1440}
            changes = {k: v for k, v in result.alternatives.items() if v <= limits[k]}
            tip = (
                "Each change below worked on its own for at least one candidate."
                if changes
                else "Try changing one limit or making a required stop optional."
            )
            raise NoMatches(
                f"No match among {result.searched} candidates. First failed checks included {causes}. {tip}",
                changes,
            )
        raise ValueError(
            "No route found within the search limit. Try another start or change the distance."
        )
    with TemporaryDirectory() as folder:
        return result.export(folder).read_bytes()


class WalkServer(ThreadingHTTPServer):
    def __init__(self, planner, places=()):
        super().__init__(("127.0.0.1", 0), Handler)
        self.planner = planner
        self.host = f"127.0.0.1:{self.server_port}"
        self.busy = threading.Lock()
        options = "".join(
            f'<option value="{escape(name)}"></option>' for name in places
        )
        template = Path(__file__).with_name("start.html").read_text(encoding="utf-8")
        self.home = template.replace("@@PLACES@@", options)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content, mime="text/plain"):
        payload = content if isinstance(content, bytes) else content.encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; frame-ancestors 'none'; frame-src 'self'; connect-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.reply(403, "Local requests only.")
        if self.path != "/":
            return self.reply(404, "Page unavailable.")
        self.reply(200, self.server.home, "text/html")

    def do_POST(self):
        if (
            self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != "http://" + self.server.host
        ):
            return self.reply(403, "Please reopen the local planner.")
        if self.path != "/plan":
            return self.reply(404, "Page unavailable.")
        if self.headers.get_content_type() != "application/x-www-form-urlencoded":
            return self.reply(415, "Use the planning form.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= 8192:
            return self.reply(400, "Invalid form size.")
        self.connection.settimeout(10)
        body = self.rfile.read(length)
        if len(body) != length:
            return self.reply(400, "Incomplete request.")
        if not self.server.busy.acquire(blocking=False):
            return self.reply(
                409, "A walk is already being planned. Please try again shortly."
            )
        try:
            page = report(self.server.planner, body)
        except NoMatches as exc:
            return self.reply(
                422,
                json.dumps({"message": str(exc), "alternatives": exc.alternatives}),
                "application/json",
            )
        except DATA_ERRORS:
            return self.reply(500, DATA_HELP)
        except ValueError as exc:
            return self.reply(422, str(exc))
        except RuntimeError:
            return self.reply(
                500,
                "Could not build this walk. Check the local map data or try a smaller area.",
            )
        finally:
            self.server.busy.release()
        self.reply(200, page, "text/html")


def main():
    if not all(
        Path("data", name).is_file() for name in ("terrain.zip", "county.sqlite")
    ):
        raise SystemExit(
            "Map files missing. Run python -m ai_router prepare from the project folder first."
        )

    try:
        places = place_names("data")
        planner = Planner()
        if not planner.terrain.tiles:
            raise BadZipFile("No terrain tiles in archive")
    except DATA_ERRORS as exc:
        raise SystemExit(DATA_HELP) from exc
    with WalkServer(planner, places) as server:
        url = "http://" + server.host + "/"
        print(
            f"Open {url} to plan a walk. Keep this window open. Press Control-C to stop.",
            flush=True,
        )
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
