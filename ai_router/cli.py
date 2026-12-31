"""Command line entry point for local data preparation and walking searches."""

import argparse
from collections import Counter
from pathlib import Path

from .data import fetch, index
from .graph import POIS
from .planner import AVOIDS, SETTINGS, Planner, Request


def main():
    parser = argparse.ArgumentParser(prog="walk")
    parser.add_argument("--data", default="data", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser(
        "prepare", help="Download missing files and rebuild the local index"
    )
    walk = actions.add_parser("plan", help="Generate walks and export HTML and GPX")
    walk.add_argument("start", help="Place name, postcode or latitude,longitude")
    walk.add_argument(
        "--kind",
        choices=["circular", "point-to-point", "out-and-back"],
        default="circular",
    )
    walk.add_argument("--end", help="Point-to-point destination")
    target = walk.add_mutually_exclusive_group()
    target.add_argument("--km", type=float, help="Target distance in km")
    target.add_argument(
        "--total-minutes",
        type=int,
        help="Time available including a break (15–480 min)",
    )
    walk.add_argument(
        "--speed-kmh",
        type=int,
        default=5,
        choices=(3, 4, 5, 6),
        help="Flat walking speed for a timed search",
    )
    walk.add_argument(
        "--break-minutes",
        type=int,
        default=0,
        choices=(0, 10, 20, 30, 45, 60),
        help="Reserve this pause from the total minutes",
    )
    walk.add_argument("--tolerance-km", type=float, default=1)
    walk.add_argument("--parking", action="store_true")
    walk.add_argument("--free-parking", action="store_true")
    walk.add_argument(
        "--radius-km",
        type=float,
        default=2.5,
        help="Search for parking within this radius",
    )
    walk.add_argument("--max-ascent", type=float, help="Metres")
    walk.add_argument(
        "--max-grade", type=float, help="Absolute gradient in percent, estimated"
    )
    walk.add_argument(
        "--max-road-m", type=float, help="Maximum continuous road walking in metres"
    )
    walk.add_argument("--max-minutes", type=float)
    walk.add_argument("--max-repeat", type=float, default=0.2)
    walk.add_argument("--difficulty", choices=["easy", "moderate", "hard"])
    walk.add_argument(
        "--require",
        choices=sorted(POIS - {"parking"}),
        action="append",
        default=[],
        help="Repeat to require multiple stops",
    )
    walk.add_argument("--prefer", choices=sorted(POIS | SETTINGS), nargs="+")
    walk.add_argument("--avoid", choices=sorted(AVOIDS), nargs="+", default=[])
    walk.add_argument("--limit", type=int, default=80, help="Candidates per start")
    walk.add_argument("--seed", type=int, default=0)
    walk.add_argument("--output", type=Path, default=Path("outputs"))
    args = vars(parser.parse_args())
    folder = args.pop("data")
    if args.pop("action") == "prepare":
        fetch(folder)
        index(folder)
        print("Ready:", folder)
        return
    out = args.pop("output")
    args["require"] = Counter(args["require"])
    if args["prefer"] is None:
        del args["prefer"]
    try:
        result = Planner(folder).plan(Request(**args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not result.walks:
        reasons = ", ".join(
            f"{k}: {n}" for k, n in Counter(result.rejections).most_common(3)
        )
        parser.exit(
            1,
            f"No match found within the search limit ({result.searched} candidates checked). {reasons}\n",
        )
    for i, w in enumerate(result.walks, 1):
        timing = ""
        if result.request.total_minutes:
            total = int(w.minutes) + result.request.break_minutes
            timing = f" · {total} min including break · {result.request.total_minutes - total} min spare"
        role = f"{w.role} · " if w.role else ""
        print(f"{i}. {role}{w.summary()}{timing}")
        print(f"    Physical effort {w.effort} · Terrain {w.technical}")
        for warning in (*w.coastal_notes, *w.warnings):
            print("   ", warning)
    print(result.export(out).resolve())


if __name__ == "__main__":
    main()
