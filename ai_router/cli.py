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
    walk.add_argument("--km", type=float, help="Target distance in km")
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
    except (ValueError, FileNotFoundError) as exc:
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
        print(f"{i}. {w.summary()}")
    print(result.export(out).resolve())


if __name__ == "__main__":
    main()
