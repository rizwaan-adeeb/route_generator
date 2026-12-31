"""Resolve full UK postcodes only, caching successful coordinates locally."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

_POSTCODE = re.compile(r"(?:[A-Z]{1,2}[0-9][A-Z0-9]?[0-9][A-Z]{2}|GIR0AA)")


def _point(record, code):
    lon, lat = record["longitude"], record["latitude"]
    if (
        record["postcode"] != code
        or type(lon) not in (float, int)
        or type(lat) not in (float, int)
        or not (-9 <= lon <= 2 and 49 <= lat <= 61)
    ):
        raise ValueError("No usable UK coordinates.")
    return lon, lat


def postcode_key(value):
    """Return a compact key only for full UK postcode inputs."""
    if not isinstance(value, str) or not value.isascii():
        return None
    code = "".join(value.upper().split())
    return code if _POSTCODE.fullmatch(code) else None


def resolve(root, value):
    """Return (longitude, latitude), or None for place names and coordinates."""
    code = postcode_key(value)
    if not code:
        return None
    path = Path(root) / "postcodes" / (code + ".json")
    try:
        return _point(json.loads(path.read_text(encoding="utf-8")), code)
    except (OSError, ValueError, TypeError, KeyError):
        pass

    try:
        response = requests.get(
            "https://api.postcodes.io/postcodes/" + code, timeout=(5, 12)
        )
        if response.status_code == 404:
            raise ValueError(
                "Postcode not found. Check it or enter latitude,longitude."
            )
        response.raise_for_status()
    except requests.RequestException:
        raise ValueError(
            "This postcode isn’t cached. Connect to the internet and retry, "
            "or enter latitude,longitude."
        ) from None
    try:
        result = response.json()["result"]
        record = {
            "postcode": result["postcode"].replace(" ", "").upper(),
            "longitude": result["longitude"],
            "latitude": result["latitude"],
        }
        point = _point(record, code)
    except (ValueError, TypeError, KeyError, AttributeError):
        raise ValueError(
            "No usable location for this postcode. Try again or enter latitude,longitude."
        ) from None

    # Publish atomically so concurrent readers never see a partial response.
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            pending = Path(tmp) / path.name
            pending.write_text(json.dumps(record), encoding="utf-8")
            pending.replace(path)
    except OSError:
        pass  # A read-only cache need not prevent planning this walk.
    return point
