"""Northern Ireland heights from cached Mapzen Skadi 1 arc-second HGT tiles."""

import gzip
import io
import zlib
from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import requests

from .graph import unproject

_SIDE = 3601
_LIMIT = 32 * 1024 * 1024
_BASE = "https://s3.amazonaws.com/elevation-tiles-prod/skadi"


def _grid(data):
    size = 2 * _SIDE * _SIDE
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as source:
        raw = source.read(size + 1)
    if len(raw) != size:
        raise ValueError("Incomplete elevation tile")
    return np.frombuffer(raw, dtype=">i2").reshape(_SIDE, _SIDE)


def _download(url):
    data = bytearray()
    with requests.get(url, stream=True, timeout=(5, 30)) as response:
        response.raise_for_status()
        for block in response.iter_content(128 * 1024):
            if len(data) + len(block) > _LIMIT:
                raise ValueError("Oversized elevation tile")
            data.extend(block)
    return data


class NorthernTerrain:
    """Keep failed tiles out of repeat requests during a single search."""

    def __init__(self, root):
        self.tile = lru_cache(maxsize=4)(partial(self._load, Path(root) / "skadi"))

    @staticmethod
    def _load(folder, west, south):
        if not (-9 <= west <= -6 and 53 <= south <= 55):
            return None
        name = f"N{south}W{-west:03d}.hgt.gz"
        path = folder / name
        errors = (OSError, EOFError, zlib.error, ValueError)
        try:
            if path.stat().st_size <= _LIMIT:
                return _grid(path.read_bytes())
        except errors:
            pass
        try:
            data = _download(f"{_BASE}/N{south}/{name}")
            grid = _grid(data)
            folder.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=folder) as staging:
                tmp = Path(staging) / name
                tmp.write_bytes(data)
                tmp.replace(path)
            return grid
        except errors:
            return None

    def heights(self, xy):
        # HGT rows run north to south. Neighbouring tiles share border samples.
        lon, lat = unproject(*np.asarray(xy).T)
        lon, lat = np.asarray(lon), np.asarray(lat)
        result = np.full(len(lon), np.nan)
        x, y = np.floor(lon).astype(int), np.floor(lat).astype(int)
        for west, south in set(zip(x, y)):
            grid = self.tile(west, south)
            if grid is None:
                continue
            mask = (x == west) & (y == south)
            col = (lon[mask] - west) * (_SIDE - 1)
            row = (south + 1 - lat[mask]) * (_SIDE - 1)
            i, j = np.minimum(row.astype(int), _SIDE - 2), col.astype(int)
            dy, dx = row - i, col - j
            h = np.zeros(len(i))
            for a, wy in enumerate((1 - dy, dy)):
                for b, wx in enumerate((1 - dx, dx)):
                    z = grid[i + a, j + b]
                    weight = wx * wy
                    h += np.where((weight > 0) & (z == -32768), np.nan, z * weight)
            result[mask] = h
        return result
