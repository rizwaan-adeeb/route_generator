"""Bilinear sampling of OS Terrain 50 at 25 m intervals, including tile seams."""

import io
import re
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d


def tile_name(e, n):
    # National Grid 100 km grid letters, excluding I.
    alphabet = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
    col, row = e // 10, n // 10
    a = (19 - row) - (19 - row) % 5 + (col + 10) // 5
    b = (19 - row) % 5 * 5 + col % 5
    return f"{alphabet[a]}{alphabet[b]}{e % 10}{n % 10}"


class Terrain:
    def __init__(self, folder):
        self.tile = lru_cache(maxsize=36)(self._tile)
        self.archive = zipfile.ZipFile(Path(folder) / "terrain.zip")
        self.tiles = {
            m[1].upper(): name
            for name in self.archive.namelist()
            if (m := re.search(r"/([a-zA-Z]{2}\d\d)_.*\.zip$", name))
        }

    def _tile(self, e, n):
        key = tile_name(e, n)
        if key not in self.tiles:
            return np.full((200, 200), np.nan)
        with (
            zipfile.ZipFile(io.BytesIO(self.archive.read(self.tiles[key]))) as f,
            f.open(next(x for x in f.namelist() if x.lower().endswith(".asc"))) as data,
        ):
            grid = np.loadtxt(data, skiprows=5)[::-1]
        grid[grid <= -9999] = np.nan
        return grid

    def heights(self, xy):
        pos = np.array(xy) / 50 - 0.5
        ix = np.floor(pos).astype(int)
        fx, fy = (pos - ix).T

        def corner(i, j):
            return np.fromiter(
                (
                    self.tile(int(x // 200), int(y // 200))[y % 200, x % 200]
                    for x, y in ix + [i, j]
                ),
                float,
            )

        return (corner(0, 0) * (1 - fx) + corner(1, 0) * fx) * (1 - fy) + (
            corner(0, 1) * (1 - fx) + corner(1, 1) * fx
        ) * fy


def profile(xy, terrain):
    xy = np.asarray(xy)
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    d = np.linspace(0, distances[-1], max(2, int(np.ceil(distances[-1] / 25)) + 1))
    points = np.column_stack([np.interp(d, distances, c) for c in xy.T])
    heights = terrain.heights(points)
    if not np.isfinite(heights).all():
        return d, None, None, None, None
    if np.array_equal(xy[0], xy[-1]):
        # Smooth through the loop seam and keep the same elevation on return.
        z = gaussian_filter1d(heights[:-1], sigma=1, mode="wrap")
        z = np.r_[z, z[0]]
    else:
        z = gaussian_filter1d(heights, sigma=1, mode="nearest")
    dh = np.diff(z)
    grade = np.max(abs(dh)) * 100 / (d[1] - d[0]) if d[-1] else 0
    return d, z, float(dh.clip(min=0).sum()), float(-dh.clip(max=0).sum()), float(grade)
