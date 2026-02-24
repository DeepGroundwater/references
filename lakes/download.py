"""Download HydroLAKES shapefiles from hydrosheds.org.

Downloads pour-point and/or polygon shapefiles and extracts them to the
repository ``data/raw/`` directory.

Usage
-----
    python -m lakes.download                # both points and polygons
    python -m lakes.download --points-only  # pour-points only  (~80 MB)
    python -m lakes.download --polys-only   # polygons only     (~820 MB)
"""

from __future__ import annotations

import argparse
import logging
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from . import HYDROLAKES_POINTS_URL, HYDROLAKES_POLYS_URL, RAW_DIR

log = logging.getLogger(__name__)


def _download(url: str, dest: Path, chunk_size: int = 8192) -> Path:
    """Download *url* to *dest* with a progress bar. Skips if file exists."""
    if dest.exists():
        log.info("Already downloaded: %s", dest.name)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s ...", url)

    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))

    with open(dest, "wb") as fh, tqdm(
        total=total, unit="B", unit_scale=True, desc=dest.name
    ) as pbar:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            fh.write(chunk)
            pbar.update(len(chunk))

    log.info("Saved to %s", dest)
    return dest


def _unzip(zip_path: Path, extract_to: Path) -> Path:
    """Extract a zip archive if not already extracted."""
    if extract_to.exists() and any(extract_to.iterdir()):
        log.info("Already extracted: %s", extract_to)
        return extract_to

    extract_to.mkdir(parents=True, exist_ok=True)
    log.info("Extracting %s ...", zip_path.name)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)

    log.info("Extracted to %s", extract_to)
    return extract_to


def download_points(raw_dir: Path = RAW_DIR) -> Path:
    """Download and extract HydroLAKES pour-point shapefile."""
    zp = raw_dir / "HydroLAKES_points_v10_shp.zip"
    _download(HYDROLAKES_POINTS_URL, zp)
    return _unzip(zp, raw_dir / "HydroLAKES_points_v10")


def download_polys(raw_dir: Path = RAW_DIR) -> Path:
    """Download and extract HydroLAKES polygon shapefile."""
    zp = raw_dir / "HydroLAKES_polys_v10_shp.zip"
    _download(HYDROLAKES_POLYS_URL, zp)
    return _unzip(zp, raw_dir / "HydroLAKES_polys_v10")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download HydroLAKES data")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--points-only", action="store_true", help="Pour-points only (~80 MB)")
    group.add_argument("--polys-only", action="store_true", help="Polygons only (~820 MB)")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    if args.points_only:
        download_points()
    elif args.polys_only:
        download_polys()
    else:
        download_points()
        download_polys()

    log.info("Download complete.")


if __name__ == "__main__":
    main()
