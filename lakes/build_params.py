"""Build RFC-DA hydraulic parameters for HydroLAKES reservoirs.

Loads HydroLAKES pour-point data, optionally joins GRanD v1.3 dam attributes,
filters to reservoirs, computes level-pool routing parameters, and exports
to GeoPackage, CSV, and (optionally) t-route-compatible NetCDF.

Usage
-----
    python -m lakes.build_params
    python -m lakes.build_params --bbox -125 24 -66 50      # CONUS only
    python -m lakes.build_params --lake-types 2              # reservoirs only
    python -m lakes.build_params --min-area 1.0 --no-grand

Output
------
    data/processed/hydrolakes_rfc_da.gpkg
    data/processed/hydrolakes_rfc_da.csv
    data/processed/reservoir_index_hydrolakes.nc  (if xarray + netcdf4 installed)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from . import (
    A_O_DEFAULT,
    C_O_DEFAULT,
    C_W_DEFAULT,
    CRS_WGS84,
    GRAND_SHAPEFILE_NAME,
    IFD_DEFAULT,
    PROCESSED_DIR,
    RAW_DIR,
    RESERVOIR_LAKE_TYPES,
)
from ._hydraulics import populate_hydraulics, validate_hydraulics

log = logging.getLogger(__name__)

# RFC-DA output columns (exported in this order)
RFCDA_COLS = [
    "Hylak_id", "Lake_name", "Lake_type", "Grand_id",
    "Pour_long", "Pour_lat",
    "H_m", "LkArea", "WeirE", "LkMxE", "OrificeE",
    "WeirC", "WeirL", "Dam_Length", "OrificeC", "OrificeA", "ifd",
]


# ── I/O helpers ──────────────────────────────────────────────────────────────

def _find_shapefile(directory: Path) -> Path:
    """Return the first ``.shp`` file found under *directory*."""
    hits = sorted(directory.rglob("*.shp"))
    if not hits:
        raise FileNotFoundError(f"No .shp file found under {directory}")
    return hits[0]


def load_hydrolakes(raw_dir: Path = RAW_DIR, *, use_polys: bool = False) -> gpd.GeoDataFrame:
    """Load HydroLAKES v1.0 pour-points (default) or polygon geometries.

    Parameters
    ----------
    raw_dir : Path
        Directory containing the extracted HydroLAKES shapefile folders.
    use_polys : bool
        If True, load polygon geometries (~820 MB) instead of pour-points.

    Returns
    -------
    gpd.GeoDataFrame
        Full HydroLAKES dataset (1.4 M features) in EPSG:4326.
    """
    subdir = "HydroLAKES_polys_v10" if use_polys else "HydroLAKES_points_v10"
    shp = _find_shapefile(raw_dir / subdir)
    log.info("Loading %s ...", shp)
    gdf = gpd.read_file(shp)
    log.info("Loaded %s features", f"{len(gdf):,}")
    return gdf


def load_grand(raw_dir: Path = RAW_DIR) -> gpd.GeoDataFrame | None:
    """Load GRanD v1.3 dam database if the shapefile is present.

    GRanD (Global Reservoir and Dam Database) provides dam-specific
    structural attributes (height, length, purpose) that improve the
    accuracy of RFC-DA parameter estimation over HydroLAKES-only defaults.

    Parameters
    ----------
    raw_dir : Path
        Directory to search (recursively) for the GRanD shapefile.

    Returns
    -------
    gpd.GeoDataFrame or None
        GRanD dam records, or None if the shapefile is not found.
    """
    candidates = sorted(raw_dir.rglob(GRAND_SHAPEFILE_NAME))
    if not candidates:
        log.warning(
            "GRanD shapefile not found — dam-specific parameters will use "
            "HydroLAKES-only estimates.  Download GRanD v1.3 from "
            "https://www.globaldamwatch.org/grand/ and place in %s",
            raw_dir,
        )
        return None
    log.info("Loading GRanD from %s ...", candidates[0])
    gdf = gpd.read_file(candidates[0])
    log.info("Loaded %s GRanD dams", f"{len(gdf):,}")
    return gdf


def join_grand(lakes: pd.DataFrame, grand: gpd.GeoDataFrame | None) -> pd.DataFrame:
    """Left-join GRanD dam attributes to HydroLAKES via ``Grand_id``.

    Joins columns: DAM_HGT_M, DAM_LEN_M, DIS_AVG_LS, MAIN_USE, CATCH_SKM, CAP_MCM.
    HydroLAKES reservoirs with ``Grand_id == 0`` receive no GRanD data.
    """
    if grand is None:
        return lakes

    join_cols = ["GRAND_ID", "DAM_HGT_M", "DAM_LEN_M", "DIS_AVG_LS", "MAIN_USE", "CATCH_SKM", "CAP_MCM"]
    available = [c for c in join_cols if c in grand.columns]
    if "GRAND_ID" not in available:
        log.warning("GRanD missing GRAND_ID column; skipping join.")
        return lakes

    grand_sub = grand[available].rename(columns={"GRAND_ID": "Grand_id"}).copy()
    grand_sub["Grand_id"] = grand_sub["Grand_id"].astype(int)

    merged = lakes.merge(grand_sub, on="Grand_id", how="left", suffixes=("", "_grand"))
    n = merged["DAM_HGT_M"].notna().sum() if "DAM_HGT_M" in merged.columns else 0
    log.info("Joined GRanD attributes to %s reservoirs", f"{n:,}")
    return merged


def filter_reservoirs(
    gdf: gpd.GeoDataFrame,
    *,
    lake_types: tuple[int, ...] = RESERVOIR_LAKE_TYPES,
    min_area_km2: float = 0.1,
    bbox: tuple[float, float, float, float] | None = None,
) -> gpd.GeoDataFrame:
    """Filter HydroLAKES to reservoirs matching type, area, and extent criteria.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        Full HydroLAKES dataset.
    lake_types : tuple of int
        HydroLAKES ``Lake_type`` codes to retain (default: 2=Reservoir, 3=Regulated).
    min_area_km2 : float
        Minimum lake surface area in km^2 (HydroLAKES minimum is 0.1).
    bbox : tuple, optional
        (minlon, minlat, maxlon, maxlat) in WGS84 for spatial filtering.

    Returns
    -------
    gpd.GeoDataFrame
        Filtered subset.
    """
    out = gdf[gdf["Lake_type"].isin(lake_types)].copy()
    log.info("After lake-type filter: %s", f"{len(out):,}")

    out = out[out["Lake_area"] >= min_area_km2].copy()
    log.info("After area filter (>= %s km^2): %s", min_area_km2, f"{len(out):,}")

    if bbox is not None:
        minx, miny, maxx, maxy = bbox
        out = out.cx[minx:maxx, miny:maxy].copy()
        log.info("After bbox filter: %s", f"{len(out):,}")

    return out


# ── Export helpers ───────────────────────────────────────────────────────────

def _select_cols(df: pd.DataFrame, extra: list[str] | None = None) -> list[str]:
    cols = [c for c in RFCDA_COLS if c in df.columns]
    if extra:
        cols += [c for c in extra if c in df.columns and c not in cols]
    return cols


def export_gpkg(gdf: gpd.GeoDataFrame, path: Path) -> Path:
    """Write RFC-DA parameters to GeoPackage."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = _select_cols(gdf)
    out = gdf[cols + ["geometry"]].copy() if "geometry" in gdf else gdf[cols].copy()
    out.to_file(path, layer="rfc_da_hydraulics", driver="GPKG")
    log.info("Wrote %s features to %s", f"{len(out):,}", path)
    return path


def export_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write RFC-DA parameters to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = _select_cols(df)
    df[cols].to_csv(path, index=False)
    log.info("Wrote %s rows to %s", f"{len(df):,}", path)
    return path


def export_netcdf(df: pd.DataFrame, path: Path) -> Path | None:
    """Write a t-route-compatible reservoir parameter NetCDF file.

    The output schema matches the NOAA-OWP/t-route level-pool waterbody
    parameter reader (``reservoir_parameter_file``), with variable names
    from the NWM hydrofabric convention:

        lake_number, lake_area, weir_elevation, weir_coefficient,
        weir_length, dam_length, orifice_elevation, orifice_coefficient,
        orifice_area, max_water_elevation, initial_fractional_depth

    See: https://github.com/NOAA-OWP/t-route
    """
    try:
        import xarray as xr
    except ImportError:
        log.warning("Skipping NetCDF export (install xarray + netcdf4)")
        return None

    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(df)

    ds = xr.Dataset(
        {
            "lake_number": ("feature_id", df["Hylak_id"].values.astype(np.int32)),
            "lake_area": ("feature_id", (df["LkArea"] / 1e6).values.astype(np.float64)),
            "weir_elevation": ("feature_id", df["WeirE"].fillna(-9999.0).values.astype(np.float64)),
            "weir_coefficient": ("feature_id", df["WeirC"].fillna(C_W_DEFAULT).values.astype(np.float64)),
            "weir_length": ("feature_id", df["WeirL"].fillna(10.0).values.astype(np.float64)),
            "dam_length": ("feature_id", df["Dam_Length"].fillna(10.0).values.astype(np.float64)),
            "orifice_elevation": ("feature_id", df["OrificeE"].fillna(-9999.0).values.astype(np.float64)),
            "orifice_coefficient": ("feature_id", df["OrificeC"].fillna(C_O_DEFAULT).values.astype(np.float64)),
            "orifice_area": ("feature_id", df["OrificeA"].fillna(A_O_DEFAULT).values.astype(np.float64)),
            "max_water_elevation": ("feature_id", df["LkMxE"].fillna(-9999.0).values.astype(np.float64)),
            "initial_fractional_depth": ("feature_id", df["ifd"].fillna(IFD_DEFAULT).values.astype(np.float64)),
        },
        coords={"feature_id": np.arange(1, n + 1, dtype=np.int32)},
        attrs={
            "title": "HydroLAKES RFC-DA Reservoir Parameters",
            "source": "HydroLAKES v1.0 + GRanD v1.3",
            "methodology": "NOAA-OWP NHF hydrofabric (Johnson 2022), Python port",
            "conventions": "CF-1.6",
        },
    )
    ds.to_netcdf(path)
    log.info("Wrote %s reservoirs to %s", f"{n:,}", path)
    return path


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build RFC-DA parameters for HydroLAKES reservoirs")
    p.add_argument("--lake-types", type=int, nargs="+", default=[2, 3],
                    help="Lake_type values to include (default: 2 3)")
    p.add_argument("--min-area", type=float, default=0.1,
                    help="Minimum lake area in km^2 (default: 0.1)")
    p.add_argument("--bbox", type=float, nargs=4, metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"),
                    help="Bounding box in WGS84")
    p.add_argument("--no-grand", action="store_true", help="Skip GRanD join")
    p.add_argument("--use-hazard", action="store_true", help="Apply hazard adjustments")
    p.add_argument("--use-polys", action="store_true", help="Use polygon geometries")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    out_dir = args.output_dir or PROCESSED_DIR

    # 1. Load
    log.info("Loading HydroLAKES ...")
    gdf = load_hydrolakes(use_polys=args.use_polys)

    # 2. Filter
    bbox = tuple(args.bbox) if args.bbox else None
    gdf = filter_reservoirs(gdf, lake_types=tuple(args.lake_types), min_area_km2=args.min_area, bbox=bbox)
    if len(gdf) == 0:
        log.error("No reservoirs found after filtering.")
        return

    # 3. Join GRanD
    grand = None if args.no_grand else load_grand()
    gdf = join_grand(gdf, grand)

    # 4. Compute hydraulics
    log.info("Computing RFC-DA parameters ...")
    gdf = populate_hydraulics(gdf, use_grand=(grand is not None), use_hazard=args.use_hazard)

    # 5. Validate
    gdf = validate_hydraulics(gdf)
    n_flagged = (gdf["qa_flags"] != "").sum()
    log.info("QA flags: %s / %s", f"{n_flagged:,}", f"{len(gdf):,}")

    # 6. Summary
    for col in ("H_m", "LkArea", "WeirE", "LkMxE", "OrificeE", "WeirC", "WeirL", "OrificeC", "OrificeA"):
        if col in gdf.columns:
            s = gdf[col]
            log.info(
                "  %-12s  n=%7s  min=%12.2f  median=%12.2f  max=%12.2f",
                col, f"{s.notna().sum():,}", s.min(), s.median(), s.max(),
            )

    # 7. Export
    export_gpkg(gdf, out_dir / "hydrolakes_rfc_da.gpkg")
    export_csv(gdf, out_dir / "hydrolakes_rfc_da.csv")
    export_netcdf(gdf, out_dir / "reservoir_index_hydrolakes.nc")

    log.info("Done — %s reservoirs processed.", f"{len(gdf):,}")


if __name__ == "__main__":
    main()
