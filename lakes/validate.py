"""Validate and summarise RFC-DA parameters.

Reads the processed output and prints parameter statistics, QA flag
breakdown, and optionally generates diagnostic plots.

Usage
-----
    python -m lakes.validate
    python -m lakes.validate --plot
    python -m lakes.validate --input data/processed/hydrolakes_rfc_da.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from . import PROCESSED_DIR

log = logging.getLogger(__name__)

PARAM_COLS = ["H_m", "LkArea", "WeirE", "LkMxE", "OrificeE", "WeirC", "WeirL", "OrificeC", "OrificeA", "ifd"]


def print_summary(df: pd.DataFrame) -> None:
    """Print RFC-DA parameter summary statistics."""
    log.info("Total reservoirs: %s", f"{len(df):,}")

    if "Lake_type" in df.columns:
        type_map = {1: "Natural", 2: "Reservoir", 3: "Regulated"}
        for lt, n in df["Lake_type"].map(type_map).value_counts().items():
            log.info("  %s: %s", lt, f"{n:,}")

    hdr = f"{'Param':>12s} {'Count':>8s} {'NA':>6s} {'Min':>12s} {'P25':>12s} {'Median':>12s} {'P75':>12s} {'Max':>12s}"
    log.info("\n%s\n%s", hdr, "-" * len(hdr))

    for col in PARAM_COLS:
        if col not in df.columns:
            log.info("%12s  -- MISSING --", col)
            continue
        s = df[col]
        n_valid, n_na = s.notna().sum(), s.isna().sum()
        if n_valid:
            log.info(
                "%12s %8s %6s %12.3f %12.3f %12.3f %12.3f %12.3f",
                col, f"{n_valid:,}", f"{n_na:,}",
                s.min(), s.quantile(0.25), s.median(), s.quantile(0.75), s.max(),
            )
        else:
            log.info("%12s %8s %6s  -- all NA --", col, f"{n_valid:,}", f"{n_na:,}")


def print_qa(df: pd.DataFrame) -> None:
    """Print QA flag breakdown."""
    if "qa_flags" not in df.columns:
        return
    flagged = df[df["qa_flags"] != ""]
    log.info("\nQA flags: %s / %s reservoirs", f"{len(flagged):,}", f"{len(df):,}")
    if len(flagged) == 0:
        return
    all_flags: list[str] = []
    for row in flagged["qa_flags"]:
        all_flags.extend(row.split(";"))
    for flag, count in pd.Series(all_flags).value_counts().items():
        log.info("  %s: %s", flag, f"{count:,}")


def make_plots(df: pd.DataFrame, out_dir: Path) -> None:
    """Generate diagnostic histograms."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed; skipping plots")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    params = [
        ("H_m", "Hydraulic Height [m]"),
        ("LkArea", "Lake Area [m^2]"),
        ("WeirE", "Weir Elevation [m]"),
        ("LkMxE", "Max Pool Elevation [m]"),
        ("OrificeE", "Orifice Elevation [m]"),
        ("WeirC", "Weir Coefficient"),
        ("WeirL", "Weir Length [m]"),
        ("OrificeC", "Orifice Coefficient"),
        ("OrificeA", "Orifice Area [m^2]"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle("HydroLAKES RFC-DA Parameter Distributions", fontsize=14)
    for ax, (col, label) in zip(axes.flat, params):
        if col in df.columns:
            data = df[col].dropna()
            if len(data):
                ax.hist(data, bins=50, edgecolor="black", alpha=0.7)
                ax.set_title(f"{col} (n={len(data):,})")
                ax.set_xlabel(label)
                ax.set_ylabel("Count")
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.text(0.5, 0.5, "Missing", ha="center", va="center", transform=ax.transAxes)
    plt.tight_layout()
    path = out_dir / "parameter_distributions.png"
    plt.savefig(path, dpi=150)
    plt.close()
    log.info("Saved plot to %s", path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate RFC-DA parameters")
    p.add_argument("--input", type=Path, default=PROCESSED_DIR / "hydrolakes_rfc_da.csv")
    p.add_argument("--plot", action="store_true", help="Generate diagnostic plots")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    if not args.input.exists():
        log.error("Not found: %s — run build_params first.", args.input)
        return

    if args.input.suffix == ".gpkg":
        import geopandas as gpd
        df = gpd.read_file(args.input)
    else:
        df = pd.read_csv(args.input)

    print_summary(df)
    print_qa(df)

    if args.plot:
        make_plots(df, PROCESSED_DIR / "plots")


if __name__ == "__main__":
    main()
