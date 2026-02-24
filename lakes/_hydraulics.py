"""RFC-DA level-pool routing parameter derivation for HydroLAKES reservoirs.

Computes the weir + orifice outflow model parameters required by the
NOAA-OWP National Water Model (NWM) RFC-DA reservoir routing system.

The level-pool routing physics model a reservoir with two parallel outlet
structures (Chow et al., 1988):

    Q_weir    = WeirC * WeirL * (H - WeirE)^(3/2)
    Q_orifice = OrificeC * OrificeA * sqrt(2 * g * (H - OrificeE))
    Q_total   = Q_weir + Q_orifice

where H is the current water surface elevation.  The NWM solves this with
a modified 3rd-order Runge-Kutta scheme (see NOAA-OWP/t-route,
``src/kernel/reservoir/Level_Pool/module_levelpool.F``).

Output columns
--------------
H_m           Hydraulic height [m]
LkArea        Lake surface area [m^2]
WeirE         Weir crest elevation [m AMSL]
LkMxE         Maximum pool elevation [m AMSL]
OrificeE      Orifice invert elevation [m AMSL]
WeirC         Weir discharge coefficient [–]
WeirL         Weir crest length [m]
Dam_Length     Dam crest length (= WeirL) [m]
OrificeC      Orifice discharge coefficient [–]
OrificeA      Orifice cross-sectional area [m^2]
ifd           Initial fractional depth [–]

Provenance
----------
* NOAA-OWP/t-route level-pool kernel and RFC-DA system:
    https://github.com/NOAA-OWP/t-route
    https://github.com/NOAA-OWP/t-route/wiki/Reservoir-Routing
* NOAA-OWP NextGen Hydrofabric (nhf-builds) elevation conventions:
    https://github.com/NOAA-OWP/hydrofabric-builds/pull/1
* Lynker Cloud Native Water Resource Modeling Hydrofabric (Johnson 2022):
    http://www.hydroshare.org/resource/129787b468aa4d55ace7b124ed27dbde
* Messager, M.L. et al. (2016). Nature Communications, 7, 13603.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import (
    A_O_CONCRETE,
    A_O_DEFAULT,
    A_O_LARGE,
    A_O_MED,
    A_O_SMALL,
    C_O_DEFAULT,
    C_O_HYDROPOWER,
    C_W_DEFAULT,
    C_W_HYDROPOWER,
    CREST_FRAC,
    G,
    HAZARD_HIGH_ORFICEA_FACTOR,
    HAZARD_HIGH_ORFICEC_MIN,
    HAZARD_HIGH_WEIRL_FACTOR,
    HAZARD_SIG_ORFICEA_FACTOR,
    HAZARD_SIG_ORFICEC_MIN,
    HAZARD_SIG_WEIRL_FACTOR,
    HYDROPOWER_PURPOSES,
    IFD_DEFAULT,
    INVERT_FRAC,
    MAX_FRAC,
    MAX_ORIFICE_AREA,
    MAX_WB_FRAC,
    MIN_WEIR_LENGTH,
    SHORE_FRAC,
)

log = logging.getLogger(__name__)


def populate_hydraulics(
    df: pd.DataFrame,
    *,
    use_grand: bool = True,
    use_hazard: bool = False,
) -> pd.DataFrame:
    """Derive RFC-DA level-pool routing parameters from HydroLAKES attributes.

    Implements the parameter estimation methodology from
    the NOAA-OWP NHF hydrofabric reservoir parameterization (Johnson 2022),
    adapted for HydroLAKES attributes and augmented with the discharge-based
    orifice area back-calculation from DDR ``build_reservoir_params.py``.

    The output column names (``WeirE``, ``LkMxE``, ``OrificeE``, ``WeirC``,
    ``WeirL``, ``OrificeC``, ``OrificeA``, ``ifd``) match the NOAA-OWP/t-route
    level-pool reservoir parameter schema.

    Parameters
    ----------
    df : pd.DataFrame
        HydroLAKES records. Required columns: ``Hylak_id``, ``Lake_area``,
        ``Vol_total``, ``Depth_avg``, ``Elevation``, ``Lake_type``.
        Optional (from GRanD join): ``DAM_HGT_M``, ``DAM_LEN_M``,
        ``DIS_AVG_LS``, ``MAIN_USE``.
        Optional (HydroLAKES): ``Shore_len``, ``Dis_avg``.
    use_grand : bool
        Use GRanD dam attributes when available for height, length, and
        purpose-based coefficient estimation.
    use_hazard : bool
        Apply hazard-based coefficient adjustments.  Requires a ``hazard``
        column with NID-style codes ("H" = high, "S" = significant).
        Convention from the NOAA-OWP NHF hydrofabric (Johnson 2022).

    Returns
    -------
    pd.DataFrame
        Input dataframe augmented with RFC-DA hydraulic columns.
    """
    out = df.copy()

    # ── Lake area [m^2] ─────────────────────────────────────────────────
    # NOAA-OWP/t-route expects lake_area in km^2 for its NetCDF parameter
    # file, but the level-pool kernel works in m^2 internally.  We store
    # in m^2 here and convert back on export.
    out["LkArea"] = out["Lake_area"] * 1e6  # km^2 → m^2

    # ── Hydraulic height H_m [m] ────────────────────────────────────────
    # H_m drives the elevation offset calculations below.  Priority cascade
    # follows the NHF hydrofabric approach: structural height > average depth
    # > volume-derived depth.
    out["H_m"] = np.nan

    if use_grand and "DAM_HGT_M" in out.columns:
        valid = out["DAM_HGT_M"].notna() & (out["DAM_HGT_M"] > 0)
        out.loc[valid, "H_m"] = out.loc[valid, "DAM_HGT_M"]

    no_h = out["H_m"].isna()
    if "Depth_avg" in out.columns:
        ok = out["Depth_avg"].notna() & (out["Depth_avg"] > 0)
        out.loc[no_h & ok, "H_m"] = out.loc[no_h & ok, "Depth_avg"]

    no_h = out["H_m"].isna()
    if "Vol_total" in out.columns:
        vol_m3 = out["Vol_total"] * 1e6   # mcm → m^3
        derived = vol_m3 / out["LkArea"]
        ok = derived.notna() & (derived > 0) & out["LkArea"].notna() & (out["LkArea"] > 0)
        out.loc[no_h & ok, "H_m"] = derived.loc[no_h & ok]

    out["H_m"] = out["H_m"].clip(lower=0.1)

    # ── Elevation references ────────────────────────────────────────────
    # The NOAA-OWP nhf-builds (NextGen Hydrofabric) convention defines
    # reservoir structure elevations as fractional offsets from the dam
    # base.  HydroLAKES provides the lake *surface* elevation, so we
    # estimate base_elev = surface - depth (analogous to the dam toe
    # elevation in the NHF hydrofabric parameterization).
    # See: https://github.com/NOAA-OWP/hydrofabric-builds/pull/1
    wb_elev = out["Elevation"].astype(float)
    depth = out["H_m"]
    base_elev = wb_elev - depth

    # ── Weir crest elevation (WeirE) ────────────────────────────────────
    # NOAA-OWP/t-route: weir_elevation is the spillway crest [m AMSL].
    # Primary: wb_elev (lake surface ≈ normal pool ≈ weir crest).
    # Fallback: base + CREST_FRAC * H (NOAA-OWP nhf-builds convention,
    # CREST_FRAC = 0.90).
    out["WeirE"] = np.where(
        wb_elev.notna(),
        wb_elev,
        np.where(base_elev.notna(), base_elev + CREST_FRAC * depth, np.nan),
    )

    # ── Maximum pool elevation (LkMxE) ─────────────────────────────────
    # NOAA-OWP/t-route: max_water_elevation [m AMSL].  When H > LkMxE,
    # the level-pool kernel adds overtopping flow.
    # Primary: wb_elev + MAX_WB_FRAC * H (NHF hydrofabric convention).
    # Fallback: base + MAX_FRAC * H (NOAA-OWP nhf-builds convention).
    out["LkMxE"] = np.where(
        wb_elev.notna() & depth.notna(),
        wb_elev + MAX_WB_FRAC * depth,
        np.where(
            base_elev.notna() & depth.notna(),
            base_elev + MAX_FRAC * depth,
            wb_elev,  # last resort: surface itself
        ),
    )

    # ── Orifice invert elevation (OrificeE) ─────────────────────────────
    # NOAA-OWP/t-route: orifice_elevation [m AMSL].  Below this level
    # the reservoir is in dead-pool (Q = 0).
    # Primary: base + INVERT_FRAC * H (NOAA-OWP nhf-builds, INVERT_FRAC = 0.15).
    # Fallback: wb_elev - 0.85 * H (NHF hydrofabric convention).
    out["OrificeE"] = np.where(
        base_elev.notna() & depth.notna(),
        base_elev + INVERT_FRAC * depth,
        np.where(wb_elev.notna() & depth.notna(), wb_elev - 0.85 * depth, np.nan),
    )

    # ── Weir discharge coefficient (WeirC) ──────────────────────────────
    # NOAA-OWP/t-route: weir_coefficient [–].  The NWM operational default
    # (C_W = 0.4) is conservative for a broad-crested weir.
    # The NHF hydrofabric assigns higher values by NID spillway type
    # (broad=1.6, ogee=1.7, sharp=1.84); here we use GRanD MAIN_USE as a
    # proxy since HydroLAKES lacks spillway classification.
    out["WeirC"] = C_W_DEFAULT
    if use_grand and "MAIN_USE" in out.columns:
        hydro = out["MAIN_USE"].isin(HYDROPOWER_PURPOSES)
        out.loc[hydro, "WeirC"] = C_W_HYDROPOWER  # ogee assumption

    # ── Weir length (WeirL) ─────────────────────────────────────────────
    # NOAA-OWP/t-route: weir_length [m].  NWM default is 10 m.
    # Priority: GRanD dam length → shoreline-based estimate (DDR convention,
    # SHORE_FRAC = 0.01) → sqrt(area) proxy.
    out["WeirL"] = np.nan

    if use_grand and "DAM_LEN_M" in out.columns:
        ok = out["DAM_LEN_M"].notna() & (out["DAM_LEN_M"] > 0)
        out.loc[ok, "WeirL"] = out.loc[ok, "DAM_LEN_M"]

    no_wl = out["WeirL"].isna()
    if "Shore_len" in out.columns:
        shore_m = out["Shore_len"] * 1000  # km → m
        shore_est = (shore_m * SHORE_FRAC).clip(lower=MIN_WEIR_LENGTH)
        ok = shore_m.notna() & (shore_m > 0)
        out.loc[no_wl & ok, "WeirL"] = shore_est.loc[no_wl & ok]

    no_wl = out["WeirL"].isna()
    sqrt_est = (np.sqrt(out["LkArea"]) * 0.05).clip(lower=MIN_WEIR_LENGTH, upper=500.0)
    ok = out["LkArea"].notna() & (out["LkArea"] > 0)
    out.loc[no_wl & ok, "WeirL"] = sqrt_est.loc[no_wl & ok]

    out["Dam_Length"] = out["WeirL"]

    # ── Orifice discharge coefficient (OrificeC) ────────────────────────
    # NOAA-OWP/t-route: orifice_coefficient [–].  The NWM default (C_O = 0.1)
    # is deliberately conservative.  The NHF hydrofabric assigns
    # higher values by NID spillway type (sharp=0.62, gated=0.80, hydro=0.80).
    out["OrificeC"] = C_O_DEFAULT
    if use_grand and "MAIN_USE" in out.columns:
        hydro = out["MAIN_USE"].isin(HYDROPOWER_PURPOSES)
        out.loc[hydro, "OrificeC"] = C_O_HYDROPOWER  # gated / tunnel assumption

    # ── Orifice area (OrificeA) [m^2] ──────────────────────────────────
    # NOAA-OWP/t-route: orifice_area [m^2].  NWM default is 1.0 m^2.
    # Height-class heuristic from the NHF hydrofabric (Johnson 2022), with
    # discharge-based back-calculation from DDR (DeepGroundwater/ddr)
    # when HydroLAKES Dis_avg is available.
    h = out["H_m"]
    out["OrificeA"] = np.where(
        h.notna(),
        np.where(h < 10, A_O_SMALL, np.where(h < 30, A_O_MED, A_O_LARGE)),
        A_O_DEFAULT,
    )

    if use_grand and "MAIN_USE" in out.columns:
        hydro = out["MAIN_USE"].isin(HYDROPOWER_PURPOSES) & h.notna()
        out.loc[hydro, "OrificeA"] = A_O_CONCRETE

    # Override with discharge-derived estimate where Dis_avg is available.
    # Back-calculation: A_o = Q / (C_o * sqrt(2 * g * h_mid))
    # at half-depth equilibrium, following DDR build_reservoir_params.py
    # (DeepGroundwater/ddr).  Capped at MAX_ORIFICE_AREA to prevent
    # forward Euler instability in the NOAA-OWP/t-route RK3 solver.
    if "Dis_avg" in out.columns:
        dis = out["Dis_avg"].clip(lower=1e-6)
        h_mid = (0.5 - INVERT_FRAC) * depth  # head above orifice at half-depth
        h_mid = h_mid.clip(lower=0.01)
        a_derived = dis / (C_O_DEFAULT * np.sqrt(2 * G * h_mid) + 1e-8)
        a_derived = a_derived.clip(upper=MAX_ORIFICE_AREA)
        ok = out["Dis_avg"].notna() & (out["Dis_avg"] > 0) & h_mid.notna()
        out.loc[ok, "OrificeA"] = a_derived.loc[ok]

    # ── Hazard adjustments (optional) ───────────────────────────────────
    # From the NOAA-OWP NWM parameterization approach: high-hazard dams
    # are typically designed with larger spillway and outlet capacity.
    if use_hazard and "hazard" in out.columns:
        high = out["hazard"].str.upper() == "H"
        sig = out["hazard"].str.upper() == "S"

        out.loc[high, "WeirL"] *= HAZARD_HIGH_WEIRL_FACTOR
        out.loc[high, "OrificeA"] *= HAZARD_HIGH_ORFICEA_FACTOR
        out.loc[high, "OrificeC"] = out.loc[high, "OrificeC"].clip(lower=HAZARD_HIGH_ORFICEC_MIN)

        out.loc[sig, "WeirL"] *= HAZARD_SIG_WEIRL_FACTOR
        out.loc[sig, "OrificeA"] *= HAZARD_SIG_ORFICEA_FACTOR
        out.loc[sig, "OrificeC"] = out.loc[sig, "OrificeC"].clip(lower=HAZARD_SIG_ORFICEC_MIN)

        out["Dam_Length"] = out["WeirL"]

    # ── Initial fractional depth ────────────────────────────────────────
    # NOAA-OWP NWM operational constant.  Represents the assumed fraction
    # of maximum depth at initialization (0.899 ≈ 90% full).
    out["ifd"] = IFD_DEFAULT

    return out


def validate_hydraulics(df: pd.DataFrame) -> pd.DataFrame:
    """Flag rows with missing or physically implausible RFC-DA parameters.

    Checks that all NOAA-OWP/t-route required columns are present and
    non-null, and that elevation relationships are physically consistent
    (OrificeE < WeirE <= LkMxE).

    Parameters
    ----------
    df : pd.DataFrame
        Output of :func:`populate_hydraulics`.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with a ``qa_flags`` column.  Empty string means the
        row passed all checks; otherwise, semicolon-delimited flag names.
    """
    required = [
        "LkArea", "H_m", "WeirE", "LkMxE", "OrificeE",
        "WeirC", "WeirL", "OrificeC", "OrificeA", "ifd",
    ]

    flags: list[list[str]] = [[] for _ in range(len(df))]

    for col in required:
        if col not in df.columns:
            for f in flags:
                f.append(f"missing_{col}")
            continue
        na_mask = df[col].isna()
        for i in na_mask[na_mask].index:
            pos = df.index.get_loc(i)
            flags[pos].append(f"na_{col}")

    # Physical consistency checks
    if {"WeirE", "OrificeE"}.issubset(df.columns):
        bad = df["OrificeE"].notna() & df["WeirE"].notna() & (df["OrificeE"] >= df["WeirE"])
        for i in df.index[bad]:
            flags[df.index.get_loc(i)].append("orifice_above_weir")

    if {"LkMxE", "WeirE"}.issubset(df.columns):
        bad = df["LkMxE"].notna() & df["WeirE"].notna() & (df["LkMxE"] < df["WeirE"])
        for i in df.index[bad]:
            flags[df.index.get_loc(i)].append("max_elev_below_weir")

    if "H_m" in df.columns:
        bad = df["H_m"].notna() & (df["H_m"] <= 0)
        for i in df.index[bad]:
            flags[df.index.get_loc(i)].append("nonpositive_height")

    out = df.copy()
    out["qa_flags"] = [";".join(f) if f else "" for f in flags]
    return out
