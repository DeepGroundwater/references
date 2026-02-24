"""HydroLAKES RFC-DA level-pool routing parameter builder.

Derives weir + orifice outflow parameters for global lakes and reservoirs
from the HydroLAKES v1.0 dataset (Messager et al. 2016), optionally enriched
with GRanD v1.3 dam attributes (Lehner et al. 2011).

Methodology ported from the NOAA-OWP NHF hydrofabric (Johnson 2022)
and aligned with the DDR ``build_reservoir_params.py`` conventions.

Conventions and Provenance
--------------------------
The level-pool reservoir routing model, its parameter schema, and default
values originate from the **NOAA Office of Water Prediction (NOAA-OWP)**:

* **Level-pool physics** (weir + orifice outflow):
    NOAA-OWP/t-route — ``src/kernel/reservoir/Level_Pool/module_levelpool.F``
    https://github.com/NOAA-OWP/t-route

* **RFC-DA (River Forecast Center Data Assimilation)** reservoir routing:
    NOAA-OWP/t-route — ``src/kernel/reservoir/RFC_Forecasts/``
    https://github.com/NOAA-OWP/t-route/wiki/Reservoir-Routing

* **Default parameter values** (C_W=0.4, C_O=0.1, ifd=0.899, etc.):
    National Water Model (NWM) operational defaults, documented in
    NOAA-OWP/t-route configuration and the NWM Technical Description.

* **Elevation fraction heuristics** (CREST_FRAC=0.90, INVERT_FRAC=0.15):
    NOAA-OWP NextGen Hydrofabric (nhf-builds), developed by Lynker
    for NOAA-OWP.  https://github.com/NOAA-OWP/hydrofabric-builds/pull/1

* **Per-reservoir parameter estimation methodology**:
    Derived from the Lynker Cloud Native Water Resource Modeling Hydrofabric
    (Johnson 2022), under the Open Database License (ODbL).
    http://www.hydroshare.org/resource/129787b468aa4d55ace7b124ed27dbde

* **Orifice area back-calculation from discharge**:
    DDR ``build_reservoir_params.py`` (Bindas et al.),
    https://github.com/DeepGroundwater/ddr
"""

from pathlib import Path

# ── Directories ──────────────────────────────────────────────────────────────
_PKG_DIR = Path(__file__).resolve().parent
_REPO_DIR = _PKG_DIR.parent
DATA_DIR = _REPO_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# ── Coordinate Reference Systems ────────────────────────────────────────────
CRS_WGS84 = "EPSG:4326"        # WGS 84 geographic (HydroLAKES native CRS)
CRS_CONUS_ALBERS = "EPSG:5070"  # NAD83 / Conus Albers Equal Area (meters)

# ── HydroLAKES download URLs ────────────────────────────────────────────────
# Source: HydroSHEDS / WWF — https://www.hydrosheds.org/products/hydrolakes
# Citation: Messager et al. (2016), Nature Communications, 7, 13603.
HYDROLAKES_POLYS_URL = "https://data.hydrosheds.org/file/hydrolakes/HydroLAKES_polys_v10_shp.zip"
HYDROLAKES_POINTS_URL = "https://data.hydrosheds.org/file/hydrolakes/HydroLAKES_points_v10_shp.zip"

# ── GRanD (Global Reservoir and Dam Database) ────────────────────────────────
# Source: Global Dam Watch — https://www.globaldamwatch.org/grand/
# Citation: Lehner et al. (2011), Frontiers in Ecology and the Environment, 9(9), 494-502.
# Note: GRanD v1.3 requires free registration to download.
GRAND_SHAPEFILE_NAME = "GRanD_dams_v1_3.shp"

# ── HydroLAKES lake type codes ──────────────────────────────────────────────
LAKE_TYPE_NATURAL = 1    # natural lake
LAKE_TYPE_RESERVOIR = 2  # man-made reservoir
LAKE_TYPE_REGULATED = 3  # regulated natural lake (dam added to natural lake)
RESERVOIR_LAKE_TYPES = (LAKE_TYPE_RESERVOIR, LAKE_TYPE_REGULATED)

# ── Physical constants ───────────────────────────────────────────────────────
G = 9.81  # gravitational acceleration [m/s^2]

# ── NOAA-OWP NWM / RFC-DA default hydraulic parameters ──────────────────────
# These are the operational defaults used by the NOAA-OWP National Water Model
# when per-reservoir values are unavailable.  They appear in:
#   - NOAA-OWP/t-route level-pool kernel (module_levelpool.F)
#   - NOAA-OWP/t-route configuration schema (reservoir_data_assimilation_parameters.py)
#   - NOAA-OWP NHF hydrofabric reservoir parameterization (Johnson 2022)
C_W_DEFAULT = 0.4     # broad-crested weir discharge coefficient [–]
C_O_DEFAULT = 0.1     # orifice discharge coefficient [–] (conservative NWM default)
A_O_DEFAULT = 1.0     # orifice cross-sectional area [m^2]
IFD_DEFAULT = 0.899   # initial fractional depth [–] (NWM operational constant)

# ── NOAA-OWP elevation fraction heuristics ───────────────────────────────────
# These fractional offsets define how weir crest, orifice invert, and maximum
# pool elevations are positioned relative to the dam base and waterbody
# surface.  Convention established in the NOAA-OWP NextGen Hydrofabric
# (nhf-builds, developed by Lynker for NOAA-OWP) and adopted by
# the NOAA-OWP NHF hydrofabric (Johnson 2022).
# See: https://github.com/NOAA-OWP/hydrofabric-builds/pull/1
CREST_FRAC = 0.90     # weir crest at 90% of pool height above base [–]
INVERT_FRAC = 0.15    # orifice invert at 15% of pool height above base [–]
MAX_FRAC = 1.00       # max pool at 100% of pool height above base [–]
MAX_WB_FRAC = 0.10    # fraction of H added to waterbody surface for max pool [–]

# ── Orifice area by height class [m^2] ──────────────────────────────────────
# Heuristic from the NOAA-OWP NHF hydrofabric (Johnson 2022), classifying
# orifice size by dam/reservoir hydraulic height.
A_O_SMALL = 0.5       # H < 10 m
A_O_MED = 0.9         # 10 <= H < 30 m
A_O_LARGE = 1.5       # H >= 30 m
A_O_CONCRETE = 1.2    # concrete / ogee dam override

# ── Physical caps ────────────────────────────────────────────────────────────
MAX_ORIFICE_AREA = 100.0  # [m^2] cap to prevent forward Euler instability
MIN_WEIR_LENGTH = 1.0     # [m] minimum weir crest length

# ── Weir length estimation ──────────────────────────────────────────────────
# Fraction of shoreline perimeter used as an approximation of weir crest
# length when no dam-length data is available.  Convention from
# DDR build_reservoir_params.py (DeepGroundwater/ddr).
SHORE_FRAC = 0.01

# ── GRanD dam purpose mapping ───────────────────────────────────────────────
# GRanD MAIN_USE values that indicate hydropower operations.  Hydropower dams
# typically have ogee spillways and gated/tunnel outlets, warranting higher
# discharge coefficients than the conservative NWM defaults.
HYDROPOWER_PURPOSES = frozenset({"Hydroelectricity", "H"})

# Elevated coefficients for hydropower dams (ogee spillway / gated outlet).
# Mapped from NOAA-OWP NHF hydrofabric spillway-type classification to
# GRanD purpose codes where specific spillway data is unavailable.
C_W_HYDROPOWER = 1.7   # ogee spillway assumption [–]
C_O_HYDROPOWER = 0.80  # gated / tunnel outlet assumption [–]

# ── Hazard-based adjustments ─────────────────────────────────────────────────
# Optional scaling factors applied when NID hazard classification is
# available.  From the NOAA-OWP NHF hydrofabric parameterization, used in
# the NWM to account for the fact that high-hazard
# dams are typically designed with larger spillway and outlet capacity.
HAZARD_HIGH_WEIRL_FACTOR = 1.10    # +10% weir length for high hazard
HAZARD_HIGH_ORFICEA_FACTOR = 1.20  # +20% orifice area for high hazard
HAZARD_HIGH_ORFICEC_MIN = 0.80     # minimum orifice coeff for high hazard
HAZARD_SIG_WEIRL_FACTOR = 1.05     # +5% weir length for significant hazard
HAZARD_SIG_ORFICEA_FACTOR = 1.10   # +10% orifice area for significant hazard
HAZARD_SIG_ORFICEC_MIN = 0.70      # minimum orifice coeff for significant hazard
