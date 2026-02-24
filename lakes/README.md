# lakes — HydroLAKES RFC-DA Parameter Builder

Derives level-pool reservoir routing parameters for the [National Water Model](https://github.com/NOAA-OWP/t-route) from [HydroLAKES v1.0](https://www.hydrosheds.org/products/hydrolakes), optionally enriched with [GRanD v1.3](https://www.globaldamwatch.org/grand/) dam attributes.

Parameter estimation methodology derived from the [NOAA-OWP NHF hydrofabric](https://github.com/NOAA-OWP/hydrofabric-builds/pull/1) ([Johnson 2022](http://www.hydroshare.org/resource/129787b468aa4d55ace7b124ed27dbde)) and the [NOAA-OWP/t-route](https://github.com/NOAA-OWP/t-route) level-pool reservoir routing system, aligned with the [DDR](https://github.com/DeepGroundwater/ddr) `build_reservoir_params.py` conventions.

## RFC-DA Parameters

| Column | Description | Unit |
|--------|-------------|------|
| `LkArea` | Lake surface area | m^2 |
| `H_m` | Hydraulic height | m |
| `WeirE` | Weir crest elevation | m AMSL |
| `LkMxE` | Maximum pool elevation | m AMSL |
| `OrificeE` | Orifice invert elevation | m AMSL |
| `WeirC` | Weir discharge coefficient | – |
| `WeirL` | Weir crest length | m |
| `Dam_Length` | Dam crest length (= WeirL) | m |
| `OrificeC` | Orifice discharge coefficient | – |
| `OrificeA` | Orifice cross-sectional area | m^2 |
| `ifd` | Initial fractional depth | – |

## Usage

```bash
# 1. Download HydroLAKES (~900 MB total)
python -m lakes.download

# 2. Build RFC-DA parameters (all reservoirs, global)
python -m lakes.build_params

# 3. CONUS-only, reservoirs only, min 1 km^2
python -m lakes.build_params --bbox -125 24 -66 50 --lake-types 2 --min-area 1.0

# 4. Validate and plot
python -m lakes.validate --plot
```

## Data Sources

| Dataset | Fields Used | Access |
|---------|-------------|--------|
| HydroLAKES v1.0 | Lake_area, Vol_total, Depth_avg, Elevation, Shore_len, Dis_avg, Lake_type | Auto-downloaded |
| GRanD v1.3 | DAM_HGT_M, DAM_LEN_M, MAIN_USE, DIS_AVG_LS | Manual (requires registration) |

### GRanD Integration

Place `GRanD_dams_v1_3.shp` (and companion files) in `data/raw/`. The pipeline joins dam attributes via the `Grand_id` foreign key in HydroLAKES, improving:

- **H_m**: GRanD dam height preferred over HydroLAKES average depth
- **WeirL**: GRanD dam length preferred over shoreline estimate
- **WeirC / OrificeC**: Hydropower dams get elevated coefficients (1.7 / 0.80)

## Parameter Estimation

### Height (`H_m`)

Priority: GRanD `DAM_HGT_M` > HydroLAKES `Depth_avg` > `Vol_total / Lake_area`

### Elevations

Following the NOAA-OWP NHF / Lynker hydrofabric convention ([Johnson 2022](http://www.hydroshare.org/resource/129787b468aa4d55ace7b124ed27dbde)):

- **WeirE**: Lake surface elevation (HydroLAKES `Elevation`)
- **LkMxE**: Surface + 10% of H (freeboard above normal pool)
- **OrificeE**: Base + 15% of H (dead storage below)

### Coefficients

| Parameter | Default | GRanD Hydropower | Source |
|-----------|---------|-------------------|--------|
| WeirC | 0.4 | 1.7 (ogee assumption) | NWM default |
| OrificeC | 0.1 | 0.80 (gated outlet) | NWM default |
| OrificeA | 0.5–1.5 by height class | 1.2 (concrete) | NHF hydrofabric |
| WeirL | 1% of shoreline | GRanD dam length | DDR convention |
| ifd | 0.899 | 0.899 | NWM constant |

When `Dis_avg` is available, `OrificeA` is back-calculated from average discharge at half-depth equilibrium (DDR convention), capped at 100 m^2.

## Output

Written to `data/processed/`:

| File | Format | Description |
|------|--------|-------------|
| `hydrolakes_rfc_da.gpkg` | GeoPackage | Full results with geometry |
| `hydrolakes_rfc_da.csv` | CSV | Flat parameter table |
| `reservoir_index_hydrolakes.nc` | NetCDF | t-route compatible parameter file |

## References

- Johnson, J. M. (2022). National Hydrologic Geospatial Fabric (hydrofabric) for the Next Generation (NextGen) Hydrologic Modeling Framework, HydroShare. http://www.hydroshare.org/resource/129787b468aa4d55ace7b124ed27dbde
- NOAA-OWP/t-route — Reservoir routing and level-pool physics. https://github.com/NOAA-OWP/t-route
- NOAA-OWP/hydrofabric-builds — NHF Dataset (NGWPC Hydrofabric). https://github.com/NOAA-OWP/hydrofabric-builds/pull/1
- Messager, M.L. et al. (2016). Estimating the volume and age of water stored in global lakes. *Nature Communications*, 7, 13603.
- Lehner, B. et al. (2011). High-resolution mapping of the world's reservoirs and dams. *Frontiers in Ecology and the Environment*, 9(9), 494-502.

See [NOTICE.txt](../NOTICE.txt) for full attribution and licensing details.
