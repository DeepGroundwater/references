# references

Reference datasets and formatting tools for the [DeepGroundwater](https://github.com/DeepGroundwater) project. Each subdirectory contains versioned "references" — curated external datasets converted into usable products for distributed hydrologic modeling.

## Structure

| Directory | Description | Source |
|-----------|-------------|--------|
| [`lakes/`](lakes/) | RFC-DA level-pool routing parameters from HydroLAKES + GRanD | [HydroLAKES v1.0](https://www.hydrosheds.org/products/hydrolakes) |
| [`mhpi/`](mhpi/) | MHPI model training data (dHBV2.0UH gauges) | [Zenodo](https://zenodo.org/records/15784945) |

## Quickstart

```bash
pip install geopandas pandas numpy requests tqdm xarray netcdf4

# Download HydroLAKES and build reservoir parameters
python -m lakes.download
python -m lakes.build_params
```

See each subdirectory's README for detailed usage.

## License

Apache-2.0
