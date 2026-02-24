"""Unit tests for lakes._hydraulics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lakes._hydraulics import populate_hydraulics, validate_hydraulics


def _sample(n: int = 5, *, with_grand: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "Hylak_id": range(1, n + 1),
        "Lake_name": [f"Lake_{i}" for i in range(1, n + 1)],
        "Lake_area": rng.uniform(0.5, 100, n),
        "Vol_total": rng.uniform(1, 5000, n),
        "Depth_avg": rng.uniform(2, 50, n),
        "Elevation": rng.uniform(100, 2000, n),
        "Lake_type": rng.choice([2, 3], n),
        "Grand_id": np.zeros(n, dtype=int),
    })
    if with_grand:
        df["DAM_HGT_M"] = rng.uniform(5, 100, n)
        df["DAM_LEN_M"] = rng.uniform(50, 500, n)
        df["MAIN_USE"] = rng.choice(["Hydroelectricity", "Irrigation", "Water Supply"], n)
    return df


class TestPopulateHydraulics:
    def test_output_columns(self):
        result = populate_hydraulics(_sample(), use_grand=False)
        for col in ("H_m", "LkArea", "WeirE", "LkMxE", "OrificeE",
                     "WeirC", "WeirL", "Dam_Length", "OrificeC", "OrificeA", "ifd"):
            assert col in result.columns

    def test_area_conversion(self):
        df = _sample()
        result = populate_hydraulics(df, use_grand=False)
        np.testing.assert_allclose(result["LkArea"].values, df["Lake_area"].values * 1e6)

    def test_ifd_constant(self):
        assert (populate_hydraulics(_sample(), use_grand=False)["ifd"] == 0.899).all()

    def test_weir_above_orifice(self):
        result = populate_hydraulics(_sample(), use_grand=False)
        m = result["WeirE"].notna() & result["OrificeE"].notna()
        assert (result.loc[m, "WeirE"] >= result.loc[m, "OrificeE"]).all()

    def test_max_above_weir(self):
        result = populate_hydraulics(_sample(), use_grand=False)
        m = result["LkMxE"].notna() & result["WeirE"].notna()
        assert (result.loc[m, "LkMxE"] >= result.loc[m, "WeirE"]).all()

    def test_h_from_depth(self):
        df = _sample()
        result = populate_hydraulics(df, use_grand=False)
        np.testing.assert_allclose(result["H_m"].values, df["Depth_avg"].values)

    def test_grand_dam_height_priority(self):
        df = _sample(with_grand=True)
        result = populate_hydraulics(df, use_grand=True)
        np.testing.assert_allclose(result["H_m"].values, df["DAM_HGT_M"].values)

    def test_grand_weir_coeff_hydropower(self):
        df = _sample(n=1, with_grand=True)
        df["MAIN_USE"] = "Hydroelectricity"
        assert populate_hydraulics(df, use_grand=True)["WeirC"].iloc[0] == 1.7

    def test_grand_orifice_coeff_hydropower(self):
        df = _sample(n=1, with_grand=True)
        df["MAIN_USE"] = "Hydroelectricity"
        assert populate_hydraulics(df, use_grand=True)["OrificeC"].iloc[0] == 0.80

    def test_default_coefficients(self):
        result = populate_hydraulics(_sample(), use_grand=False)
        assert (result["WeirC"] == 0.4).all()
        assert (result["OrificeC"] == 0.1).all()

    def test_orifice_area_by_height_class(self):
        df = pd.DataFrame({
            "Hylak_id": [1, 2, 3],
            "Lake_area": [10, 10, 10],
            "Vol_total": [100, 100, 100],
            "Depth_avg": [5, 20, 50],
            "Elevation": [500, 500, 500],
            "Lake_type": [2, 2, 2],
            "Grand_id": [0, 0, 0],
        })
        result = populate_hydraulics(df, use_grand=False)
        assert result["OrificeA"].iloc[0] == 0.5
        assert result["OrificeA"].iloc[1] == 0.9
        assert result["OrificeA"].iloc[2] == 1.5

    def test_dam_length_equals_weirl(self):
        result = populate_hydraulics(_sample(), use_grand=False)
        np.testing.assert_array_equal(result["Dam_Length"].values, result["WeirL"].values)

    def test_defaults_never_nan(self):
        result = populate_hydraulics(_sample(), use_grand=False)
        for col in ("WeirC", "OrificeC", "ifd"):
            assert result[col].notna().all()

    def test_volume_derived_height(self):
        df = pd.DataFrame({
            "Hylak_id": [1],
            "Lake_area": [10],       # km^2 → 10e6 m^2
            "Vol_total": [100],      # mcm → 100e6 m^3
            "Depth_avg": [np.nan],
            "Elevation": [500],
            "Lake_type": [2],
            "Grand_id": [0],
        })
        result = populate_hydraulics(df, use_grand=False)
        assert abs(result["H_m"].iloc[0] - 10.0) < 0.01

    def test_discharge_derived_orifice_area(self):
        df = _sample(n=1)
        df["Dis_avg"] = 50.0
        result = populate_hydraulics(df, use_grand=False)
        assert result["OrificeA"].iloc[0] != 0.9  # should be overridden by discharge calc


class TestValidateHydraulics:
    def test_flags_orifice_above_weir(self):
        df = pd.DataFrame({
            "LkArea": [1e6], "H_m": [10], "WeirE": [100], "LkMxE": [110],
            "OrificeE": [105], "WeirC": [0.4], "WeirL": [10],
            "OrificeC": [0.1], "OrificeA": [1.0], "ifd": [0.899],
        })
        result = validate_hydraulics(df)
        assert "orifice_above_weir" in result["qa_flags"].iloc[0]

    def test_clean_data_no_flags(self):
        result = validate_hydraulics(populate_hydraulics(_sample(), use_grand=False))
        assert (result["qa_flags"] == "").sum() > 0
