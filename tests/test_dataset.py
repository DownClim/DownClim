"""Tests for dataset modules - basic import and structural tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from downclim.dataset import (
    Aggregation,
    CMIP6Context,
    CORDEXContext,
    PeriodKind,
    Simulation,
    discover_simulations,
)
from downclim.dataset.utils import (
    DataProduct,
    Frequency,
    check_input_dir,
    split_period,
)


class TestImports:
    """Verify all public API names are importable."""

    def test_dataset_init_exports(self):
        assert Aggregation is not None
        assert CMIP6Context is not None
        assert CORDEXContext is not None
        assert Simulation is not None
        assert discover_simulations is not None

    def test_utils_enums(self):
        assert Aggregation("monthly-mean").value == "monthly-mean"
        assert DataProduct.CHELSA.name == "CHELSA"
        assert Frequency("monthly").value == "monthly"

    def test_utils_functions(self):
        start, end = split_period((2000, 2010))
        assert start == "2000-01-01"
        assert end == "2010-12-31"

    def test_check_input_dir_requires_existing(self, tmp_path):
        existing = str(tmp_path / "data")
        Path(existing).mkdir()
        result = check_input_dir(existing, "fallback")
        assert result == existing


class TestDataProduct:
    def test_enum_values(self):
        assert DataProduct.CHELSA.product_name == "chelsa"
        assert DataProduct.CORDEX.url is not None

    def test_cmip6_context_creation(self):
        ctx = CMIP6Context(experiment=["historical", "ssp585"])
        assert ctx.experiment == ["historical", "ssp585"]

    def test_cordex_context_creation(self):
        ctx = CORDEXContext(domain=["EUR-11"])
        assert ctx.domain == ["EUR-11"]


class TestContextToSimulations:
    """Test conversion from context DataFrames to Simulation objects."""

    def test_cmip6_to_simulations(self):
        ctx = CMIP6Context(
            source=["IPSL-CM6A-LR", "MPI-ESM1-2-HR"],
            experiment=["historical", "ssp245"],
            ensemble=["r1i1p1f1"],
        )
        cdf = pd.DataFrame(
            {
                "institute": ["IPSL", "IPSL", "MPI-M", "MPI-M"],
                "source": [
                    "IPSL-CM6A-LR",
                    "IPSL-CM6A-LR",
                    "MPI-ESM1-2-HR",
                    "MPI-ESM1-2-HR",
                ],
                "ensemble": ["r1i1p1f1"] * 4,
                "experiment": ["historical", "ssp245", "historical", "ssp245"],
                "project": ["CMIP"] * 4,
                "grid_label": ["gn"] * 4,
                "domain": ["GLOBAL"] * 4,
                "product": ["output"] * 4,
                "table_id": ["Amon"] * 4,
                "variable_id": ["tas"] * 4,
                "version": ["v1"] * 4,
                "datanode": ["node1"] * 4,
            }
        )
        sims = ctx.to_simulations(
            cdf,
            aoi_n="Vanuatu",
            aggregation=Aggregation.MONTHLY_MEAN,  # type: ignore[arg-type]
        )

        assert len(sims) == 4
        for sim in sims:
            assert sim.product == DataProduct.CMIP6
            assert sim.aoi_n == "Vanuatu"
            assert sim.aggregation == Aggregation.MONTHLY_MEAN
            assert sim.institute in ["IPSL", "MPI-M"]
            assert sim.source in ["IPSL-CM6A-LR", "MPI-ESM1-2-HR"]
            assert sim.ensemble == "r1i1p1f1"
            assert sim.experiment in ["historical", "ssp245"]

        # Check matching_key groups historical + projection for same source/ensemble
        keys = [s.matching_key() for s in sims]
        assert len(set(keys)) == 2  # 2 unique source/ensemble combinations

    def test_cordex_to_simulations(self):
        ctx = CORDEXContext(
            domain=["EUR-11"],
            driving_model=["IPSL-CM6A-LR"],
            rcm_name=["ALADIN63"],
            ensemble=["r1i1p1"],
            rcm_version=["v1"],
            experiment=["historical", "rcp26"],
        )
        cdf = pd.DataFrame(
            {
                "domain": ["EUR-11", "EUR-11"],
                "driving_model": ["IPSL-CM6A-LR", "IPSL-CM6A-LR"],
                "rcm_name": ["ALADIN63", "ALADIN63"],
                "ensemble": ["r1i1p1", "r1i1p1"],
                "rcm_version": ["v1", "v1"],
                "experiment": ["historical", "rcp26"],
                "project": ["CORDEX", "CORDEX"],
                "product": ["output", "output"],
                "time_frequency": ["mon", "mon"],
                "variable": ["tas", "tas"],
                "version": ["v1", "v1"],
                "datanode": ["node1", "node1"],
                "institute": ["IPSL", "IPSL"],
            }
        )
        sims = ctx.to_simulations(
            cdf,
            aoi_n="Vanuatu",
            aggregation=Aggregation.MONTHLY_MEAN,  # type: ignore[arg-type]
        )

        assert len(sims) == 2
        for sim in sims:
            assert sim.product == DataProduct.CORDEX
            assert sim.aoi_n == "Vanuatu"
            assert sim.aggregation == Aggregation.MONTHLY_MEAN
            assert sim.domain == "EUR-11"
            assert sim.driving_model == "IPSL-CM6A-LR"
            assert sim.rcm_name == "ALADIN63"
            assert sim.ensemble == "r1i1p1"
            assert sim.rcm_version == "v1"
            assert sim.experiment in ["historical", "rcp26"]

        # Check matching_key groups historical + projection for same RCM run
        keys = [s.matching_key() for s in sims]
        assert len(set(keys)) == 1  # 1 unique RCM run


class TestDiscoverSimulations:
    def test_discover_simulations(self, tmp_path):
        """Test discovering local simulation files."""
        # Create directory structure
        cmip6_dir = tmp_path / "cmip6"
        cordex_dir = tmp_path / "cordex"
        cmip6_dir.mkdir()
        cordex_dir.mkdir()

        # Create dummy files
        (
            cmip6_dir
            / "Vanuatu_cmip6_IPSL_IPSL-CM6A-LR_historical_r1i1p1f1_monthly-mean_1980-01-01_2005-12-31.nc"
        ).touch()
        (
            cmip6_dir
            / "Vanuatu_cmip6_IPSL_IPSL-CM6A-LR_ssp245_r1i1p1f1_monthly-mean_2071-01-01_2100-12-31.nc"
        ).touch()
        (
            cordex_dir
            / "Vanuatu_cordex_EUR-11_IPSL-CM6A-LR_ALADIN63_r1i1p1_v1_monthly-mean_1980-01-01_2005-12-31.nc"
        ).touch()

        periods = {
            PeriodKind.HISTORICAL: (1980, 2005),
            PeriodKind.EVALUATION: (2006, 2019),
            PeriodKind.PROJECTION: (2071, 2100),
        }
        catalog = discover_simulations(tmp_path, "Vanuatu", periods)

        assert len(catalog.files) == 3
        sims = catalog.simulations()
        assert len(sims) == 2  # 1 CMIP6 + 1 CORDEX

        # Check periods are inferred
        cmip6_sims = [s for s in sims if s.product == DataProduct.CMIP6]
        assert len(cmip6_sims) == 1
        hist_files = catalog.historical_files(cmip6_sims[0])
        assert len(hist_files) == 1
        proj_files = catalog.matching_files(cmip6_sims[0], PeriodKind.PROJECTION)
        assert len(proj_files) == 1


@pytest.mark.network
class TestNetworkDataset:
    def test_get_cmip6(self):
        pass

    def test_get_cordex(self):
        pass
