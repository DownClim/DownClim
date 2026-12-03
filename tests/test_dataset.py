"""Tests for dataset modules - basic import and structural tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from downclim.dataset import Aggregation, CMIP6Context, CORDEXContext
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


@pytest.mark.network
class TestNetworkDataset:
    def test_get_cmip6(self):
        pass

    def test_get_cordex(self):
        pass


def _fake_cmip6_catalog(rows):
    """Build a fake CMIP6 catalog (Pangeo format) from (source, member, experiment, variables) tuples."""
    import pandas as pd

    records = []
    for source, member, experiment, variables, *extra in rows:
        grid = extra[0] if extra else "gn"
        version = extra[1] if len(extra) > 1 else 20200101
        for var in variables:
            records.append(
                {
                    "activity_id": "CMIP" if experiment == "historical" else "ScenarioMIP",
                    "institution_id": "INST",
                    "source_id": source,
                    "experiment_id": experiment,
                    "member_id": member,
                    "table_id": "Amon",
                    "variable_id": var,
                    "grid_label": grid,
                    "zstore": f"gs://{source}/{experiment}/{member}/{var}/{grid}/v{version}",
                    "dcpp_init_year": None,
                    "version": version,
                }
            )
    return pd.DataFrame(records)


ALL_VARS = ["pr", "tas", "tasmin", "tasmax"]


def _complete(source, member, *extra):
    return [
        (source, member, "historical", ALL_VARS, *extra),
        (source, member, "ssp585", ALL_VARS, *extra),
    ]


class TestCMIP6MemberSelection:
    def _list(self, monkeypatch, rows, **kwargs):
        catalog = _fake_cmip6_catalog(rows)
        monkeypatch.setattr(
            CMIP6Context, "_get_cmip6_catalog", lambda self, url: catalog
        )
        ctx = CMIP6Context(
            experiment=["historical", "ssp585"], variable=ALL_VARS, **kwargs
        )
        return ctx.list_available_simulations()

    @staticmethod
    def _members(sims):
        return dict(
            sims[["source", "ensemble"]].drop_duplicates().itertuples(index=False)
        )

    def test_member_sort_key_is_numeric(self):
        from downclim.dataset.cmip6 import _member_sort_key

        assert _member_sort_key("r2i1p1f1") < _member_sort_key("r10i1p1f1")
        assert _member_sort_key("r1i1p1f1") < _member_sort_key("r1i1p1f2")
        assert _member_sort_key("r1i1p1f2") < _member_sort_key("r2i1p1f1")
        assert _member_sort_key("weird") > _member_sort_key("r99i9p9f9")

    def test_incomplete_first_member_is_skipped(self, monkeypatch):
        rows = [
            ("M1", "r1i1p1f1", "historical", ["pr", "tas"]),
            ("M1", "r1i1p1f1", "ssp585", ["pr", "tas"]),
            *_complete("M1", "r2i1p1f1"),
            *_complete("M1", "r3i1p1f1"),
        ]
        assert self._members(self._list(monkeypatch, rows)) == {"M1": "r2i1p1f1"}

    def test_f2_only_model_is_kept_and_r1_preferred(self, monkeypatch):
        rows = [
            *_complete("CNRM", "r1i1p1f2"),
            *_complete("M1", "r2i1p1f1"),
            *_complete("M1", "r1i1p1f1"),
        ]
        members = self._members(self._list(monkeypatch, rows))
        assert members == {"CNRM": "r1i1p1f2", "M1": "r1i1p1f1"}

    def test_numeric_order(self, monkeypatch):
        rows = [*_complete("M1", "r10i1p1f1"), *_complete("M1", "r2i1p1f1")]
        assert self._members(self._list(monkeypatch, rows)) == {"M1": "r2i1p1f1"}

    def test_missing_experiment_member_is_skipped(self, monkeypatch):
        rows = [
            ("M1", "r1i1p1f1", "historical", ALL_VARS),
            *_complete("M1", "r4i1p1f1"),
        ]
        assert self._members(self._list(monkeypatch, rows)) == {"M1": "r4i1p1f1"}

    def test_override(self, monkeypatch):
        rows = [*_complete("M1", "r1i1p1f1"), *_complete("M1", "r3i1p1f1")]
        sims = self._list(monkeypatch, rows, member_override={"M1": "r3i1p1f1"})
        assert self._members(sims) == {"M1": "r3i1p1f1"}

    def test_unavailable_override_falls_back(self, monkeypatch):
        rows = [*_complete("M1", "r1i1p1f1")]
        sims = self._list(monkeypatch, rows, member_override={"M1": "r9i1p1f1"})
        assert self._members(sims) == {"M1": "r1i1p1f1"}

    def test_all_members(self, monkeypatch):
        rows = [*_complete("M1", "r1i1p1f1"), *_complete("M1", "r2i1p1f1")]
        sims = self._list(monkeypatch, rows, member_selection="all")
        assert sorted(sims["ensemble"].unique()) == ["r1i1p1f1", "r2i1p1f1"]

    def test_explicit_ensemble_restricts_candidates(self, monkeypatch):
        rows = [*_complete("M1", "r1i1p1f1"), *_complete("M1", "r2i1p1f1")]
        sims = self._list(monkeypatch, rows, ensemble="r2i1p1f1")
        assert self._members(sims) == {"M1": "r2i1p1f1"}

    def test_duplicate_versions_and_grid_preference(self, monkeypatch):
        rows = [
            *_complete("M1", "r1i1p1f1", "gn", 20190101),
            *_complete("M1", "r1i1p1f1", "gn", 20210101),
            *_complete("M1", "r1i1p1f1", "gr"),
        ]
        sims = self._list(monkeypatch, rows)
        # one row per experiment, native grid, latest version, one store per variable
        assert len(sims) == 2
        assert set(sims["grid_label"]) == {"gn"}
        for stores in sims["datanode"]:
            assert len(stores) == len(ALL_VARS)
            assert all(s.endswith("v20210101") for s in stores)
