from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import pandas as pd
import xarray as xr
from pydantic import BaseModel, Field, field_validator

from ..aoi import extend_bounds, get_aoi_informations
from ..logging_config import get_logger
from .connectors import connect_to_gcfs
from .simulations import Simulation, SimulationFile
from .utils import (
    TIME_CODER,
    Aggregation,
    DataProduct,
    Frequency,
    _check_output_dir,
    get_monthly_climatology,
    prep_dataset,
    sel_period,
    split_period,
)

logger = get_logger(__name__)

_MEMBER_PATTERN = re.compile(r"r(\d+)i(\d+)p(\d+)f(\d+)")


def _member_sort_key(member: str) -> tuple[int, ...]:
    """Sort key for CMIP6 ensemble members (variant labels).

    Members are ordered numerically by realization, initialization, physics
    and forcing indices (r, i, p, f), so that e.g. "r2i1p1f1" < "r10i1p1f1".
    Members that do not match the `rXiXpXfX` pattern are sorted last.
    """
    match = _MEMBER_PATTERN.search(member)
    if match is None:
        return (sys.maxsize,) * 4
    return tuple(int(g) for g in match.groups())


class CMIP6Context(BaseModel):
    """Context about the query on the CMIP6 dataset.

    Entries of the dictionary can be either `str` or `list` of `str` if multiple values are provided. These following keys are available. None are mandatory:

    - activity_id: str, e.g "ScenarioMIP", "CMIP"
    - institution_id: str, e.g "IPSL", "NCAR"
    - source_id: str, e.g "IPSL-CM6A-LR", "CMCC-CM2-HR4"
    - experiment_id: str, e.g "ssp126", "historical"
    - member_id: str, e.g "r1i1p1f1"
    - table_id: str, e.g "Amon", "day"
    - variable_id: str, e.g "tas", "pr"
    - grid_label: str, e.g "gn", "gr"

    Ensemble member selection:

    - ensemble: list of members to consider. If None (default), all members are considered.
    - member_selection: "first" (default) keeps a single member per model: among the members
      providing all requested variables for all experiments, the one with the lowest numeric
      (r, i, p, f) indices, i.e. "r1i1p1f1" when available. "all" keeps all complete members.
    - member_override: dict {source: member} forcing the member to use for some models
      (only with member_selection="first").
    """

    project: list[str] | None = Field(
        default=["ScenarioMIP", "CMIP"],
        examples=[["ScenarioMIP", "CMIP"], ("ScenarioMIP", "CMIP")],
        description="Name of the CMIP6 activity",
    )
    institute: list[str] | None = Field(
        default=None,
        examples=[["IPSL", "NCAR"]],
        description="Institute name that produced the data.",
    )
    source: list[str] | None = Field(
        default=None,
        examples=[["IPSL-CM6A-LR", "CMCC-CM2-HR4"]],
        description="Global climate model name",
    )
    experiment: list[str] | None = Field(
        default=["ssp245", "historical"],
        examples=[["ssp245", "historical"]],
        description="Name of the experiment type of the simulation",
    )
    ensemble: list[str] | None = Field(
        default=None,
        examples=["r1i1p1f1", ["r1i1p1f1", "r2i1p1f1"]],
        description="Ensemble members to consider. If None, all members are considered.",
    )
    member_selection: Literal["first", "all"] = Field(
        default="first",
        description=(
            "'first': keep one member per model, the complete member with the lowest "
            "(r, i, p, f) indices. 'all': keep all complete members."
        ),
    )
    member_override: dict[str, str] | None = Field(
        default=None,
        examples=[{"UKESM1-0-LL": "r2i1p1f2"}],
        description="Member to use for given models, overriding the automatic choice.",
    )
    frequency: Frequency = Field(
        default=Frequency.MONTHLY,
        examples=[Frequency.MONTHLY, "mon"],  # type: ignore[assignment]
        description="Time frequency of the data",
    )
    variable: list[str] | None = Field(
        default=["tas", "pr"],
        examples=["tas", "tasmin", "tasmax", "pr"],
        description="Variables name",
    )
    grid_label: str | None = Field(default=None, description="Grid label")

    frequency_table: list[str] | None = Field(
        default=None,
        description="List of CMOR frequency tables used to search for variables. If None: inferred from 'frequency' field",
    )

    class Config:
        """Pydantic configuration for the DownClimContext class."""

        # arbitrary_types_allowed = True # Whether arbitrary types are allowed for field types.
        extra = "forbid"  # Forbid extra data during model initialization.

    @classmethod
    def to_list(cls, v: Any) -> list[Any]:
        if not isinstance(v, list):
            return [v]
        return v

    @field_validator(
        "experiment",
        "institute",
        "source",
        "variable",
        "project",
        "ensemble",
        mode="before",
    )
    @classmethod
    def validate_list(cls, v: Any) -> list[Any] | None:
        if v is None:
            return None
        if isinstance(v, str):
            return [v]
        if isinstance(v, tuple | set):
            if all(isinstance(e, str) for e in v):
                return list(v)
            msg = f"Value {v} is not valid. Please provide a string, a tuple, set or list of string."
            raise ValueError(msg)
        if isinstance(v, list):
            if all(isinstance(e, str) for e in v):
                return v
            msg = f"Value {v} is not valid. Please provide a string, a tuple, set or list of string."
            raise ValueError(msg)
        msg = f"Value {v} is not valid. Please provide a string, a tuple or a list."
        raise ValueError(msg)

    @field_validator("experiment", mode="before")
    @classmethod
    def validate_experiment_id(cls, v: str | Iterable[str] | None) -> list[str]:
        if not v:
            v = []
        if isinstance(v, str):
            v = [v]
        if not any(exp == "historical" for exp in v):
            msg = """Historical experiment is mandatory to associate with projections.
                By default we add 'historical' to the list of experiments."""
            logger.warning(msg, stacklevel=2)
            return [*v, "historical"]
        return list(v)

    def _get_cmip6_catalog(
        self,
        url: str,
    ) -> pd.DataFrame:
        """
        Get CMIP6 catalog from ESGF.

        Parameters
        ----------
        url: str
            URL of the CMIP6 catalog, on csv format.

        Returns
        -------
        pd.DataFrame
            CMIP6 catalog.
        """
        return pd.read_csv(url)

    def _inspect_cmip6(
        self,
        cmip6_catalog_url: str = DataProduct.CMIP6.url,
    ) -> pd.DataFrame:
        """
        Inspects Google Cloud File System to get information about the available CMIP6 datasets provided the context.

        Parameters
        ----------
        cmip6_catalog_url: str (default: DataProduct.CMIP6.url)
            URL to the CMIP6 catalog on the Google Cloud File System.

        Returns
        -------
        pd.DataFrame: DataFrame containing information about the available datasets matching the query
        """

        # name mapping between context / CMIP6 catalog and output
        cmip6_name_mapping = {
            "project": "activity_id",
            "institute": "institution_id",
            "source": "source_id",
            "experiment": "experiment_id",
            "ensemble": "member_id",
            "frequency_table": "table_id",
            "variable": "variable_id",
            "grid_label": "grid_label",
        }
        inverse_cmip6_name_mapping = {v: k for k, v in cmip6_name_mapping.items()}
        inverse_cmip6_name_mapping["zstore"] = "datanode"
        inverse_cmip6_name_mapping["table_id"] = "table"

        if not self.frequency_table and self.frequency == Frequency.MONTHLY:
            self.frequency_table = ["Amon"]

        cmip6_catalog = self._get_cmip6_catalog(cmip6_catalog_url)

        search_string_parts = []
        for k, v in dict(self).items():
            if k not in cmip6_name_mapping:
                continue
            if v is not None:
                if isinstance(v, str):
                    search_string_parts.append(f"{cmip6_name_mapping[k]} == '{v}'")
                elif isinstance(v, Frequency):
                    pass
                else:
                    search_string_parts.append(
                        "("
                        + " | ".join([f"{cmip6_name_mapping[k]} == '{w}'" for w in v])
                        + ")"
                    )
        search_string = " & ".join(search_string_parts)

        return cmip6_catalog.query(search_string).rename(
            columns=inverse_cmip6_name_mapping
        )

    def _select_one_member_per_source(
        self, cmip6_simulations: pd.DataFrame
    ) -> pd.DataFrame:
        """Keep a single (ensemble member, grid) per model.

        The member given in `member_override` is used if it is available. Otherwise
        the member with the lowest numeric (r, i, p, f) indices is chosen,
        preferring the native grid ("gn") in case of ties.
        """
        override = self.member_override or {}
        selected = []
        for source, df in cmip6_simulations.groupby("source"):
            candidates = df[["ensemble", "grid_label"]].drop_duplicates()
            forced = override.get(str(source))
            if forced is not None:
                forced_candidates = candidates[candidates["ensemble"] == forced]
                if forced_candidates.empty:
                    logger.warning(
                        "Member %s forced for %s is not available with all variables "
                        "and experiments. Selecting the member automatically.",
                        forced,
                        source,
                    )
                else:
                    candidates = forced_candidates
            ensemble, grid_label = min(
                candidates.itertuples(index=False, name=None),
                key=lambda c: (_member_sort_key(c[0]), c[1] != "gn"),
            )
            logger.info(
                "CMIP6 model %s: using member %s (grid %s).",
                source,
                ensemble,
                grid_label,
            )
            selected.append(
                df[(df["ensemble"] == ensemble) & (df["grid_label"] == grid_label)]
            )
        return pd.concat(selected)

    def list_available_simulations(
        self,
        cmip6_catalog_url: str = DataProduct.CMIP6.url,
        save_simulations: str | None = None,
    ) -> pd.DataFrame:
        """List all available CMIP6 simulations available on Google Cloud Storage for a given set of context.

        Parameters
        ----------
        cmip6_catalog_url: str (default: DataProduct.CMIP6.url)
            URL to the CMIP6 catalog on the Google Cloud File System.
        save_simulations: str | None (default: None)
            Filepath to save the dataframe to a csv file. Not saved by default.

        Returns:
        -------
        pd.DataFrame: DataFrame containing information about the available datasets matching
        """

        context = self.model_dump()
        # gcfs connection
        # gcfs_connector = connect_to_gcfs()
        # list CMIP6 datasets matching context
        cmip6_simulations = self._inspect_cmip6(cmip6_catalog_url)
        cmip6_simulations = cmip6_simulations.assign(domain="GLOBAL")
        cmip6_simulations = cmip6_simulations.assign(product="output")

        # keep only the latest version of each dataset
        cmip6_simulations = cmip6_simulations.sort_values("version").drop_duplicates(
            subset=["source", "experiment", "ensemble", "table", "variable", "grid_label"],
            keep="last",
        )
        # filter simulations that don't have all variables requested (on a single grid)
        cmip6_simulations = cmip6_simulations.groupby(
            ["source", "experiment", "ensemble", "grid_label"]
        ).filter(lambda x: set(context["variable"]) == (set(x["variable"])))
        # filter simulations that don't have both historical & projection
        cmip6_simulations = cmip6_simulations.groupby(
            ["source", "ensemble", "grid_label"]
        ).filter(lambda x: set(context["experiment"]).issubset(set(x["experiment"])))
        if cmip6_simulations.empty:
            msg = "No CMIP6 simulations found for the given context."
            logger.warning(msg)
            return cmip6_simulations

        if self.member_selection == "first":
            cmip6_simulations = self._select_one_member_per_source(cmip6_simulations)

        cmip6_simulations = (
            cmip6_simulations.groupby(
                [
                    "institute",
                    "source",
                    "ensemble",
                    "experiment",
                    "project",
                    "grid_label",
                    "domain",
                    "product",
                ]
            )
            .agg(lambda x: x.tolist())
            .reset_index()
        )
        if save_simulations:
            cmip6_simulations.to_csv(save_simulations, index=False)
        return cmip6_simulations


def _get_filename_from_cmip6_context(
    output_dir: str,
    aoi_n: str,
    data_product: DataProduct,
    institute: str,
    source: str,
    experiment: str,
    ensemble: str,
    aggregation: Aggregation,
    tmin: str,
    tmax: str,
) -> str:
    """Internal function. Get the name of the output file given a search context."""
    return f"{output_dir}/{aoi_n}_{data_product.product_name}_{institute}_{source}_{experiment}_{ensemble}_{aggregation.value}_{tmin}_{tmax}.nc"


def get_cmip6_context_from_filename(filename: str) -> Simulation:
    """Get CMIP6 context given a simulation filename.

    Parameters
    ----------
    filename: str
        Filename containing CMIP6 context of the simulation.

    Returns
    -------
    Simulation
        Main CMIP6 context information of the simulation.
    """
    return Simulation.from_filename(filename)


def get_cmip6(
    aoi: list[gpd.GeoDataFrame],
    cmip6_simulations: pd.DataFrame,
    historical_period: tuple[int, int] = (1980, 2005),
    evaluation_period: tuple[int, int] = (2006, 2019),
    projection_period: tuple[int, int] | None = (2071, 2100),
    aggregation: Aggregation = Aggregation.MONTHLY_MEAN,  # type: ignore[assignment]
    output_dir: str | None = None,
    chunks: dict[str, int] | None = None,
) -> None:
    """
    Get CMIP6 data for given regions, variables and periods. Uses google cloud storage to retrieve data.
    It also regrids the data to the given baseline dataset.

    You have one file gathering all requested files per:
    - area of interest,
    - period
    - institute / model / experiment / ensemble.

    Parameters
    ----------
    aoi: list[gpd.GeoDataFrame]
        List of GeoDataFrames defining the areas of interest.
    cmip6_simulations: pd.DataFrame
        DataFrame containing the CMIP6 simulations to retrieve. Typically the output of the `list_available_simulations` method from the `CMIP6Context` class.
    historical_period: tuple[int, int]
        Interval of years to use for the baseline period.
    evaluation_period: tuple[int, int]
        Interval of years to use for the evaluation period.
    projection_period: tuple[int, int] | None
        Interval of years to use for the projection period. If None, no projection period will be used (can be used if you need to do only evaluation)
    aggregation: Aggregation
        Aggregation method to use for aggregating the data.
    output_dir: str | None
        Directory to save the output files.
    chunks: dict[str, int] | None
        Chunking strategy to use for the data. Keys must be one / combination of "time", "lat", "lon".

    Returns
    -------
    None
    """

    data_product = DataProduct.CMIP6

    # Default values of chunks
    if chunks is None:
        chunks = {"time": 100, "lat": 400, "lon": 400}

    # Create output directory
    output_dir = _check_output_dir(output_dir, f"./results/{data_product.product_name}")

    # Get AOIs information
    aois_names, aois_bounds = get_aoi_informations(aoi)
    aois_bounds = extend_bounds(aois_bounds)

    gcfs = connect_to_gcfs()

    # Retrieve data
    cmip6_ds = {}
    group_keys = ("institute", "source", "ensemble", "experiment")
    for _, row in cmip6_simulations.iterrows():
        group_name = (row.institute, row.source, row.ensemble, row.experiment)
        logger.info("Preparing CMIP6 data for %s.", group_name)
        mapper = [gcfs.get_mapper(datanode) for datanode in row.datanode]
        cmip6_ds[group_name] = prep_dataset(
            xr.merge(
                [
                    xr.open_zarr(m, decode_times=TIME_CODER, consolidated=True)
                    for m in mapper
                ]
            )
            .assign_coords(dict(zip(group_keys, group_name, strict=True)))
            .chunk(chunks=chunks),
            DataProduct.CMIP6,
        )

    # Define time periods
    periods_years = [historical_period, evaluation_period, projection_period]
    periods_names = ["baseline", "evaluation", "projection"]

    for period_year, period_name in zip(periods_years, periods_names, strict=False):
        tmin, tmax = split_period(period_year)
        for (institute, source, ensemble, experiment), ds in cmip6_ds.items():
            logger.info(
                "Extracting CMIP6 data for simulation: %s, %s, %s, %s",
                institute,
                source,
                ensemble,
                experiment,
            )
            for aoi_n, aoi_b in zip(aois_names, aois_bounds, strict=False):
                logger.info(
                    "Extracting CMIP6 data for %s period, years %s to %s, for the area of interest '%s'",
                    period_name,
                    tmin,
                    tmax,
                    aoi_n,
                )
                output_file = _get_filename_from_cmip6_context(
                    output_dir,
                    aoi_n,
                    data_product,
                    institute,
                    source,
                    experiment,
                    ensemble,
                    aggregation,
                    tmin,
                    tmax,
                )
                if Path(output_file).is_file():
                    logger.info("CMIP6 data for %s already exists.", output_file)
                    continue
                ds_period = sel_period(ds, tmin, tmax)
                if ds_period.sizes["time"] == 0:
                    continue
                ds_aoi = ds_period.rio.set_spatial_dims(
                    x_dim="lon", y_dim="lat"
                ).rio.clip_box(*aoi_b.to_numpy()[0])
                if aggregation != Aggregation.MONTHLY_MEAN:
                    msg = "Currently only monthly-means aggregation available!"
                    raise ValueError(msg)
                ds_clim = get_monthly_climatology(ds_aoi)
                simulation = Simulation(
                    product=data_product,
                    aoi_n=aoi_n,
                    institute=institute,
                    source=source,
                    ensemble=ensemble,
                    experiment=experiment,
                    aggregation=aggregation,
                )
                ds_clim.attrs.update(
                    SimulationFile(
                        simulation=simulation,
                        period=(int(tmin[:4]), int(tmax[:4])),
                        path=Path(output_file),
                    ).to_attrs()
                )
                ds_clim.to_netcdf(output_file)
