"""Spatial referencing helpers built on top of SnowIn's contributor core."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from importlib import import_module
from typing import Any, Literal, NamedTuple

import numpy as np
import xarray as xr

from .._phase_contract import PHASE_DEFINITION, require_canonical_phase
from .._precision import SCIENCE_FLOAT_DTYPE, as_science_float
from .._validation import (
    extract_spatial_ref,
    preserve_close_callback,
    resolve_epsg_code,
    validate_matching_spatial_ref,
)
from ._validate_reference import (
    REFERENCE_CONTRIBUTOR_DIM,
    declared_expected_phase_1d,
    declared_expected_phase_2d,
    extract_component_provenance,
    require_boolean_mask,
    require_canonical_yx_phase,
    require_grid_aligned,
    require_metre_units,
    require_pair,
    require_radian_units,
    require_unique_ids,
    require_yx,
    summarize_connected_components,
)
from .phase import (
    COHERENCE_WEIGHTED_METHOD,
    MEAN_OFFSET_METHOD,
    MEDIAN_OFFSET_METHOD,
    aggregate_offset,
    apply_reference_offset,
    offset_estimate,
)

_RAMP_ALLOWED_TERMS = {"constant", "x", "y", "z"}
_SNOW_FREE_METHODS = {
    MEAN_OFFSET_METHOD,
    MEDIAN_OFFSET_METHOD,
    COHERENCE_WEIGHTED_METHOD,
}


def _transform_lonlat_to_pair_xy(
    lons: np.ndarray,
    lats: np.ndarray,
    epsg_code: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 (lon, lat) station coordinates into pair EPSG (x, y)."""
    try:
        pyproj = import_module("pyproj")
        transformer = pyproj.Transformer.from_crs(
            "EPSG:4326", f"EPSG:{int(epsg_code)}", always_xy=True
        )
        xs, ys = transformer.transform(lons, lats)
        return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    except ImportError:
        pass
    try:
        warp = import_module("rasterio.warp")
        xs, ys = warp.transform("EPSG:4326", f"EPSG:{int(epsg_code)}", lons, lats)
        return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    except ImportError as exc:
        raise ImportError(
            "Projecting station (lon, lat) coordinates requires pyproj or rasterio; "
            "install SnowIn with the 'geometry' extra"
        ) from exc


def _parse_station_table(
    stations: Sequence[Mapping[str, Any]] | xr.Dataset,
    *,
    pair: xr.Dataset,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray | None]:
    """Extract station IDs, projected (x, y), and optional declared expected_phase.

    Stations are a Dataset of columns or a list of records (mappings).
    """
    is_table = isinstance(stations, xr.Dataset)
    if is_table:

        def column(name: str) -> np.ndarray:
            return np.asarray(stations[name].values, dtype=float).ravel()

        def has(*names: str) -> bool:
            return all(name in stations for name in names)

        missing_coords = "stations Dataset must provide ('x', 'y') or ('lon', 'lat')"
    else:
        if isinstance(stations, (str, bytes)) or not isinstance(stations, Sequence):
            raise TypeError(
                "stations must be a sequence of mappings or an xarray.Dataset"
            )
        if not stations:
            raise ValueError("stations must not be empty")

        def column(name: str) -> np.ndarray:
            return np.asarray([float(rec[name]) for rec in stations], dtype=float)

        def has(*names: str) -> bool:
            return all(name in rec for rec in stations for name in names)

        missing_coords = (
            "every station record must provide ('x', 'y') or ('lon', 'lat')"
        )

    # Station positions in the pair's projected CRS
    if has("x", "y"):
        xs, ys = column("x"), column("y")
    elif has("lon", "lat"):
        epsg = resolve_epsg_code(extract_spatial_ref(pair))
        if epsg is None:
            raise ValueError(
                "pair spatial_ref must declare epsg_code to project station lon/lat"
            )
        xs, ys = _transform_lonlat_to_pair_xy(column("lon"), column("lat"), epsg)
    else:
        raise ValueError(missing_coords)

    if is_table:
        id_name = next((n for n in ("station_id", "id") if n in stations), None)
        ids = (
            [str(v) for v in np.asarray(stations[id_name].values).ravel()]
            if id_name
            else [str(i) for i in range(xs.size)]
        )
        require_unique_ids(ids, label="stations")
        expected = (
            declared_expected_phase_1d(
                "stations['expected_phase']",
                stations["expected_phase"],
                expected_ids=ids,
            )
            if "expected_phase" in stations
            else None
        )
        return ids, xs, ys, expected

    ids = [
        str(rec.get("station_id", rec.get("id", idx)))
        for idx, rec in enumerate(stations)
    ]
    require_unique_ids(ids, label="stations")
    # Plain numbers carry no sign convention, so records may not hold expected phase
    if any("expected_phase" in rec for rec in stations):
        raise TypeError(
            "station records cannot carry expected_phase; pass it as the "
            "expected_phase argument (an xarray.DataArray declaring units and "
            "phase_difference_definition)"
        )
    return ids, xs, ys, None


def _modal_connected_component(cc_valid: np.ndarray) -> tuple[int, bool, bool]:
    """Return (modal_component, is_unconnected, is_mixed) over non-fill labels."""
    non_fill = cc_valid[cc_valid >= 0]
    if non_fill.size == 0:
        return -1, False, False
    unique, counts = np.unique(non_fill, return_counts=True)
    max_count = int(counts.max())
    tied = unique[counts == max_count]
    positive_tied = tied[tied >= 1]
    modal = int(positive_tied[0]) if positive_tied.size else int(tied[0])
    return modal, modal == 0, bool(unique.size > 1)


class _WindowSample(NamedTuple):
    observed: float
    weight: float
    incidence: float
    valid_count: int
    total_count: int
    modal_component: int
    component_unconnected: bool
    component_mixed: bool


def _pair_component_provenance(
    pair: xr.Dataset, valid: np.ndarray
) -> dict[str, object]:
    """Summarize 2-D pair connected_component labels over a valid mask when present."""
    if "connected_component" in pair and pair["connected_component"].dims == ("y", "x"):
        cc_arr = np.asarray(pair["connected_component"].values, dtype=np.int64)
        return summarize_connected_components(cc_arr[valid])
    return {}


def _sample_window(
    phase: xr.DataArray,
    window: dict[str, slice],
    *,
    support_mask: xr.DataArray | None,
    weight: xr.DataArray | None,
    incidence: xr.DataArray | None,
    connected_component: xr.DataArray | None,
    aggregate: Callable[[np.ndarray], float],
) -> _WindowSample:
    """Aggregate phase, weight, incidence, and component provenance on one window.

    A pixel is valid when its phase is finite, the support mask allows it, its
    weight (if any) is finite and positive, and its incidence (if any) is
    finite.
    """
    phase_win = np.asarray(phase.isel(window).values, dtype=np.float64)
    valid = np.isfinite(phase_win)
    if support_mask is not None:
        valid &= np.asarray(support_mask.isel(window).values, dtype=bool)
    if weight is not None:
        weight_win = np.asarray(weight.isel(window).values, dtype=np.float64)
        valid &= np.isfinite(weight_win) & (weight_win > 0.0)
    else:
        weight_win = np.ones_like(phase_win)
    if incidence is not None:
        incidence_win = np.asarray(incidence.isel(window).values, dtype=np.float64)
        valid &= np.isfinite(incidence_win)
    else:
        incidence_win = None

    n_valid, n_total = int(np.sum(valid)), int(phase_win.size)
    if n_valid == 0:
        return _WindowSample(np.nan, np.nan, np.nan, n_valid, n_total, -1, False, False)
    observed = float(aggregate(phase_win[valid]))
    weight_value = float(aggregate(weight_win[valid]))
    incidence_value = (
        float(aggregate(incidence_win[valid])) if incidence_win is not None else np.nan
    )
    if connected_component is not None:
        cc_win = np.asarray(connected_component.isel(window).values, dtype=np.int64)
        modal_cc, cc_unconnected, cc_mixed = _modal_connected_component(cc_win[valid])
    else:
        modal_cc, cc_unconnected, cc_mixed = -1, False, False
    return _WindowSample(
        observed=observed,
        weight=weight_value,
        incidence=incidence_value,
        valid_count=n_valid,
        total_count=n_total,
        modal_component=modal_cc,
        component_unconnected=cc_unconnected,
        component_mixed=cc_mixed,
    )


def extract_station_contributors(
    pair: xr.Dataset,
    stations: Sequence[Mapping[str, Any]] | xr.Dataset,
    *,
    window_size: int = 3,
    support_mask: xr.DataArray | None = None,
    phase_variable: str = "phase",
    weight_variable: str | None = "coherence",
    incidence_variable: str | None = "incidence_angle",
    connected_component_variable: str | None = "connected_component",
    aggregation: Literal["median", "mean"] = "median",
    expected_phase: xr.DataArray | None = None,
) -> xr.Dataset:
    """Extract NxN window observations at station locations for phase referencing.

    Returns a Dataset along ``reference_contributor`` containing
    ``observed_phase``, ``weights``, optional ``expected_phase``,
    ``incidence_angle``, and ``connected_component`` provenance (modal label
    plus unconnected/mixed flags without dropping ``cc == 0`` pixels),
    ``contributor_id``, ``exclusion_reason``, and window validity counts. Only
    the small ``window_size x window_size`` slices around each station are
    materialized when ``pair`` is Dask-backed.

    ``expected_phase`` must be a 1-D DataArray (one value per station, matching
    station coordinate labels if present) declaring ``units='rad'`` and
    ``phase_difference_definition``, such as the output of a
    ``compute_*_phase`` function. Plain numbers are rejected because they carry
    no sign convention.
    """
    phase = require_pair(pair, phase_variable)
    if (
        isinstance(window_size, bool)
        or not isinstance(window_size, int)
        or window_size < 1
        or window_size % 2 == 0
    ):
        raise ValueError("window_size must be a positive odd integer (e.g., 1, 3, 5)")
    if aggregation not in {"median", "mean"}:
        raise ValueError("aggregation must be 'median' or 'mean'")
    require_yx(phase, phase_variable)
    require_radian_units(phase, phase_variable)
    require_canonical_phase(phase.attrs, phase_variable)
    if support_mask is not None:
        require_grid_aligned("support_mask", support_mask, phase)
        require_boolean_mask("support_mask", support_mask)

    ids, xs, ys, exp_values = _parse_station_table(stations, pair=pair)
    n_stations = len(ids)
    if expected_phase is not None:
        exp_values = declared_expected_phase_1d(
            "expected_phase", expected_phase, expected_ids=ids
        )

    weight = pair.get(weight_variable) if weight_variable else None
    incidence = pair.get(incidence_variable) if incidence_variable else None
    if incidence is not None:
        assert incidence_variable is not None
        require_radian_units(incidence, incidence_variable)
    connected_component = (
        pair.get(connected_component_variable) if connected_component_variable else None
    )
    if connected_component is not None and connected_component.dims != ("y", "x"):
        connected_component = None

    # Grid extent, padded by half a pixel, for the outside-the-grid test
    coord_x = np.asarray(pair.coords["x"].values, dtype=float)
    coord_y = np.asarray(pair.coords["y"].values, dtype=float)
    dx = abs(float(np.median(np.diff(coord_x)))) if coord_x.size > 1 else 0.0
    dy = abs(float(np.median(np.diff(coord_y)))) if coord_y.size > 1 else 0.0
    x_min, x_max = float(np.min(coord_x)) - dx / 2.0, float(np.max(coord_x)) + dx / 2.0
    y_min, y_max = float(np.min(coord_y)) - dy / 2.0, float(np.max(coord_y)) + dy / 2.0

    half = window_size // 2
    aggregate = np.nanmedian if aggregation == "median" else np.nanmean
    obs_out = np.full(n_stations, np.nan, dtype=np.float64)
    wt_out = np.full(n_stations, np.nan, dtype=np.float64)
    inc_out = np.full(n_stations, np.nan, dtype=np.float64)
    valid_counts = np.zeros(n_stations, dtype=np.int64)
    total_counts = np.zeros(n_stations, dtype=np.int64)
    cc_out = np.full(n_stations, -1, dtype=np.int32)
    cc_unconnected_out = np.zeros(n_stations, dtype=bool)
    cc_mixed_out = np.zeros(n_stations, dtype=bool)
    reasons: list[str] = []

    for idx in range(n_stations):
        sx, sy = xs[idx], ys[idx]
        if not (
            np.isfinite(sx)
            and np.isfinite(sy)
            and x_min <= sx <= x_max
            and y_min <= sy <= y_max
        ):
            reasons.append("outside_pair_grid")
            continue
        # Window centred on the nearest pixel, clipped at the grid edge
        iy = int(np.argmin(np.abs(coord_y - sy)))
        ix = int(np.argmin(np.abs(coord_x - sx)))
        window = {
            "y": slice(max(0, iy - half), min(coord_y.size, iy + half + 1)),
            "x": slice(max(0, ix - half), min(coord_x.size, ix + half + 1)),
        }
        sample = _sample_window(
            phase,
            window,
            support_mask=support_mask,
            weight=weight,
            incidence=incidence,
            connected_component=connected_component,
            aggregate=aggregate,
        )
        obs_out[idx] = sample.observed
        wt_out[idx] = sample.weight
        inc_out[idx] = sample.incidence
        valid_counts[idx] = sample.valid_count
        total_counts[idx] = sample.total_count
        cc_out[idx] = sample.modal_component
        cc_unconnected_out[idx] = sample.component_unconnected
        cc_mixed_out[idx] = sample.component_mixed
        reasons.append("eligible" if sample.valid_count else "no_valid_window_pixels")

    with np.errstate(divide="ignore", invalid="ignore"):
        valid_frac = np.where(
            total_counts > 0, valid_counts / total_counts.astype(np.float64), np.nan
        ).astype(SCIENCE_FLOAT_DTYPE)

    dim = (REFERENCE_CONTRIBUTOR_DIM,)
    data_vars: dict[str, xr.DataArray] = {
        "contributor_id": xr.DataArray(np.asarray(ids, dtype=str), dims=dim),
        "station_x": xr.DataArray(xs, dims=dim, attrs={"units": "m"}),
        "station_y": xr.DataArray(ys, dims=dim, attrs={"units": "m"}),
        "observed_phase": xr.DataArray(
            obs_out.astype(SCIENCE_FLOAT_DTYPE),
            dims=dim,
            attrs={
                "units": "rad",
                "phase_difference_definition": PHASE_DEFINITION,
                "aggregation": aggregation,
                "window_size": window_size,
            },
        ),
        "weights": xr.DataArray(
            wt_out.astype(SCIENCE_FLOAT_DTYPE),
            dims=dim,
            attrs={"units": "1", "source_variable": weight_variable or "uniform"},
        ),
        "exclusion_reason": xr.DataArray(np.asarray(reasons, dtype=str), dims=dim),
        "window_valid_count": xr.DataArray(valid_counts, dims=dim),
        "window_total_count": xr.DataArray(total_counts, dims=dim),
        "window_valid_fraction": xr.DataArray(
            valid_frac, dims=dim, attrs={"units": "1"}
        ),
    }
    if incidence is not None:
        inc_attrs = {"units": "rad"}
        # Copy the incidence reference only if the source declares it; never guess
        if "incidence_angle_reference" in incidence.attrs:
            inc_attrs["incidence_angle_reference"] = incidence.attrs[
                "incidence_angle_reference"
            ]
        data_vars["incidence_angle"] = xr.DataArray(
            inc_out.astype(SCIENCE_FLOAT_DTYPE), dims=dim, attrs=inc_attrs
        )
    if connected_component is not None:
        data_vars["connected_component"] = xr.DataArray(
            cc_out,
            dims=dim,
            attrs={
                "units": "1",
                "fill_value": -1,
                "definition": (
                    "modal connected-component label over valid window pixels "
                    "(-1 missing/fill, 0 unconnected, >= 1 connected component)"
                ),
            },
        )
        data_vars["connected_component_unconnected"] = xr.DataArray(
            cc_unconnected_out,
            dims=dim,
            attrs={
                "units": "1",
                "definition": "True when modal station connected_component == 0",
            },
        )
        data_vars["connected_component_mixed"] = xr.DataArray(
            cc_mixed_out,
            dims=dim,
            attrs={
                "units": "1",
                "definition": (
                    "True when > 1 distinct non-fill connected_component labels "
                    "appear among valid station window pixels"
                ),
            },
        )
    if exp_values is not None:
        data_vars["expected_phase"] = xr.DataArray(
            exp_values.astype(SCIENCE_FLOAT_DTYPE),
            dims=dim,
            attrs={"units": "rad", "phase_difference_definition": PHASE_DEFINITION},
        )
    attrs: dict[str, object] = {
        "window_size": window_size,
        "aggregation": aggregation,
        "phase_variable": phase_variable,
        "phase_difference_definition": PHASE_DEFINITION,
    }
    if connected_component is not None:
        eligible_station_mask = np.asarray(
            [r == "eligible" for r in reasons], dtype=bool
        )
        attrs.update(summarize_connected_components(cc_out[eligible_station_mask]))
    return xr.Dataset(
        data_vars,
        coords={REFERENCE_CONTRIBUTOR_DIM: np.asarray(ids, dtype=str)},
        attrs=attrs,
    )


def reference_to_snow_free_mask(
    pair: xr.Dataset,
    snow_free_mask: xr.DataArray,
    *,
    method: str = MEDIAN_OFFSET_METHOD,
    weights: xr.DataArray | None = None,
    phase_variable: str = "phase",
    output_variable: str = "phase_referenced",
    min_pixels: int = 1,
) -> xr.Dataset:
    """Reference phase assuming zero dry-snow phase over snow-free pixels.

    Supports ``median_additive_offset``, ``mean_additive_offset``, and
    ``coherence_weighted_additive_offset`` (using ``weights`` or
    ``pair['coherence']``). Passing ``weights`` with an unweighted method
    raises ``ValueError``; encode pixel filtering in ``snow_free_mask``
    instead. Returns a referenced pair Dataset with auditable snow-free pixel
    support metadata while preserving ``_close``.
    """
    phase = require_pair(pair, phase_variable)
    if not isinstance(snow_free_mask, xr.DataArray) or snow_free_mask.dims != (
        "y",
        "x",
    ):
        raise TypeError("snow_free_mask must be a 2-D ('y', 'x') xarray.DataArray")
    require_boolean_mask("snow_free_mask", snow_free_mask)
    if method not in _SNOW_FREE_METHODS:
        raise ValueError(
            "method must be 'median_additive_offset', 'mean_additive_offset', "
            "or 'coherence_weighted_additive_offset'"
        )
    if weights is not None and method != COHERENCE_WEIGHTED_METHOD:
        raise ValueError(
            f"weights are only used with {COHERENCE_WEIGHTED_METHOD!r}; omit "
            f"weights for unweighted {method!r} and encode pixel filtering in "
            "snow_free_mask"
        )
    if (
        isinstance(min_pixels, bool)
        or not isinstance(min_pixels, int)
        or min_pixels < 1
    ):
        raise ValueError("min_pixels must be an integer >= 1")
    require_yx(phase, phase_variable)
    require_radian_units(phase, phase_variable)
    if snow_free_mask.sizes != phase.sizes or not (
        np.array_equal(snow_free_mask.coords["y"].data, phase.coords["y"].data)
        and np.array_equal(snow_free_mask.coords["x"].data, phase.coords["x"].data)
    ):
        raise ValueError("snow_free_mask must align with the phase grid")
    validate_matching_spatial_ref(phase, snow_free_mask, label="snow_free_mask")
    require_canonical_phase(pair.attrs, "pair")
    require_canonical_phase(phase.attrs, phase_variable)

    if weights is None and method == COHERENCE_WEIGHTED_METHOD:
        if "coherence" not in pair:
            raise ValueError(
                "coherence_weighted_additive_offset requires weights or pair['coherence']"
            )
        weights = pair["coherence"]
    if weights is not None:
        require_grid_aligned("weights", weights, phase)

    phase_arr = np.asarray(phase.values, dtype=np.float64)
    mask_arr = np.asarray(snow_free_mask.values, dtype=bool)
    valid = mask_arr & np.isfinite(phase_arr)
    wt_arr: np.ndarray | None = None
    if weights is not None:
        wt_arr = np.asarray(weights.values, dtype=np.float64)
        valid &= np.isfinite(wt_arr) & (wt_arr > 0.0)
    n_valid = int(np.sum(valid))

    # Expected dry-snow phase is zero over snow-free ground, so residual = phase
    if n_valid < min_pixels:
        offset, total_weight = np.nan, 0.0
        status = "UNSUPPORTED_INSUFFICIENT_SNOW_FREE_PIXELS"
    else:
        valid_weights = (
            wt_arr[valid] if wt_arr is not None else np.ones(n_valid, dtype=np.float64)
        )
        offset = aggregate_offset(phase_arr[valid], valid_weights, method)
        total_weight = (
            float(np.sum(valid_weights))
            if method == COHERENCE_WEIGHTED_METHOD
            else float(n_valid)
        )
        status = "SUPPORTED_SNOW_FREE_MASK"

    extra_attrs = _pair_component_provenance(pair, valid) or None

    estimate = offset_estimate(
        method=method,
        offset=offset,
        total_weight=total_weight,
        eligible_count=n_valid,
        contributor_count=int(np.sum(mask_arr)),
        status=status,
        extra_attrs=extra_attrs,
    )
    result = apply_reference_offset(
        pair,
        estimate,
        phase_variable=phase_variable,
        output_variable=output_variable,
    )
    result.attrs["snow_free_pixel_count"] = n_valid
    result.attrs["snow_free_min_pixels"] = min_pixels
    return result


def _fit_weighted_ramp(
    residual_valid: np.ndarray,
    w_valid: np.ndarray,
    w_sum: float,
    centered: Mapping[str, np.ndarray],
    term_names: tuple[str, ...],
) -> tuple[np.ndarray, int, float, str]:
    """Solve centered/scaled weighted least squares for linear ramp coefficients."""
    n_terms = len(term_names)
    if residual_valid.size < n_terms:
        return (
            np.full(n_terms, np.nan, dtype=np.float64),
            0,
            float("nan"),
            "UNSUPPORTED_INSUFFICIENT_SAMPLES",
        )
    scales_list: list[float] = []
    for term in term_names:
        if term == "constant":
            scales_list.append(1.0)
        else:
            w_std = float(
                np.sqrt(
                    np.sum(w_valid * (centered[term] ** 2), dtype=np.float64) / w_sum
                )
            )
            scales_list.append(w_std if w_std > 0.0 else 1.0)
    scales = np.asarray(scales_list, dtype=np.float64)
    design = np.column_stack(
        [centered[t] / s for t, s in zip(term_names, scales, strict=True)]
    )
    sqrt_w = np.sqrt(w_valid)
    sol_scaled, _, rank_int, _ = np.linalg.lstsq(
        design * sqrt_w[:, None], residual_valid * sqrt_w, rcond=None
    )
    rank = int(rank_int)
    if rank < n_terms:
        return (
            np.full(n_terms, np.nan, dtype=np.float64),
            rank,
            float("nan"),
            "UNSUPPORTED_RANK_DEFICIENT",
        )
    coeffs = sol_scaled / scales
    err = residual_valid - design @ sol_scaled
    rms = float(np.sqrt(np.sum(w_valid * (err**2), dtype=np.float64) / w_sum))
    return coeffs, rank, rms, "SUPPORTED"


def estimate_reference_ramp(
    pair: xr.Dataset,
    *,
    mask: xr.DataArray | None = None,
    terms: Sequence[str] = ("constant", "x", "y"),
    dem: xr.DataArray | None = None,
    weights: xr.DataArray | None = None,
    phase_variable: str = "phase",
    expected_phase: xr.DataArray | None = None,
) -> xr.Dataset:
    """Fit a planar or elevation-dependent linear reference ramp in Float64.

    Terms must be a non-empty subset of ``('constant', 'x', 'y', 'z')``
    (``'z'`` requires an aligned metre-unit ``dem``). Coordinates are centered
    on the weighted valid-pixel centroid and scaled by weighted standard
    deviation prior to weighted least squares for numerical conditioning;
    raw physical coefficients are returned alongside rank and weighted RMS
    residual diagnostics.
    """
    phase = require_pair(pair, phase_variable)
    if isinstance(terms, (str, bytes)) or not isinstance(terms, Sequence):
        raise TypeError("terms must be a sequence of ramp term names")
    term_names = tuple(dict.fromkeys(terms))
    if not term_names or any(t not in _RAMP_ALLOWED_TERMS for t in term_names):
        raise ValueError(
            f"terms must be a non-empty subset of {sorted(_RAMP_ALLOWED_TERMS)}"
        )
    phase = require_canonical_yx_phase(pair, phase_variable)
    if "z" in term_names:
        if dem is None:
            raise ValueError("ramp term 'z' requires an aligned 2-D dem DataArray")
        require_grid_aligned("dem", dem, phase)
        require_metre_units(dem, "dem")
    if mask is not None:
        require_grid_aligned("mask", mask, phase)
        require_boolean_mask("mask", mask)
    if weights is not None:
        require_grid_aligned("weights", weights, phase)

    # Fit the ramp to phase minus any expected (modeled) phase
    phase_arr = np.asarray(phase.values, dtype=np.float64)
    if expected_phase is not None:
        residual_arr = phase_arr - declared_expected_phase_2d(
            "expected_phase", expected_phase, phase
        )
    else:
        residual_arr = phase_arr

    valid = np.isfinite(residual_arr)
    if mask is not None:
        valid &= np.asarray(mask.values, dtype=bool)
    z_arr = np.asarray(dem.values, dtype=np.float64) if "z" in term_names else None
    if z_arr is not None:
        valid &= np.isfinite(z_arr)
    w_arr: np.ndarray | None = None
    if weights is not None:
        w_arr = np.asarray(weights.values, dtype=np.float64)
        valid &= np.isfinite(w_arr) & (w_arr > 0.0)

    n_valid = int(np.sum(valid))
    coord_y = np.asarray(phase.coords["y"].values, dtype=np.float64)
    coord_x = np.asarray(phase.coords["x"].values, dtype=np.float64)
    yy, xx = np.meshgrid(coord_y, coord_x, indexing="ij")

    # Center on the weighted valid-pixel centroid so the constant term is
    # orthogonal to centered linear coordinates in the weighted inner product.
    if n_valid > 0:
        w_valid = (
            w_arr[valid] if w_arr is not None else np.ones(n_valid, dtype=np.float64)
        )
        w_sum = float(np.sum(w_valid, dtype=np.float64))
        x_valid = xx[valid]
        y_valid = yy[valid]
        x0 = float(np.sum(w_valid * x_valid, dtype=np.float64) / w_sum)
        y0 = float(np.sum(w_valid * y_valid, dtype=np.float64) / w_sum)
        z_valid = z_arr[valid] if z_arr is not None else None
        z0 = (
            float(np.sum(w_valid * z_valid, dtype=np.float64) / w_sum)
            if z_valid is not None
            else 0.0
        )
        centered = {
            "constant": np.ones(n_valid, dtype=np.float64),
            "x": x_valid - x0,
            "y": y_valid - y0,
        }
        if z_valid is not None:
            centered["z"] = z_valid - z0
    else:
        w_valid = np.empty(0, dtype=np.float64)
        w_sum = 0.0
        x0 = float(np.mean(coord_x))
        y0 = float(np.mean(coord_y))
        z0 = 0.0
        centered = {}

    coeffs, rank, rms, status = _fit_weighted_ramp(
        residual_arr[valid], w_valid, w_sum, centered, term_names
    )

    attrs: dict[str, object] = {
        "ramp_terms": json.dumps(list(term_names)),
        "ramp_status": status,
        "ramp_origin_x": x0,
        "ramp_origin_y": y0,
        "ramp_origin_z": z0,
        "ramp_weighted": weights is not None,
        "phase_difference_definition": PHASE_DEFINITION,
        "reference_method": "linear_ramp",
        **_pair_component_provenance(pair, valid),
    }

    return xr.Dataset(
        {
            "ramp_coefficient": xr.DataArray(
                coeffs,
                dims=("ramp_term",),
                coords={"ramp_term": list(term_names)},
            ),
            "ramp_residual_rms": xr.DataArray(
                SCIENCE_FLOAT_DTYPE.type(rms),
                attrs={
                    "units": "rad",
                    "definition": (
                        "weighted root-mean-square residual over valid fit samples"
                        if weights is not None
                        else "root-mean-square residual over valid fit samples"
                    ),
                },
            ),
            "ramp_rank": xr.DataArray(int(rank)),
            "ramp_sample_count": xr.DataArray(n_valid),
        },
        attrs=attrs,
    )


def apply_reference_ramp(
    pair: xr.Dataset,
    ramp_estimate: xr.Dataset,
    *,
    dem: xr.DataArray | None = None,
    phase_variable: str = "phase",
    output_variable: str = "phase_referenced",
) -> xr.Dataset:
    """Subtract an estimated linear phase ramp from a pair Dataset lazily."""
    phase_raw = require_pair(pair, phase_variable)
    require_yx(phase_raw, phase_variable)
    require_radian_units(phase_raw, phase_variable)
    if (
        not isinstance(ramp_estimate, xr.Dataset)
        or "ramp_coefficient" not in ramp_estimate
    ):
        raise TypeError(
            "ramp_estimate must be a Dataset returned by estimate_reference_ramp"
        )
    require_canonical_phase(pair.attrs, "pair")
    require_canonical_phase(phase_raw.attrs, phase_variable)
    require_canonical_phase(ramp_estimate.attrs, "ramp_estimate")

    phase = as_science_float(phase_raw)
    terms = [str(t) for t in ramp_estimate.coords["ramp_term"].values]
    coeffs = {
        term: float(ramp_estimate["ramp_coefficient"].sel(ramp_term=term).item())
        for term in terms
    }
    supported = ramp_estimate.attrs.get("ramp_status") == "SUPPORTED" and all(
        np.isfinite(val) for val in coeffs.values()
    )

    if not supported:
        referenced = xr.full_like(phase, np.nan).rename(output_variable)
        ramp_surface = xr.full_like(phase, np.nan).rename("reference_ramp_rad")
    else:
        # Each term's basis, centered on the origin used in the fit
        basis: dict[str, object] = {
            "constant": 1.0,
            "x": phase.coords["x"].astype(np.float64)
            - float(ramp_estimate.attrs["ramp_origin_x"]),
            "y": phase.coords["y"].astype(np.float64)
            - float(ramp_estimate.attrs["ramp_origin_y"]),
        }
        if "z" in coeffs:
            if dem is None:
                raise ValueError("applying a 'z' ramp term requires an aligned dem")
            require_grid_aligned("dem", dem, phase)
            require_metre_units(dem, "dem")
            basis["z"] = dem.astype(np.float64) - float(
                ramp_estimate.attrs["ramp_origin_z"]
            )
        ramp_surface = xr.zeros_like(phase, dtype=np.float64)
        for term in ("constant", "x", "y", "z"):
            if term in coeffs:
                ramp_surface = ramp_surface + coeffs[term] * basis[term]
        ramp_surface = as_science_float(ramp_surface).rename("reference_ramp_rad")
        referenced = as_science_float(phase - ramp_surface).rename(output_variable)

    ramp_surface.attrs = {
        "units": "rad",
        "phase_difference_definition": PHASE_DEFINITION,
        "ramp_terms": json.dumps(terms),
    }
    referenced.attrs = {
        **phase.attrs,
        "units": "rad",
        "source_phase_variable": phase_variable,
        "phase_reference_method": "linear_ramp",
        "reference_status": ramp_estimate.attrs.get("ramp_status", "UNKNOWN"),
        "ramp_terms": json.dumps(terms),
    }
    result = pair.copy(deep=False)
    result[output_variable] = referenced
    result["reference_ramp_rad"] = ramp_surface
    result["reference_estimate_supported"] = xr.DataArray(
        bool(supported),
        attrs={
            "scope": "global_reference_estimate",
            "meaning": "linear ramp reference is supported for this pair",
        },
    )
    component_provenance = extract_component_provenance(ramp_estimate.attrs)
    result.attrs = {
        **pair.attrs,
        "phase_reference_method": "linear_ramp",
        "phase_reference_status": ramp_estimate.attrs.get("ramp_status", "UNKNOWN"),
        "ramp_terms": json.dumps(terms),
        "ramp_coefficients": json.dumps(coeffs, sort_keys=True),
        "ramp_residual_rms_rad": float(ramp_estimate["ramp_residual_rms"].item()),
        "reference_source_phase_variable": phase_variable,
        **component_provenance,
    }
    return preserve_close_callback(pair, result)


__all__ = [
    "apply_reference_ramp",
    "estimate_reference_ramp",
    "extract_station_contributors",
    "reference_to_snow_free_mask",
]
