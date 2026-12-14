"""Spatial referencing helpers built on top of SnowIn's contributor core."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any, Literal

import numpy as np
import xarray as xr

from .._phase_contract import PHASE_DEFINITION, require_canonical_phase
from .._precision import SCIENCE_FLOAT_DTYPE, as_science_float
from .._validation import (
    preserve_close_callback,
    resolve_epsg_code,
    validate_matching_spatial_ref,
)
from .phase import (
    COHERENCE_WEIGHTED_METHOD,
    MEAN_OFFSET_METHOD,
    MEDIAN_OFFSET_METHOD,
    REFERENCE_CONTRIBUTOR_DIM,
    apply_reference_offset,
)

_RAMP_ALLOWED_TERMS = {"constant", "x", "y", "z"}
_ANGLE_UNITS = {"rad", "radian", "radians"}


def _require_grid_aligned(name: str, value: object, phase: xr.DataArray) -> None:
    """Reject a 2-D input that is not on the phase grid.

    Sizes must match, and any x/y coordinates the input carries must equal the
    phase coordinates, so inputs are never combined by position by accident.
    """
    if not isinstance(value, xr.DataArray) or value.dims != ("y", "x"):
        raise TypeError(f"{name} must be a 2-D ('y', 'x') xarray.DataArray")
    if value.sizes != phase.sizes:
        raise ValueError(f"{name} must match the phase grid size")
    for dim in ("y", "x"):
        if dim in value.coords and not np.array_equal(
            value.coords[dim].values, phase.coords[dim].values
        ):
            raise ValueError(f"{name} {dim} coordinates differ from the phase grid")
    validate_matching_spatial_ref(phase, value, label=name)


def _require_boolean_mask(name: str, mask: xr.DataArray) -> None:
    # A float mask with NaN would otherwise cast to all-True
    if mask.dtype.kind != "b":
        raise TypeError(f"{name} must contain boolean values")


def _declared_expected_phase(name: str, value: object) -> np.ndarray:
    """Return expected phase values only if they declare units and sign convention."""
    if not isinstance(value, xr.DataArray):
        raise TypeError(
            f"{name} must be an xarray.DataArray declaring units='rad' and "
            "phase_difference_definition; compute_*_phase returns one"
        )
    if value.attrs.get("units") not in _ANGLE_UNITS:
        raise ValueError(f"{name} must declare radians in its units metadata")
    require_canonical_phase(value.attrs, name)
    return np.asarray(value.values, dtype=float).ravel()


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
            "Projecting station (lon, lat) coordinates requires pyproj or rasterio"
        ) from exc


def _parse_station_table(
    stations: Sequence[Mapping[str, Any]] | xr.Dataset,
    *,
    pair: xr.Dataset,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray | None]:
    """Extract station IDs, projected (x, y), and optional expected_phase."""
    if isinstance(stations, xr.Dataset):
        if "x" in stations and "y" in stations:
            xs = np.asarray(stations["x"].values, dtype=float).ravel()
            ys = np.asarray(stations["y"].values, dtype=float).ravel()
        elif "lon" in stations and "lat" in stations:
            sr = pair.coords.get("spatial_ref", pair.data_vars.get("spatial_ref"))
            epsg = resolve_epsg_code(sr)
            if epsg is None:
                raise ValueError(
                    "pair spatial_ref must declare epsg_code to project station lon/lat"
                )
            xs, ys = _transform_lonlat_to_pair_xy(
                np.asarray(stations["lon"].values, dtype=float).ravel(),
                np.asarray(stations["lat"].values, dtype=float).ravel(),
                epsg,
            )
        else:
            raise ValueError(
                "stations Dataset must provide ('x', 'y') or ('lon', 'lat')"
            )
        n = xs.size
        if "station_id" in stations:
            ids = [str(v) for v in np.asarray(stations["station_id"].values).ravel()]
        elif "id" in stations:
            ids = [str(v) for v in np.asarray(stations["id"].values).ravel()]
        else:
            ids = [str(i) for i in range(n)]
        exp = (
            _declared_expected_phase(
                "stations['expected_phase']", stations["expected_phase"]
            )
            if "expected_phase" in stations
            else None
        )
        return ids, xs, ys, exp

    if isinstance(stations, (str, bytes)) or not isinstance(stations, Sequence):
        raise TypeError("stations must be a sequence of mappings or an xarray.Dataset")
    if not stations:
        raise ValueError("stations must not be empty")

    has_xy = all("x" in rec and "y" in rec for rec in stations)
    has_lonlat = all("lon" in rec and "lat" in rec for rec in stations)
    if has_xy:
        xs = np.asarray([float(rec["x"]) for rec in stations], dtype=float)
        ys = np.asarray([float(rec["y"]) for rec in stations], dtype=float)
    elif has_lonlat:
        sr = pair.coords.get("spatial_ref", pair.data_vars.get("spatial_ref"))
        epsg = resolve_epsg_code(sr)
        if epsg is None:
            raise ValueError(
                "pair spatial_ref must declare epsg_code to project station lon/lat"
            )
        xs, ys = _transform_lonlat_to_pair_xy(
            np.asarray([float(rec["lon"]) for rec in stations], dtype=float),
            np.asarray([float(rec["lat"]) for rec in stations], dtype=float),
            epsg,
        )
    else:
        raise ValueError(
            "every station record must provide ('x', 'y') or ('lon', 'lat')"
        )
    ids = [
        str(rec.get("station_id", rec.get("id", idx)))
        for idx, rec in enumerate(stations)
    ]
    # Plain numbers carry no sign convention, so records may not hold expected phase
    if any("expected_phase" in rec for rec in stations):
        raise TypeError(
            "station records cannot carry expected_phase; pass it as the "
            "expected_phase argument (an xarray.DataArray declaring units and "
            "phase_difference_definition)"
        )
    return ids, xs, ys, None


def extract_station_contributors(
    pair: xr.Dataset,
    stations: Sequence[Mapping[str, Any]] | xr.Dataset,
    *,
    window_size: int = 3,
    support_mask: xr.DataArray | None = None,
    phase_variable: str = "phase",
    weight_variable: str | None = "coherence",
    incidence_variable: str | None = "incidence_angle",
    aggregation: Literal["median", "mean"] = "median",
    expected_phase: xr.DataArray | None = None,
) -> xr.Dataset:
    """Extract NxN window observations at station locations for phase referencing.

    Returns a Dataset along ``reference_contributor`` containing
    ``observed_phase``, ``weights``, optional ``expected_phase`` and
    ``incidence_angle``, ``contributor_id``, ``exclusion_reason``, and window
    validity counts. Only the small ``window_size x window_size`` slices around
    each station are materialized when ``pair`` is Dask-backed.

    ``expected_phase`` must be a DataArray (one value per station) declaring
    ``units='rad'`` and ``phase_difference_definition``, such as the output of a
    ``compute_*_phase`` function. Plain numbers are rejected because they carry
    no sign convention.
    """
    if not isinstance(pair, xr.Dataset) or phase_variable not in pair:
        raise TypeError(f"pair must be an xarray.Dataset containing {phase_variable!r}")
    if (
        isinstance(window_size, bool)
        or not isinstance(window_size, int)
        or window_size < 1
        or window_size % 2 == 0
    ):
        raise ValueError("window_size must be a positive odd integer (e.g., 1, 3, 5)")
    if aggregation not in {"median", "mean"}:
        raise ValueError("aggregation must be 'median' or 'mean'")

    phase = pair[phase_variable]
    if phase.dims != ("y", "x"):
        raise ValueError(
            f"{phase_variable!r} must use dimensions ('y', 'x'); got {phase.dims!r}"
        )
    require_canonical_phase(phase.attrs, phase_variable)
    if support_mask is not None:
        _require_grid_aligned("support_mask", support_mask, phase)
        _require_boolean_mask("support_mask", support_mask)

    ids, xs, ys, table_expected = _parse_station_table(stations, pair=pair)
    n_stations = len(ids)

    if expected_phase is not None:
        exp_values = _declared_expected_phase("expected_phase", expected_phase)
        if exp_values.size != n_stations:
            raise ValueError("expected_phase length must match number of stations")
    else:
        exp_values = table_expected

    coord_x = np.asarray(pair.coords["x"].values, dtype=float)
    coord_y = np.asarray(pair.coords["y"].values, dtype=float)
    dx = abs(float(np.median(np.diff(coord_x)))) if coord_x.size > 1 else 0.0
    dy = abs(float(np.median(np.diff(coord_y)))) if coord_y.size > 1 else 0.0
    x_min, x_max = float(np.min(coord_x)) - dx / 2.0, float(np.max(coord_x)) + dx / 2.0
    y_min, y_max = float(np.min(coord_y)) - dy / 2.0, float(np.max(coord_y)) + dy / 2.0

    half = window_size // 2
    has_weight = weight_variable is not None and weight_variable in pair
    has_inc = incidence_variable is not None and incidence_variable in pair
    agg_fn = np.nanmedian if aggregation == "median" else np.nanmean

    obs_out = np.full(n_stations, np.nan, dtype=np.float64)
    wt_out = np.full(n_stations, np.nan, dtype=np.float64)
    inc_out = np.full(n_stations, np.nan, dtype=np.float64)
    valid_counts = np.zeros(n_stations, dtype=np.int64)
    total_counts = np.zeros(n_stations, dtype=np.int64)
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
        iy = int(np.argmin(np.abs(coord_y - sy)))
        ix = int(np.argmin(np.abs(coord_x - sx)))
        y_slice = slice(max(0, iy - half), min(coord_y.size, iy + half + 1))
        x_slice = slice(max(0, ix - half), min(coord_x.size, ix + half + 1))

        p_win = np.asarray(phase.isel(y=y_slice, x=x_slice).values, dtype=np.float64)
        total_counts[idx] = int(p_win.size)
        valid = np.isfinite(p_win)
        if support_mask is not None:
            m_win = np.asarray(
                support_mask.isel(y=y_slice, x=x_slice).values, dtype=bool
            )
            valid &= m_win
        if has_weight:
            assert weight_variable is not None
            w_win = np.asarray(
                pair[weight_variable].isel(y=y_slice, x=x_slice).values,
                dtype=np.float64,
            )
            valid &= np.isfinite(w_win) & (w_win > 0.0)
        else:
            w_win = np.ones_like(p_win, dtype=np.float64)

        n_valid = int(np.sum(valid))
        valid_counts[idx] = n_valid
        if n_valid == 0:
            reasons.append("no_valid_window_pixels")
            continue
        obs_out[idx] = float(agg_fn(p_win[valid]))
        wt_out[idx] = float(agg_fn(w_win[valid]))
        if has_inc:
            assert incidence_variable is not None
            i_win = np.asarray(
                pair[incidence_variable].isel(y=y_slice, x=x_slice).values,
                dtype=np.float64,
            )
            inc_valid = valid & np.isfinite(i_win)
            if np.any(inc_valid):
                inc_out[idx] = float(agg_fn(i_win[inc_valid]))
        reasons.append("eligible")

    with np.errstate(divide="ignore", invalid="ignore"):
        valid_frac = (
            valid_counts.astype(np.float64) / total_counts.astype(np.float64)
        ).astype(SCIENCE_FLOAT_DTYPE)
    valid_frac = np.where(total_counts > 0, valid_frac, np.nan).astype(
        SCIENCE_FLOAT_DTYPE
    )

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
    if has_inc:
        assert incidence_variable is not None
        inc_attrs = {"units": "rad"}
        # Copy the incidence reference only if the source declares it; never guess
        source_reference = pair[incidence_variable].attrs.get(
            "incidence_angle_reference"
        )
        if source_reference is not None:
            inc_attrs["incidence_angle_reference"] = source_reference
        data_vars["incidence_angle"] = xr.DataArray(
            inc_out.astype(SCIENCE_FLOAT_DTYPE), dims=dim, attrs=inc_attrs
        )
    if exp_values is not None:
        data_vars["expected_phase"] = xr.DataArray(
            exp_values.astype(SCIENCE_FLOAT_DTYPE),
            dims=dim,
            attrs={
                "units": "rad",
                "phase_difference_definition": PHASE_DEFINITION,
            },
        )
    return xr.Dataset(
        data_vars,
        coords={REFERENCE_CONTRIBUTOR_DIM: np.asarray(ids, dtype=str)},
        attrs={
            "window_size": window_size,
            "aggregation": aggregation,
            "phase_variable": phase_variable,
            "phase_difference_definition": PHASE_DEFINITION,
        },
    )


def reference_to_snow_free_mask(
    pair: xr.Dataset,
    snow_free_mask: xr.DataArray,
    *,
    method: str = MEDIAN_OFFSET_METHOD,
    weights: xr.DataArray | None = None,
    phase_variable: str = "phase",
    min_pixels: int = 1,
) -> xr.Dataset:
    """Reference phase assuming zero dry-snow phase over snow-free pixels.

    Supports ``median_additive_offset``, ``mean_additive_offset``, and
    ``coherence_weighted_additive_offset`` (using ``weights`` or
    ``pair['coherence']``). Returns a referenced pair Dataset with auditable
    snow-free pixel support metadata while preserving ``_close``.
    """
    if not isinstance(pair, xr.Dataset) or phase_variable not in pair:
        raise TypeError(f"pair must be an xarray.Dataset containing {phase_variable!r}")
    if not isinstance(snow_free_mask, xr.DataArray) or snow_free_mask.dims != (
        "y",
        "x",
    ):
        raise TypeError("snow_free_mask must be a 2-D ('y', 'x') xarray.DataArray")
    if snow_free_mask.dtype.kind != "b":
        raise TypeError("snow_free_mask must contain boolean values")
    if method not in {
        MEAN_OFFSET_METHOD,
        MEDIAN_OFFSET_METHOD,
        COHERENCE_WEIGHTED_METHOD,
    }:
        raise ValueError(
            "method must be 'median_additive_offset', 'mean_additive_offset', "
            "or 'coherence_weighted_additive_offset'"
        )
    if (
        isinstance(min_pixels, bool)
        or not isinstance(min_pixels, int)
        or min_pixels < 1
    ):
        raise ValueError("min_pixels must be an integer >= 1")

    phase = pair[phase_variable]
    if phase.dims != ("y", "x"):
        raise ValueError(
            f"{phase_variable!r} must use dimensions ('y', 'x'); got {phase.dims!r}"
        )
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
        _require_grid_aligned("weights", weights, phase)

    # apply_reference_offset references 'phase', so pass the requested variable as 'phase'
    work_pair = (
        pair if phase_variable == "phase" else pair.assign(phase=pair[phase_variable])
    )

    # Compute masked snow-free samples (1-D) for auditable offset estimation
    phase_arr = np.asarray(phase.values, dtype=np.float64)
    mask_arr = np.asarray(snow_free_mask.values, dtype=bool)
    valid = mask_arr & np.isfinite(phase_arr)
    if weights is not None:
        wt_arr = np.asarray(weights.values, dtype=np.float64)
        valid &= np.isfinite(wt_arr) & (wt_arr > 0.0)
    else:
        wt_arr = np.ones_like(phase_arr, dtype=np.float64)

    n_valid = int(np.sum(valid))
    if n_valid < min_pixels:
        estimate = xr.Dataset(
            {
                "reference_offset_rad": xr.DataArray(SCIENCE_FLOAT_DTYPE.type(np.nan)),
                "reference_total_weight": xr.DataArray(SCIENCE_FLOAT_DTYPE.type(0.0)),
                "reference_eligible_count": xr.DataArray(n_valid),
            },
            attrs={
                "reference_method": method,
                "reference_offset_units": "rad",
                "phase_difference_definition": PHASE_DEFINITION,
                "reference_status": "UNSUPPORTED_INSUFFICIENT_SNOW_FREE_PIXELS",
                "reference_contributor_count": int(np.sum(mask_arr)),
                "reference_eligible_count": n_valid,
            },
        )
        estimate["reference_offset_rad"].attrs.update(
            units="rad", phase_difference_definition=PHASE_DEFINITION
        )
        # Ensure apply_reference_offset marks unsupported cleanly
        estimate["reference_eligible_count"] = xr.DataArray(0)
    else:
        p_valid = phase_arr[valid]
        w_valid = wt_arr[valid]
        if method == MEDIAN_OFFSET_METHOD:
            offset = float(np.median(p_valid))
            total_w = float(n_valid)
        elif method == MEAN_OFFSET_METHOD:
            offset = float(np.mean(p_valid))
            total_w = float(n_valid)
        else:
            total_w = float(np.sum(w_valid))
            offset = float(np.sum(w_valid * p_valid) / total_w)

        estimate = xr.Dataset(
            {
                "reference_offset_rad": xr.DataArray(SCIENCE_FLOAT_DTYPE.type(offset)),
                "reference_total_weight": xr.DataArray(
                    SCIENCE_FLOAT_DTYPE.type(total_w)
                ),
                "reference_eligible_count": xr.DataArray(n_valid),
            },
            attrs={
                "reference_method": method,
                "reference_offset_units": "rad",
                "phase_difference_definition": PHASE_DEFINITION,
                "reference_status": "SUPPORTED_SNOW_FREE_MASK",
                "reference_contributor_count": int(np.sum(mask_arr)),
                "reference_eligible_count": n_valid,
            },
        )
        estimate["reference_offset_rad"].attrs.update(
            units="rad", phase_difference_definition=PHASE_DEFINITION
        )

    result = apply_reference_offset(work_pair, estimate)
    # Put back the caller's 'phase' (or drop the stand-in if the pair had none)
    if phase_variable != "phase":
        if "phase" in pair:
            result["phase"] = pair["phase"]
        else:
            result = result.drop_vars("phase")
    result.attrs["snow_free_pixel_count"] = n_valid
    result.attrs["snow_free_min_pixels"] = min_pixels
    result.attrs["reference_source_phase_variable"] = phase_variable
    return preserve_close_callback(pair, result)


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
    (``'z'`` requires an aligned ``dem``). Coordinates are centered and scaled
    prior to weighted least squares for numerical conditioning, and raw physical
    coefficients are returned alongside rank and RMS residual diagnostics.
    """
    if not isinstance(pair, xr.Dataset) or phase_variable not in pair:
        raise TypeError(f"pair must be an xarray.Dataset containing {phase_variable!r}")
    if isinstance(terms, (str, bytes)) or not isinstance(terms, Sequence):
        raise TypeError("terms must be a sequence of ramp term names")
    term_names = tuple(dict.fromkeys(terms))
    if not term_names or any(t not in _RAMP_ALLOWED_TERMS for t in term_names):
        raise ValueError(
            f"terms must be a non-empty subset of {sorted(_RAMP_ALLOWED_TERMS)}"
        )
    phase = pair[phase_variable]
    if phase.dims != ("y", "x"):
        raise ValueError(
            f"{phase_variable!r} must use dimensions ('y', 'x'); got {phase.dims!r}"
        )
    require_canonical_phase(pair.attrs, "pair")
    require_canonical_phase(phase.attrs, phase_variable)

    if "z" in term_names:
        if dem is None:
            raise ValueError("ramp term 'z' requires an aligned 2-D dem DataArray")
        _require_grid_aligned("dem", dem, phase)
    if mask is not None:
        _require_grid_aligned("mask", mask, phase)
        _require_boolean_mask("mask", mask)
    if weights is not None:
        _require_grid_aligned("weights", weights, phase)

    phase_arr = np.asarray(phase.values, dtype=np.float64)
    if expected_phase is not None:
        _require_grid_aligned("expected_phase", expected_phase, phase)
        residual_arr = phase_arr - _declared_expected_phase(
            "expected_phase", expected_phase
        ).reshape(phase_arr.shape)
    else:
        residual_arr = phase_arr

    valid = np.isfinite(residual_arr)
    if mask is not None:
        valid &= np.asarray(mask.values, dtype=bool)
    if "z" in term_names:
        assert dem is not None
        z_arr = np.asarray(dem.values, dtype=np.float64)
        valid &= np.isfinite(z_arr)
    else:
        z_arr = None
    if weights is not None:
        w_arr = np.asarray(weights.values, dtype=np.float64)
        valid &= np.isfinite(w_arr) & (w_arr > 0.0)
    else:
        w_arr = np.ones_like(phase_arr, dtype=np.float64)

    n_valid = int(np.sum(valid))
    n_terms = len(term_names)
    coord_y = np.asarray(phase.coords["y"].values, dtype=np.float64)
    coord_x = np.asarray(phase.coords["x"].values, dtype=np.float64)
    yy, xx = np.meshgrid(coord_y, coord_x, indexing="ij")

    # Reference origin for numerical stability
    x0 = float(np.mean(coord_x))
    y0 = float(np.mean(coord_y))
    z0 = float(np.nanmean(z_arr[valid])) if (z_arr is not None and n_valid > 0) else 0.0

    if n_valid < n_terms:
        coeffs = np.full(n_terms, np.nan, dtype=np.float64)
        rank = 0
        rms = float("nan")
        status = "UNSUPPORTED_INSUFFICIENT_SAMPLES"
    else:
        columns: list[np.ndarray] = []
        scales: list[float] = []
        for term in term_names:
            if term == "constant":
                col = np.ones(n_valid, dtype=np.float64)
                scale = 1.0
            elif term == "x":
                col = xx[valid] - x0
                scale = max(float(np.std(col)), 1.0)
                col = col / scale
            elif term == "y":
                col = yy[valid] - y0
                scale = max(float(np.std(col)), 1.0)
                col = col / scale
            else:
                assert z_arr is not None
                col = z_arr[valid] - z0
                scale = max(float(np.std(col)), 1.0)
                col = col / scale
            columns.append(col)
            scales.append(scale)
        design = np.column_stack(columns)
        sqrt_w = np.sqrt(w_arr[valid])
        a_w = design * sqrt_w[:, None]
        b_w = residual_arr[valid] * sqrt_w
        sol_scaled, _, rank_int, _ = np.linalg.lstsq(a_w, b_w, rcond=None)
        rank = int(rank_int)
        if rank < n_terms:
            coeffs = np.full(n_terms, np.nan, dtype=np.float64)
            rms = float("nan")
            status = "UNSUPPORTED_RANK_DEFICIENT"
        else:
            coeffs = sol_scaled / np.asarray(scales, dtype=np.float64)
            fitted = design @ sol_scaled
            rms = float(np.sqrt(np.mean((residual_arr[valid] - fitted) ** 2)))
            status = "SUPPORTED"

    return xr.Dataset(
        {
            "ramp_coefficient": xr.DataArray(
                coeffs,
                dims=("ramp_term",),
                coords={"ramp_term": list(term_names)},
            ),
            "ramp_residual_rms": xr.DataArray(
                SCIENCE_FLOAT_DTYPE.type(rms), attrs={"units": "rad"}
            ),
            "ramp_rank": xr.DataArray(int(rank)),
            "ramp_sample_count": xr.DataArray(n_valid),
        },
        attrs={
            "ramp_terms": json.dumps(list(term_names)),
            "ramp_status": status,
            "ramp_origin_x": x0,
            "ramp_origin_y": y0,
            "ramp_origin_z": z0,
            "phase_difference_definition": PHASE_DEFINITION,
            "reference_method": "linear_ramp",
        },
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
    if not isinstance(pair, xr.Dataset) or phase_variable not in pair:
        raise TypeError(f"pair must be an xarray.Dataset containing {phase_variable!r}")
    if (
        not isinstance(ramp_estimate, xr.Dataset)
        or "ramp_coefficient" not in ramp_estimate
    ):
        raise TypeError(
            "ramp_estimate must be a Dataset returned by estimate_reference_ramp"
        )
    require_canonical_phase(pair.attrs, "pair")
    require_canonical_phase(pair[phase_variable].attrs, phase_variable)
    require_canonical_phase(ramp_estimate.attrs, "ramp_estimate")

    phase = as_science_float(pair[phase_variable])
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
        x0 = float(ramp_estimate.attrs["ramp_origin_x"])
        y0 = float(ramp_estimate.attrs["ramp_origin_y"])
        z0 = float(ramp_estimate.attrs["ramp_origin_z"])
        x_coord = phase.coords["x"].astype(np.float64) - x0
        y_coord = phase.coords["y"].astype(np.float64) - y0
        ramp_surface = xr.zeros_like(phase, dtype=np.float64)
        if "constant" in coeffs:
            ramp_surface = ramp_surface + coeffs["constant"]
        if "x" in coeffs:
            ramp_surface = ramp_surface + coeffs["x"] * x_coord
        if "y" in coeffs:
            ramp_surface = ramp_surface + coeffs["y"] * y_coord
        if "z" in coeffs:
            if dem is None:
                raise ValueError("applying a 'z' ramp term requires an aligned dem")
            _require_grid_aligned("dem", dem, phase)
            ramp_surface = ramp_surface + coeffs["z"] * (dem.astype(np.float64) - z0)
        ramp_surface = as_science_float(ramp_surface).rename("reference_ramp_rad")
        referenced = as_science_float(phase - ramp_surface).rename(output_variable)

    ramp_surface.attrs = {
        "units": "rad",
        "phase_difference_definition": PHASE_DEFINITION,
        "ramp_terms": json.dumps(terms),
    }
    referenced.attrs = dict(phase.attrs)
    referenced.attrs.update(
        {
            "units": "rad",
            "phase_reference_method": "linear_ramp",
            "reference_status": ramp_estimate.attrs.get("ramp_status", "UNKNOWN"),
            "ramp_terms": json.dumps(terms),
        }
    )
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
    result.attrs = dict(pair.attrs)
    result.attrs.update(
        {
            "phase_reference_method": "linear_ramp",
            "phase_reference_status": ramp_estimate.attrs.get("ramp_status", "UNKNOWN"),
            "ramp_terms": json.dumps(terms),
            "ramp_coefficients": json.dumps(coeffs, sort_keys=True),
            "ramp_residual_rms_rad": float(ramp_estimate["ramp_residual_rms"].item()),
        }
    )
    return preserve_close_callback(pair, result)


__all__ = [
    "apply_reference_ramp",
    "estimate_reference_ramp",
    "extract_station_contributors",
    "reference_to_snow_free_mask",
]
