"""Spatial referencing helpers built on top of SnowIn's contributor core."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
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
from ._validate_reference import (
    REFERENCE_CONTRIBUTOR_DIM,
    declared_expected_phase,
    require_boolean_mask,
    require_grid_aligned,
    require_pair,
    require_yx,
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
        epsg = resolve_epsg_code(
            pair.coords.get("spatial_ref", pair.data_vars.get("spatial_ref"))
        )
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
        expected = (
            declared_expected_phase(
                "stations['expected_phase']", stations["expected_phase"]
            )
            if "expected_phase" in stations
            else None
        )
        return ids, xs, ys, expected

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


def _sample_window(
    phase: xr.DataArray,
    window: dict[str, slice],
    *,
    support_mask: xr.DataArray | None,
    weight: xr.DataArray | None,
    incidence: xr.DataArray | None,
    aggregate: Callable[[np.ndarray], float],
) -> tuple[float, float, float, int, int]:
    """Aggregate phase, weight and incidence over one station window.

    A pixel is valid when its phase is finite, the support mask allows it, and
    its weight (if any) is finite and positive. Returns observed phase, weight,
    incidence, the valid pixel count and the total pixel count.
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

    n_valid, n_total = int(np.sum(valid)), int(phase_win.size)
    if n_valid == 0:
        return np.nan, np.nan, np.nan, n_valid, n_total
    observed = float(aggregate(phase_win[valid]))
    weight_value = float(aggregate(weight_win[valid]))
    incidence_value = np.nan
    if incidence is not None:
        incidence_win = np.asarray(incidence.isel(window).values, dtype=np.float64)
        incidence_valid = valid & np.isfinite(incidence_win)
        if np.any(incidence_valid):
            incidence_value = float(aggregate(incidence_win[incidence_valid]))
    return observed, weight_value, incidence_value, n_valid, n_total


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
    require_canonical_phase(phase.attrs, phase_variable)
    if support_mask is not None:
        require_grid_aligned("support_mask", support_mask, phase)
        require_boolean_mask("support_mask", support_mask)

    ids, xs, ys, exp_values = _parse_station_table(stations, pair=pair)
    n_stations = len(ids)
    if expected_phase is not None:
        exp_values = declared_expected_phase("expected_phase", expected_phase)
        if exp_values.size != n_stations:
            raise ValueError("expected_phase length must match number of stations")

    weight = pair.get(weight_variable) if weight_variable else None
    incidence = pair.get(incidence_variable) if incidence_variable else None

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
        (
            obs_out[idx],
            wt_out[idx],
            inc_out[idx],
            valid_counts[idx],
            total_counts[idx],
        ) = _sample_window(
            phase,
            window,
            support_mask=support_mask,
            weight=weight,
            incidence=incidence,
            aggregate=aggregate,
        )
        reasons.append("eligible" if valid_counts[idx] else "no_valid_window_pixels")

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
    if exp_values is not None:
        data_vars["expected_phase"] = xr.DataArray(
            exp_values.astype(SCIENCE_FLOAT_DTYPE),
            dims=dim,
            attrs={"units": "rad", "phase_difference_definition": PHASE_DEFINITION},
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
    if (
        isinstance(min_pixels, bool)
        or not isinstance(min_pixels, int)
        or min_pixels < 1
    ):
        raise ValueError("min_pixels must be an integer >= 1")
    require_yx(phase, phase_variable)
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

    # Snow-free samples: finite phase inside the mask, with positive weight if given.
    # For median and mean the weights only filter pixels; they do not weight.
    phase_arr = np.asarray(phase.values, dtype=np.float64)
    mask_arr = np.asarray(snow_free_mask.values, dtype=bool)
    valid = mask_arr & np.isfinite(phase_arr)
    if weights is not None:
        wt_arr = np.asarray(weights.values, dtype=np.float64)
        valid &= np.isfinite(wt_arr) & (wt_arr > 0.0)
    else:
        wt_arr = np.ones_like(phase_arr, dtype=np.float64)
    n_valid = int(np.sum(valid))

    # Expected dry-snow phase is zero over snow-free ground, so residual = phase
    if n_valid < min_pixels:
        offset, total_weight = np.nan, 0.0
        status = "UNSUPPORTED_INSUFFICIENT_SNOW_FREE_PIXELS"
    else:
        offset = aggregate_offset(phase_arr[valid], wt_arr[valid], method)
        total_weight = (
            float(np.sum(wt_arr[valid]))
            if method == COHERENCE_WEIGHTED_METHOD
            else float(n_valid)
        )
        status = "SUPPORTED_SNOW_FREE_MASK"
    estimate = offset_estimate(
        method=method,
        offset=offset,
        total_weight=total_weight,
        eligible_count=n_valid,
        contributor_count=int(np.sum(mask_arr)),
        status=status,
    )

    # apply_reference_offset references 'phase', so pass the requested variable as 'phase'
    work_pair = (
        pair if phase_variable == "phase" else pair.assign(phase=pair[phase_variable])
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
    phase = require_pair(pair, phase_variable)
    if isinstance(terms, (str, bytes)) or not isinstance(terms, Sequence):
        raise TypeError("terms must be a sequence of ramp term names")
    term_names = tuple(dict.fromkeys(terms))
    if not term_names or any(t not in _RAMP_ALLOWED_TERMS for t in term_names):
        raise ValueError(
            f"terms must be a non-empty subset of {sorted(_RAMP_ALLOWED_TERMS)}"
        )
    require_yx(phase, phase_variable)
    require_canonical_phase(pair.attrs, "pair")
    require_canonical_phase(phase.attrs, phase_variable)
    if "z" in term_names:
        if dem is None:
            raise ValueError("ramp term 'z' requires an aligned 2-D dem DataArray")
        require_grid_aligned("dem", dem, phase)
    if mask is not None:
        require_grid_aligned("mask", mask, phase)
        require_boolean_mask("mask", mask)
    if weights is not None:
        require_grid_aligned("weights", weights, phase)

    # Fit the ramp to phase minus any expected (modeled) phase
    phase_arr = np.asarray(phase.values, dtype=np.float64)
    if expected_phase is not None:
        require_grid_aligned("expected_phase", expected_phase, phase)
        residual_arr = phase_arr - declared_expected_phase(
            "expected_phase", expected_phase
        ).reshape(phase_arr.shape)
    else:
        residual_arr = phase_arr

    valid = np.isfinite(residual_arr)
    if mask is not None:
        valid &= np.asarray(mask.values, dtype=bool)
    z_arr = np.asarray(dem.values, dtype=np.float64) if "z" in term_names else None
    if z_arr is not None:
        valid &= np.isfinite(z_arr)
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
        # Centered sample of each term, scaled to unit spread (constant keeps scale 1)
        centered = {
            "constant": np.ones(n_valid, dtype=np.float64),
            "x": xx[valid] - x0,
            "y": yy[valid] - y0,
        }
        if z_arr is not None:
            centered["z"] = z_arr[valid] - z0
        scales = np.asarray(
            [max(float(np.std(centered[t])), 1.0) for t in term_names], dtype=np.float64
        )
        design = np.column_stack(
            [centered[t] / s for t, s in zip(term_names, scales, strict=True)]
        )
        # Weighted least squares: scale rows by sqrt(weight)
        sqrt_w = np.sqrt(w_arr[valid])
        sol_scaled, _, rank_int, _ = np.linalg.lstsq(
            design * sqrt_w[:, None], residual_arr[valid] * sqrt_w, rcond=None
        )
        rank = int(rank_int)
        if rank < n_terms:
            coeffs = np.full(n_terms, np.nan, dtype=np.float64)
            rms = float("nan")
            status = "UNSUPPORTED_RANK_DEFICIENT"
        else:
            coeffs = sol_scaled / scales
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
    require_pair(pair, phase_variable)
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
    result.attrs = {
        **pair.attrs,
        "phase_reference_method": "linear_ramp",
        "phase_reference_status": ramp_estimate.attrs.get("ramp_status", "UNKNOWN"),
        "ramp_terms": json.dumps(terms),
        "ramp_coefficients": json.dumps(coeffs, sort_keys=True),
        "ramp_residual_rms_rad": float(ramp_estimate["ramp_residual_rms"].item()),
    }
    return preserve_close_callback(pair, result)


__all__ = [
    "apply_reference_ramp",
    "estimate_reference_ramp",
    "extract_station_contributors",
    "reference_to_snow_free_mask",
]
