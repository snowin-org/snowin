"""Shared scalar and CRS metadata validation helpers for SnowIn."""

from __future__ import annotations

import math
from importlib import import_module
from numbers import Real
from typing import Any

import numpy as np
import xarray as xr

from ._precision import SCIENCE_FLOAT_DTYPE


def validate_finite_scalar(name: str, value: object) -> float:
    """Validate a finite real scalar, rejecting booleans and non-scalars."""
    if value is None:
        raise TypeError(f"{name} is missing; provide a finite scalar")
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite real scalar, not bool")
    if isinstance(value, np.ndarray) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def validate_positive_scalar(name: str, value: object) -> float:
    """Validate a finite positive real scalar, rejecting booleans."""
    if value is None:
        raise TypeError(f"{name} is missing; provide a finite positive value")
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite positive scalar, not bool")
    if isinstance(value, np.ndarray) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive scalar in SI units")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and > 0")
    return result


def _check_value_range_block(
    data: np.ndarray,
    *,
    lower_bound: float | None,
    lower_inclusive: bool,
    upper_exclusive: float | None,
    message: str,
) -> np.ndarray:
    # Check the supplied domain before rounding to canonical science precision.
    values = np.asarray(data)
    invalid = ~np.isnan(values) & ~np.isfinite(values)
    if lower_bound is not None:
        invalid |= values < lower_bound if lower_inclusive else values <= lower_bound
    if upper_exclusive is not None:
        invalid |= values >= upper_exclusive
    if np.any(invalid):
        raise ValueError(message)
    return values.astype(SCIENCE_FLOAT_DTYPE, copy=False)


def validate_value_range(
    value: xr.DataArray,
    *,
    name: str,
    lower_bound: float | None = None,
    lower_inclusive: bool = False,
    upper_exclusive: float | None = None,
    message: str,
) -> xr.DataArray:
    """Reject infinite or out-of-range values and cast to science precision.

    NaN is allowed. Eager values are checked now; Dask chunks are checked when
    the caller computes them.
    """
    data = value.data
    if np.dtype(data.dtype).kind not in "biuf":
        raise TypeError(f"{name} must contain real numeric values")
    bounds = dict(
        lower_bound=lower_bound,
        lower_inclusive=lower_inclusive,
        upper_exclusive=upper_exclusive,
        message=message,
    )
    if hasattr(data, "chunks"):
        checked = data.map_blocks(
            _check_value_range_block, dtype=SCIENCE_FLOAT_DTYPE, **bounds
        )
        return value.copy(data=checked)
    try:
        checked = _check_value_range_block(data, **bounds)
    except (TypeError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc) == message:
            raise
        raise TypeError(f"{name} must contain real numeric values") from exc
    return value.copy(data=checked)


def _crs_class() -> Any | None:
    """Return rasterio or pyproj CRS class if installed."""
    for module_name, attr_name in (("rasterio.crs", "CRS"), ("pyproj", "CRS")):
        try:
            return getattr(import_module(module_name), attr_name)
        except ImportError:
            continue
    return None


def synthesize_crs_wkt(epsg_code: int) -> str | None:
    """Return a CF-compatible WKT string for an EPSG code if CRS libs exist."""
    crs_cls = _crs_class()
    if crs_cls is None:
        return None
    try:
        return str(crs_cls.from_epsg(int(epsg_code)).to_wkt())
    except Exception:
        return None


def resolve_epsg_code(spatial_ref: xr.DataArray | None) -> int | None:
    """Resolve an integer EPSG code from spatial_ref attrs when available."""
    if spatial_ref is None:
        return None
    attrs = spatial_ref.attrs
    raw_epsg = attrs.get("epsg_code")
    if raw_epsg is not None and not isinstance(raw_epsg, (bool, np.bool_)):
        try:
            code = int(raw_epsg)
            if float(raw_epsg) == code and code > 0:
                return code
        except (TypeError, ValueError, OverflowError):
            pass
    crs_cls = _crs_class()
    for key in ("crs_wkt", "spatial_ref"):
        raw_crs = attrs.get(key)
        if not raw_crs:
            continue
        text = str(raw_crs).strip()
        if text.upper().startswith("EPSG:"):
            suffix = text.split(":", 1)[1].strip()
            if suffix.isdigit() and int(suffix) > 0:
                return int(suffix)
        if crs_cls is not None:
            try:
                epsg = crs_cls.from_user_input(text).to_epsg()
                if epsg is not None:
                    return int(epsg)
            except Exception:
                continue
    return None


def _extract_spatial_ref(obj: xr.DataArray | xr.Dataset) -> xr.DataArray | None:
    if isinstance(obj, xr.Dataset):
        return obj.coords.get("spatial_ref", obj.data_vars.get("spatial_ref"))
    return obj.coords.get("spatial_ref")


def validate_matching_spatial_ref(
    reference: xr.DataArray | xr.Dataset,
    candidate: xr.DataArray | xr.Dataset,
    *,
    label: str,
) -> None:
    """Verify CRS agreement when both inputs carry spatial_ref metadata."""
    ref_sr = _extract_spatial_ref(reference)
    cand_sr = _extract_spatial_ref(candidate)
    if ref_sr is None or cand_sr is None:
        return
    ref_epsg = resolve_epsg_code(ref_sr)
    cand_epsg = resolve_epsg_code(cand_sr)
    if ref_epsg is not None and cand_epsg is not None:
        if ref_epsg != cand_epsg:
            raise ValueError(
                f"{label} CRS mismatch: EPSG:{cand_epsg} != EPSG:{ref_epsg}"
            )
        return
    ref_wkt = str(
        ref_sr.attrs.get("crs_wkt") or ref_sr.attrs.get("spatial_ref") or ""
    ).strip()
    cand_wkt = str(
        cand_sr.attrs.get("crs_wkt") or cand_sr.attrs.get("spatial_ref") or ""
    ).strip()
    if ref_wkt and cand_wkt and ref_wkt != cand_wkt:
        crs_cls = _crs_class()
        if crs_cls is not None:
            try:
                if crs_cls.from_user_input(ref_wkt) == crs_cls.from_user_input(
                    cand_wkt
                ):
                    return
            except Exception:
                pass
        raise ValueError(f"{label} spatial_ref CRS metadata does not match")


def preserve_close_callback(source: xr.Dataset, target: xr.Dataset) -> xr.Dataset:
    """Attach source's close callback to target without premature cleanup."""
    close_fn: Any = getattr(source, "_close", None)
    if close_fn is not None and target is not source:
        existing: Any = getattr(target, "_close", None)
        if existing is None:
            target.set_close(close_fn)
        elif existing is not close_fn:

            def _chained_close() -> None:
                try:
                    existing()
                finally:
                    close_fn()

            target.set_close(_chained_close)
    return target
