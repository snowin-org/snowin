"""Shared scalar and CRS metadata validation helpers for SnowIn."""

from __future__ import annotations

import math
import threading
import weakref
from collections.abc import Callable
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


def _has_out_of_range(
    values: np.ndarray,
    *,
    lower_bound: float | None,
    lower_inclusive: bool,
    upper_exclusive: float | None,
) -> bool:
    invalid = ~np.isnan(values) & ~np.isfinite(values)
    if lower_bound is not None:
        invalid |= values < lower_bound if lower_inclusive else values <= lower_bound
    if upper_exclusive is not None:
        invalid |= values >= upper_exclusive
    return bool(np.any(invalid))


def _check_value_range_block(
    data: np.ndarray,
    *,
    lower_bound: float | None,
    lower_inclusive: bool,
    upper_exclusive: float | None,
    message: str,
) -> np.ndarray:
    # Check bounds both before and after casting to Float32 so inputs that
    # overflow to +/-Inf, underflow to 0, or round up to an exclusive upper
    # bound (e.g., pi/2 or 917 kg m-3) in Float32 are rejected consistently.
    values = np.asarray(data)
    if _has_out_of_range(
        values,
        lower_bound=lower_bound,
        lower_inclusive=lower_inclusive,
        upper_exclusive=upper_exclusive,
    ):
        raise ValueError(message)
    with np.errstate(over="ignore", under="ignore"):
        casted = values.astype(SCIENCE_FLOAT_DTYPE, copy=False)
    if _has_out_of_range(
        casted.astype(np.float64, copy=False),
        lower_bound=lower_bound,
        lower_inclusive=lower_inclusive,
        upper_exclusive=upper_exclusive,
    ):
        raise ValueError(message)
    return casted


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


def _noop_close() -> None:
    """No-op close callback for an already-closed shared handle."""


class _SharedCloseHandle:
    """Thread-safe, idempotent refcounted wrapper for a shared Dataset close handle."""

    def __init__(self, close_fn: Callable[[], None]) -> None:
        self._close_fn = close_fn
        self._lock = threading.Lock()
        self._refcount = 0
        self._closed = False

    def make_releaser(self) -> Callable[[], None]:
        with self._lock:
            if self._closed:
                return _noop_close
            self._refcount += 1
        released = False

        def _release() -> None:
            nonlocal released
            with self._lock:
                if released:
                    return
                released = True
                self._refcount -= 1
                should_close = self._refcount == 0 and not self._closed
                if should_close:
                    self._closed = True
            if should_close:
                self._close_fn()

        _release._snowin_close_handles = (self,)  # type: ignore[attr-defined]
        return _release


def _extract_close_handles(dataset: xr.Dataset) -> tuple[_SharedCloseHandle, ...]:
    """Return refcounted close handles owned by ``dataset``, upgrading if raw."""
    close_fn: Any = getattr(dataset, "_close", None)
    if close_fn is None:
        return ()
    handles = getattr(close_fn, "_snowin_close_handles", None)
    if handles is not None:
        return tuple(handles)
    handle = _SharedCloseHandle(close_fn)
    releaser = handle.make_releaser()
    dataset.set_close(releaser)
    weakref.finalize(dataset, releaser)
    return (handle,)


def preserve_close_callback(source: xr.Dataset, target: xr.Dataset) -> xr.Dataset:
    """Share source's close callback with target using refcounted ownership.

    Closing one Dataset releases only its own reference; the underlying close
    callback runs once the last live owner closes (or is garbage-collected),
    so closing a derived Dataset never invalidates a lazy HDF5 handle still
    referenced by its parent or sibling Dataset.
    """
    if target is source:
        return target
    src_close: Any = getattr(source, "_close", None)
    if src_close is None:
        return target
    # Newer xarray versions copy ``_close`` by reference inside Dataset.copy(deep=False).
    # Clear an aliased callback on target first so source and target each acquire
    # their own distinct refcounted releaser on the same underlying handle.
    if getattr(target, "_close", None) is src_close:
        target.set_close(None)
    src_handles = _extract_close_handles(source)
    if not src_handles:
        return target
    dst_existing_handles = _extract_close_handles(target)
    new_handles = tuple(h for h in src_handles if h not in dst_existing_handles)
    if not new_handles:
        return target
    dst_existing_close: Any = getattr(target, "_close", None)
    new_releasers = tuple(h.make_releaser() for h in new_handles)
    for releaser in new_releasers:
        weakref.finalize(target, releaser)
    all_handles = (*dst_existing_handles, *new_handles)

    def _composite_close() -> None:
        errors: list[BaseException] = []
        if dst_existing_close is not None:
            try:
                dst_existing_close()
            except BaseException as exc:
                errors.append(exc)
        for releaser in new_releasers:
            try:
                releaser()
            except BaseException as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    _composite_close._snowin_close_handles = all_handles  # type: ignore[attr-defined]
    target.set_close(_composite_close)
    return target
