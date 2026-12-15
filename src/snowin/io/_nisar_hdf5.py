"""Private raw HDF5 access for the NISAR product adapter."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from .._precision import SCIENCE_FLOAT_DTYPE

RADAR_GRID_GROUP = "/science/LSAR/GUNW/metadata/radarGrid"
IDENTIFICATION_GROUP = "/science/LSAR/identification"


def _require_h5py():
    try:
        return import_module("h5py")
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "NISAR HDF5 access requires SnowIn's optional 'nisar' extra"
        ) from exc


def decode_hdf5_scalar(value: Any) -> Any:
    """Decode common scalar/list values returned by h5py."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return value.tobytes().decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return decode_hdf5_scalar(value.item())
        if value.dtype.kind in {"S", "U"}:
            flat = value.flatten()
            if flat.size == 1:
                return decode_hdf5_scalar(flat[0])
            return [decode_hdf5_scalar(v) for v in flat]
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def read_scalar_hdf5(nc_file: str | Path, dataset_path: str) -> Any:
    """Read one scalar HDF5/netCDF value, returning ``None`` if absent."""
    nc_file = Path(nc_file)
    h5py = _require_h5py()
    with h5py.File(nc_file, "r") as h5:
        if dataset_path not in h5:
            return None
        value = h5[dataset_path][()]
    return decode_hdf5_scalar(value)


def read_attrs_hdf5(nc_file: str | Path, dataset_path: str) -> dict[str, Any]:
    """Read attributes for a dataset/group, returning an empty dict if absent."""
    nc_file = Path(nc_file)
    h5py = _require_h5py()
    with h5py.File(nc_file, "r") as h5:
        if dataset_path not in h5:
            return {}
        return {
            key: decode_hdf5_scalar(val) for key, val in h5[dataset_path].attrs.items()
        }


def _dataset_fill_value(dataset: Any, h5py_module: Any) -> Any:
    """Return an explicitly declared HDF5 fill value, or None if only default."""
    if "_FillValue" in dataset.attrs:
        raw_fill = np.asarray(dataset.attrs["_FillValue"])
        return raw_fill.reshape(-1)[0] if raw_fill.size else None
    try:
        dcpl = dataset.id.get_create_plist()
        user_defined = h5py_module.h5d.FILL_VALUE_USER_DEFINED
        if dcpl.fill_value_defined() == user_defined:
            return dataset.fillvalue
    except Exception:
        pass
    return None


def _read_masked_float(
    dataset: Any,
    h5py_module: Any,
    *,
    selection: Any = ...,
    dtype: Any = float,
) -> np.ndarray:
    """Read an HDF5 numeric slice as float, replacing explicit fill values with NaN."""
    raw = np.asarray(dataset[selection])
    values = np.asarray(raw, dtype=dtype)
    fill_value = _dataset_fill_value(dataset, h5py_module)
    if fill_value is None:
        return values
    try:
        float_fill = float(fill_value)
    except (TypeError, ValueError):
        return values
    if not np.isfinite(float_fill):
        return values
    if raw.dtype.kind == "f":
        with np.errstate(over="ignore", invalid="ignore"):
            target_fill = raw.dtype.type(float_fill)
        if not np.isfinite(target_fill):
            return values
        mask = raw == target_fill
    else:
        # Compare integer datasets without narrowing cast to avoid modulo wraparound.
        mask = raw == fill_value
    if np.any(mask):
        values = values.copy()
        values[mask] = np.nan
    return values


def _read_radar_los(gunw_file: Path) -> tuple[np.ndarray, ...]:
    h5py = _require_h5py()

    with h5py.File(gunw_file, "r") as h5:
        group = h5[RADAR_GRID_GROUP]
        required = (
            "heightAboveEllipsoid",
            "xCoordinates",
            "yCoordinates",
            "losUnitVectorX",
            "losUnitVectorY",
        )
        missing = [name for name in required if name not in group]
        if missing:
            raise ValueError(
                f"GUNW radar grid is missing LOS datasets: {', '.join(missing)}"
            )
        # Private geometry inputs retain Float64 for 3-D coordinate/LOS
        # interpolation. Public incidence rasters use canonical science precision.
        heights = np.asarray(group["heightAboveEllipsoid"][...], dtype=float)
        x_radar = np.asarray(group["xCoordinates"][...], dtype=float)
        y_radar = np.asarray(group["yCoordinates"][...], dtype=float)
        los_x = _read_masked_float(group["losUnitVectorX"], h5py)
        los_y = _read_masked_float(group["losUnitVectorY"], h5py)
        if "losUnitVectorZ" in group:
            los_z = _read_masked_float(group["losUnitVectorZ"], h5py)
        else:
            horizontal_squared = los_x**2 + los_y**2
            if np.any(
                ~np.isnan(horizontal_squared) & (horizontal_squared > 1.0 + 1e-6)
            ):
                raise ValueError(
                    "GUNW is missing losUnitVectorZ and its X/Y vectors cannot "
                    "define a real unit-vector Z component"
                )
            los_z = np.sqrt(np.maximum(1.0 - horizontal_squared, 0.0))
    return heights, x_radar, y_radar, los_x, los_y, los_z


def _read_radar_grid_incidence(
    gunw_file: str | Path, *, radar_cube_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Read one native ellipsoid-incidence plane and its projected grid."""
    h5py = _require_h5py()
    with h5py.File(gunw_file, "r") as h5:
        group = h5[RADAR_GRID_GROUP]
        if "incidenceAngle" not in group:
            raise ValueError(f"GUNW incidenceAngle is missing at {RADAR_GRID_GROUP}")
        source = group["incidenceAngle"]
        if source.ndim != 3:
            raise ValueError(
                f"incidenceAngle must be a height cube, got {source.shape}"
            )
        if radar_cube_index < 0 or radar_cube_index >= source.shape[0]:
            raise IndexError(
                f"radar_cube_index={radar_cube_index} is outside the height cube"
            )
        if "xCoordinates" not in group or "yCoordinates" not in group:
            raise ValueError(
                "GUNW radar grid is missing xCoordinates/yCoordinates at "
                f"{RADAR_GRID_GROUP}"
            )
        x = np.asarray(group["xCoordinates"][...], dtype=float)
        y = np.asarray(group["yCoordinates"][...], dtype=float)
        values = _read_masked_float(
            source,
            h5py,
            selection=(radar_cube_index, ...),
            dtype=SCIENCE_FLOAT_DTYPE,
        )
        if values.shape != (y.size, x.size):
            raise ValueError(
                "GUNW incidenceAngle plane shape does not match radar-grid coordinates"
            )
        attrs = {key: decode_hdf5_scalar(value) for key, value in source.attrs.items()}
    return values, x, y, attrs
