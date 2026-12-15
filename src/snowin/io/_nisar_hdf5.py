"""Private raw HDF5 access for the NISAR product adapter."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from .._precision import SCIENCE_FLOAT_DTYPE
from .._validation import resolve_epsg_code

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


def _read_gunw_center_frequency(h5: Any, frequency: str) -> tuple[Any, dict[str, Any]]:
    """Read centerFrequency scalar and attributes from an open GUNW HDF5 handle."""
    path = f"/science/LSAR/GUNW/grids/{frequency}/centerFrequency"
    if path not in h5:
        return None, {}
    dataset = h5[path]
    value = decode_hdf5_scalar(dataset[()])
    attrs = {key: decode_hdf5_scalar(val) for key, val in dataset.attrs.items()}
    return value, attrs


def read_gunw_center_frequency_hdf5(
    gunw_file: str | Path, *, frequency: str = "frequencyA"
) -> tuple[Any, dict[str, Any]]:
    """Read centerFrequency scalar and attrs in a single HDF5 file open."""
    h5py = _require_h5py()
    with h5py.File(Path(gunw_file), "r") as h5:
        return _read_gunw_center_frequency(h5, frequency)


def _read_gunw_open_metadata(
    gunw_file: str | Path,
    *,
    frequency: str,
    read_center_frequency: bool,
) -> dict[str, Any]:
    """Read all open_gunw scalar/CRS metadata in a single HDF5 file open."""
    h5py = _require_h5py()
    with h5py.File(Path(gunw_file), "r") as h5:

        def _scalar(dataset_path: str) -> Any:
            if dataset_path not in h5:
                return None
            return decode_hdf5_scalar(h5[dataset_path][()])

        ident_metadata: dict[str, Any] = {}
        for h5_key, attr_key in (
            ("trackNumber", "track"),
            ("frameNumber", "frame"),
            ("orbitPassDirection", "orbit_pass_direction"),
            ("lookDirection", "look_direction"),
        ):
            ident_val = _scalar(f"{IDENTIFICATION_GROUP}/{h5_key}")
            if ident_val is not None:
                ident_metadata[attr_key] = ident_val

        center_frequency = None
        center_frequency_attrs: dict[str, Any] = {}
        if read_center_frequency:
            center_frequency, center_frequency_attrs = _read_gunw_center_frequency(
                h5, frequency
            )

        radar_grid_epsg = (
            _read_radar_grid_epsg(h5[RADAR_GRID_GROUP])
            if RADAR_GRID_GROUP in h5
            else None
        )
        return {
            "granule_id": _scalar(f"{IDENTIFICATION_GROUP}/granuleId"),
            "ident_metadata": ident_metadata,
            "reference_time": _scalar(
                f"{IDENTIFICATION_GROUP}/referenceZeroDopplerStartTime"
            ),
            "secondary_time": _scalar(
                f"{IDENTIFICATION_GROUP}/secondaryZeroDopplerStartTime"
            ),
            "center_frequency": center_frequency,
            "center_frequency_attrs": center_frequency_attrs,
            "radar_grid_epsg": radar_grid_epsg,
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


def _positive_epsg(value: Any) -> int | None:
    """Parse a positive integer EPSG code from an HDF5 scalar, or None."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        code = int(value)
        if float(value) == code and code > 0:
            return code
    except (TypeError, ValueError, OverflowError):
        return None
    return None


def _read_radar_grid_epsg(group: Any) -> int | None:
    """Resolve an EPSG code from a GUNW ``radarGrid`` HDF5 group, if declared."""
    proj_code: int | None = None
    if "projection" in group:
        proj_ds = group["projection"]
        proj_attrs = {
            key: decode_hdf5_scalar(val) for key, val in proj_ds.attrs.items()
        }
        proj_code = _positive_epsg(proj_attrs.get("epsg_code"))
        if proj_code is None:
            try:
                scalar = decode_hdf5_scalar(proj_ds[()])
            except Exception:
                scalar = None
            proj_code = _positive_epsg(scalar)
        if proj_code is None:

            class _AttrHolder:
                def __init__(self, attrs: dict[str, Any]) -> None:
                    self.attrs = attrs

            proj_code = resolve_epsg_code(_AttrHolder(proj_attrs))

    epsg_code: int | None = None
    if "epsg" in group:
        try:
            epsg_code = _positive_epsg(decode_hdf5_scalar(group["epsg"][()]))
        except Exception:
            epsg_code = None

    if proj_code is not None and epsg_code is not None and proj_code != epsg_code:
        raise ValueError(
            f"GUNW radarGrid projection (EPSG:{proj_code}) conflicts with "
            f"radarGrid epsg (EPSG:{epsg_code})"
        )
    return proj_code if proj_code is not None else epsg_code


def _validate_radar_grid_epsg(group: Any, expected_epsg: int | None) -> int | None:
    """Reject a GUNW ``radarGrid`` CRS that disagrees with the target EPSG."""
    radar_epsg = _read_radar_grid_epsg(group)
    if (
        expected_epsg is not None
        and radar_epsg is not None
        and radar_epsg != int(expected_epsg)
    ):
        raise ValueError(
            f"GUNW radarGrid CRS (EPSG:{radar_epsg}) does not match target CRS "
            f"(EPSG:{int(expected_epsg)})"
        )
    return radar_epsg


def _read_radar_los(
    gunw_file: Path,
    *,
    expected_epsg: int | None = None,
) -> tuple[np.ndarray, ...]:
    h5py = _require_h5py()

    with h5py.File(gunw_file, "r") as h5:
        group = h5[RADAR_GRID_GROUP]
        _validate_radar_grid_epsg(group, expected_epsg)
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


def _read_radar_grid_incidence_plane(
    gunw_file: str | Path,
    *,
    radar_cube_index: int | None = None,
    expected_epsg: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], int, float | None]:
    """Read one native ellipsoid-incidence plane, defaulting closest to 0 m."""
    h5py = _require_h5py()
    with h5py.File(gunw_file, "r") as h5:
        group = h5[RADAR_GRID_GROUP]
        _validate_radar_grid_epsg(group, expected_epsg)
        if "incidenceAngle" not in group:
            raise ValueError(f"GUNW incidenceAngle is missing at {RADAR_GRID_GROUP}")
        source = group["incidenceAngle"]
        if source.ndim != 3:
            raise ValueError(
                f"incidenceAngle must be a height cube, got {source.shape}"
            )
        heights: np.ndarray | None = None
        if "heightAboveEllipsoid" in group:
            raw_heights = _read_masked_float(group["heightAboveEllipsoid"], h5py)
            if raw_heights.ndim != 1 or raw_heights.size != source.shape[0]:
                raise ValueError(
                    "GUNW heightAboveEllipsoid must be 1-D with length matching "
                    f"incidenceAngle height axis ({source.shape[0]}); got shape "
                    f"{raw_heights.shape}"
                )
            heights = raw_heights

        if radar_cube_index is None:
            if heights is not None:
                if not np.isfinite(heights).any():
                    raise ValueError(
                        "GUNW heightAboveEllipsoid contains no finite values"
                    )
                resolved_index = int(np.nanargmin(np.abs(heights)))
                height_m: float | None = float(heights[resolved_index])
            else:
                resolved_index = 0
                height_m = None
        else:
            if isinstance(radar_cube_index, (bool, np.bool_)) or not isinstance(
                radar_cube_index, (int, np.integer)
            ):
                raise TypeError("radar_cube_index must be an integer or None")
            resolved_index = int(radar_cube_index)
            if resolved_index < 0 or resolved_index >= source.shape[0]:
                raise IndexError(
                    f"radar_cube_index={resolved_index} is outside the height cube"
                )
            height_m = (
                float(heights[resolved_index])
                if heights is not None and np.isfinite(heights[resolved_index])
                else None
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
            selection=(resolved_index, ...),
            dtype=SCIENCE_FLOAT_DTYPE,
        )
        if values.shape != (y.size, x.size):
            raise ValueError(
                "GUNW incidenceAngle plane shape does not match radar-grid coordinates"
            )
        attrs = {key: decode_hdf5_scalar(value) for key, value in source.attrs.items()}
    return values, x, y, attrs, resolved_index, height_m


def _read_radar_grid_incidence(
    gunw_file: str | Path,
    *,
    radar_cube_index: int | None = None,
    expected_epsg: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Read one native ellipsoid-incidence plane and its projected grid."""
    values, x, y, attrs, _, _ = _read_radar_grid_incidence_plane(
        gunw_file,
        radar_cube_index=radar_cube_index,
        expected_epsg=expected_epsg,
    )
    return values, x, y, attrs
