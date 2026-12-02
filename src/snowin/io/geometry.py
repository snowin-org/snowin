"""Prepared-DEM geometry for SnowIn local-incidence calculations.

Private elevation, geoid, normal and LOS calculations retain Float64 for
coordinate-based interpolation and Rasterio reprojection. Coordinates and
affine transforms retain geospatial precision; public incidence is Float32.
"""

from __future__ import annotations

import math
from importlib import import_module
from pathlib import Path
from typing import Literal

import numpy as np
import xarray as xr

from .._precision import SCIENCE_FLOAT_DTYPE
from ._geometry_dask import (
    _dask_incidence_array,
    _dask_scalar_3d_array,
    _normalize_geometry_chunks,
)

DEMSource = Literal["nisar_cop30", "cop30", "tandem30", "srtm30"]
"""Named prepared DEM inputs supported by SnowIn geometry."""


_DEM_SOURCE_METADATA: dict[DEMSource, dict[str, str]] = {
    "nisar_cop30": {
        "label": "NISAR Copernicus DEM",
        "product": "Modified Copernicus DEM for NISAR",
        "vertical_datum": "WGS84 ellipsoid",
        "height_reference": "ellipsoidal",
    },
    "cop30": {
        "label": "COP30 DEM",
        "product": "Copernicus DEM GLO-30",
        "vertical_datum": "EGM2008",
        "height_reference": "orthometric",
    },
    "tandem30": {
        "label": "TanDEM-X 30 m DEM",
        "product": "TanDEM-X 30 m DEM",
        "vertical_datum": "WGS84-G1150",
        "height_reference": "ellipsoidal",
    },
    "srtm30": {
        "label": "SRTM 30 m DEM",
        "product": "SRTM 30 m DEM",
        "vertical_datum": "EGM96",
        "height_reference": "orthometric",
    },
}

_METRE_UNITS = {"m", "meter", "meters", "metre", "metres"}


def _require_rasterio():
    try:
        return import_module("rasterio")
    except ImportError as exc:
        raise ImportError(
            "Raster-based DEM and CRS operations require SnowIn's optional "
            "'geometry' extra (rasterio)"
        ) from exc


def _progress(message: str, enabled: bool) -> None:
    """Emit a small user-facing progress message for slow I/O/geometry work."""
    if enabled:
        print(f"[snowin] {message}", flush=True)


def _validate_dem_source(source: str) -> DEMSource:
    if source not in _DEM_SOURCE_METADATA:
        supported = ", ".join(_DEM_SOURCE_METADATA)
        raise ValueError(f"dem_source must be one of: {supported}")
    return source


def _dem_metadata_key(value: object) -> str:
    return " ".join(str(value).strip().casefold().replace("_", " ").split())


def _validate_dem_units(
    units: object,
    *,
    label: str,
    required: bool,
) -> None:
    if units is None or (isinstance(units, str) and not units.strip()):
        if required:
            raise ValueError(f"{label} must declare elevation units of metres")
        return
    if not isinstance(units, str) or units.strip().casefold() not in _METRE_UNITS:
        raise ValueError(f"{label} must use elevation units of metres; got {units!r}")


def _regular_axis_spacing(name: str, coordinate: np.ndarray) -> float:
    """Return signed spacing after checking a finite, regular 1-D axis."""
    raw_coordinate = np.asarray(coordinate)
    try:
        values = np.asarray(raw_coordinate, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} coordinates must be finite numeric values") from exc
    if values.ndim != 1 or values.size < 2:
        raise ValueError(f"{name} coordinates must be 1-D with at least two values")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} coordinates must contain only finite values")
    differences = np.diff(values)
    if not (np.all(differences > 0) or np.all(differences < 0)):
        raise ValueError(f"{name} coordinates must be strictly monotonic")

    spacing = float(np.median(differences))
    coordinate_dtype = raw_coordinate.dtype
    precision = (
        np.finfo(coordinate_dtype).eps
        if coordinate_dtype.kind == "f"
        else np.finfo(float).eps
    )
    absolute_tolerance = precision * max(1.0, float(np.max(np.abs(values))))
    if not np.allclose(
        differences,
        spacing,
        rtol=1e-6,
        atol=absolute_tolerance,
    ):
        raise ValueError(f"{name} coordinates must be regularly spaced")
    return spacing


def _integer_epsg_code(value: object) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("DEM DataArray epsg_code must be an integer EPSG code")
    try:
        code = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "DEM DataArray epsg_code must be an integer EPSG code"
        ) from exc
    try:
        if float(value) != code or code <= 0:
            raise ValueError("DEM DataArray epsg_code must be an integer EPSG code")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "DEM DataArray epsg_code must be an integer EPSG code"
        ) from exc
    return code


def _validate_dem_array_metadata(
    dem: xr.DataArray, dem_source: DEMSource
) -> dict[str, object]:
    """Reject source declarations that contradict metadata on a DEM array."""
    _validate_dem_units(dem.attrs.get("units"), label="DEM DataArray", required=True)
    metadata = _DEM_SOURCE_METADATA[dem_source]
    allowed_values = {
        "dem_source": {
            _dem_metadata_key(dem_source),
            _dem_metadata_key(metadata["label"]),
            _dem_metadata_key(metadata["product"]),
        },
        "dem_product": {_dem_metadata_key(metadata["product"])},
        "vertical_datum": {_dem_metadata_key(metadata["vertical_datum"])},
        "height_reference": {_dem_metadata_key(metadata["height_reference"])},
    }
    aliases = {
        ("vertical_datum", "wgs84 ellipsoid"): {"ellipsoid", "ellipsoidal"},
        ("vertical_datum", "egm2008"): {"egm2008 orthometric", "egm2008 geoid"},
        ("vertical_datum", "egm96"): {"egm96 orthometric", "egm96 geoid"},
        ("height_reference", "ellipsoidal"): {"ellipsoid", "wgs84 ellipsoid"},
        ("height_reference", "orthometric"): {"geoid", "geoid referenced"},
    }
    for name, accepted in allowed_values.items():
        value = dem.attrs.get(name)
        if value is None:
            continue
        normalized = _dem_metadata_key(value)
        aliases_for_value = set().union(
            *(
                values
                for (field, expected), values in aliases.items()
                if field == name and expected in accepted
            )
        )
        if normalized not in accepted | aliases_for_value:
            raise ValueError(
                f"DEM DataArray metadata {name}={value!r} conflicts with "
                f"dem_source={dem_source!r} ({metadata['product']})"
            )
    if "epsg_code" in dem.attrs:
        _integer_epsg_code(dem.attrs["epsg_code"])
    return dict(dem.attrs)


def _sorted_axis(
    coordinate: np.ndarray, values: np.ndarray, axis: int
) -> tuple[np.ndarray, np.ndarray]:
    coordinate = np.asarray(coordinate, dtype=float)
    if coordinate.ndim != 1 or coordinate.size < 2:
        raise ValueError(
            "interpolation coordinates must be one-dimensional with at least two values"
        )
    difference = np.diff(coordinate)
    if np.all(difference > 0):
        return coordinate, values
    if np.all(difference < 0):
        return coordinate[::-1], np.flip(values, axis=axis)
    raise ValueError("interpolation coordinates must be strictly monotonic")


def compute_local_incidence(
    dem: xr.DataArray,
    los_x: np.ndarray,
    los_y: np.ndarray,
    los_z: np.ndarray,
    heights: np.ndarray,
    x_radar: np.ndarray,
    y_radar: np.ndarray,
    *,
    epsg_code: int | None = None,
    vertical_correction_m: xr.DataArray | str | Path | None = None,
    require_vertical_datum_match: bool = False,
    dem_source: DEMSource = "cop30",
    geometry_chunks: int | tuple[int, int] | None = None,
    out_of_bounds: Literal["raise", "nan"] = "raise",
    progress: bool = True,
) -> xr.DataArray:
    """Compute terrain-surface incidence from a named DEM and GUNW LOS.

    The calculation is an independent xarray-facing reimplementation of the
    verified Colorado method: a projected-metre DEM supplies a local surface
    normal, and the GUNW target-to-sensor LOS vectors are interpolated through
    their height/y/x lookup cube at each DEM surface elevation.  The returned
    angle is in SnowIn's required radians and is explicitly local.

    By default the DEM and LOS lookup are materialized and the result is eager,
    because SciPy's regular-grid interpolation is the numerical primitive. If
    ``geometry_chunks`` is supplied, SnowIn builds a prototype Dask graph that
    interpolates one output chunk at a time and returns a Dask-backed angle.
    The DEM, LOS lookup cube, and terrain normals are still loaded eagerly in
    that prototype; this option is intended for benchmarking and validation,
    not yet as a distributed geometry implementation. The DEM must declare
    metre elevation units, and its projected x/y coordinates must be finite,
    monotonic, and regularly spaced.
    """
    dem_source = _validate_dem_source(dem_source)
    _progress("computing terrain-surface incidence from DEM and GUNW LOS", progress)
    source_label = _DEM_SOURCE_METADATA[dem_source]["label"]
    dem_metadata = _validate_dem_array_metadata(dem, dem_source)
    declared_epsg = dem_metadata.get("epsg_code")
    if (
        epsg_code is not None
        and declared_epsg is not None
        and _integer_epsg_code(declared_epsg) != _integer_epsg_code(epsg_code)
    ):
        raise ValueError(
            "DEM DataArray epsg_code conflicts with the target epsg_code; "
            "reproject the DEM before local-incidence calculation"
        )
    effective_epsg = (
        _integer_epsg_code(declared_epsg)
        if declared_epsg is not None
        else (_integer_epsg_code(epsg_code) if epsg_code is not None else None)
    )
    if effective_epsg is not None:
        _validate_projected_epsg(effective_epsg, label=source_label)
    if dem.dims != ("y", "x"):
        raise ValueError(f"{source_label} must use dimensions ('y', 'x')")
    dem_height_reference = str(dem.attrs.get("height_reference", "unknown")).lower()
    if vertical_correction_m is not None:
        if isinstance(vertical_correction_m, (str, Path)):
            vertical_correction_m = _open_vertical_correction(
                vertical_correction_m,
                x=np.asarray(dem.coords["x"].data),
                y=np.asarray(dem.coords["y"].data),
                epsg_code=effective_epsg,
            )
        elif isinstance(vertical_correction_m, xr.DataArray):
            needs_reproject = (
                vertical_correction_m.dims == ("y", "x")
                and vertical_correction_m.attrs.get("epsg_code") is not None
                and (
                    vertical_correction_m.sizes != dem.sizes
                    or not vertical_correction_m.coords["x"].equals(dem.coords["x"])
                    or not vertical_correction_m.coords["y"].equals(dem.coords["y"])
                    or (
                        effective_epsg is not None
                        and _integer_epsg_code(vertical_correction_m.attrs["epsg_code"])
                        != effective_epsg
                    )
                )
            )
            if needs_reproject:
                vertical_correction_m = _open_vertical_correction(
                    vertical_correction_m,
                    x=np.asarray(dem.coords["x"].data),
                    y=np.asarray(dem.coords["y"].data),
                    epsg_code=effective_epsg,
                )
    correction_applied = vertical_correction_m is not None
    if (
        require_vertical_datum_match
        and not correction_applied
        and dem_height_reference
        not in {
            "ellipsoid",
            "ellipsoidal",
            "wgs84 ellipsoid",
        }
    ):
        raise ValueError(
            f"{source_label} heights are not declared WGS84 ellipsoidal; provide "
            "vertical_correction_m (geoid undulation added to orthometric height) "
            "or disable require_vertical_datum_match for provisional geometry"
        )
    if vertical_correction_m is not None:
        if not isinstance(vertical_correction_m, xr.DataArray):
            raise TypeError("vertical_correction_m must be an xarray.DataArray")
        if vertical_correction_m.dims != ("y", "x"):
            raise ValueError("vertical_correction_m must use dimensions ('y', 'x')")
        if vertical_correction_m.sizes != dem.sizes:
            raise ValueError("vertical_correction_m must match the DEM grid")
        if not vertical_correction_m.coords["x"].equals(dem.coords["x"]):
            raise ValueError("vertical_correction_m x coordinates must match the DEM")
        if not vertical_correction_m.coords["y"].equals(dem.coords["y"]):
            raise ValueError("vertical_correction_m y coordinates must match the DEM")
        _validate_dem_units(
            vertical_correction_m.attrs.get("units"),
            label="vertical_correction_m DataArray",
            required=True,
        )
        elevation = np.asarray(dem.data, dtype=float) + np.asarray(
            vertical_correction_m.data, dtype=float
        )
        vertical_datum_status = "corrected_with_supplied_geoid_undulation"
    else:
        elevation = np.asarray(dem.data, dtype=float)
        vertical_datum_status = (
            "matched"
            if dem_height_reference in {"ellipsoid", "ellipsoidal", "wgs84 ellipsoid"}
            else "mismatch_not_corrected"
        )
    x_coordinate = np.asarray(dem.coords["x"].data)
    y_coordinate = np.asarray(dem.coords["y"].data)
    dx = _regular_axis_spacing("x", x_coordinate)
    dy = _regular_axis_spacing("y", y_coordinate)
    x = np.asarray(x_coordinate, dtype=float)
    y = np.asarray(y_coordinate, dtype=float)
    if elevation.shape != (y.size, x.size) or x.size < 2 or y.size < 2:
        raise ValueError(
            f"{source_label} coordinates must match a 2-D grid with at least two cells"
        )

    arrays = [np.asarray(value, dtype=float) for value in (los_x, los_y, los_z)]
    heights = np.asarray(heights, dtype=float)
    x_radar = np.asarray(x_radar, dtype=float)
    y_radar = np.asarray(y_radar, dtype=float)
    expected_shape = (heights.size, y_radar.size, x_radar.size)
    if any(value.shape != expected_shape for value in arrays):
        raise ValueError(f"LOS arrays must all have shape {expected_shape}")

    if out_of_bounds not in {"raise", "nan"}:
        raise ValueError("out_of_bounds must be 'raise' or 'nan'")
    sorted_height, _ = _sorted_axis(heights, arrays[0], 0)
    sorted_y, _ = _sorted_axis(y_radar, arrays[0], 1)
    sorted_x, _ = _sorted_axis(x_radar, arrays[0], 2)
    if not np.isfinite(elevation).any():
        raise ValueError(f"{source_label} contains no finite elevation values")
    lookup_axes = (sorted_height, sorted_y, sorted_x)
    point_axes = (elevation, y, x)
    if out_of_bounds == "raise" and any(
        np.nanmin(point_axis) < lookup_axis[0]
        or np.nanmax(point_axis) > lookup_axis[-1]
        for point_axis, lookup_axis in zip(point_axes, lookup_axes)
    ):
        raise ValueError(
            f"{source_label} surface or target grid extends outside the GUNW LOS lookup cube"
        )

    _progress("interpolating GUNW LOS vectors onto the DEM surface", progress)
    sorted_arrays = []
    for values in arrays:
        _, values = _sorted_axis(heights, values, 0)
        _, values = _sorted_axis(y_radar, values, 1)
        _, values = _sorted_axis(x_radar, values, 2)
        sorted_arrays.append(values)

    if geometry_chunks is None:
        _progress("deriving terrain normals and incidence angles", progress)
        dz_dy, dz_dx = np.gradient(elevation, dy, dx)
        normal_x = -dz_dx
        normal_y = -dz_dy
        normal_z = np.ones_like(elevation)
        magnitude = np.sqrt(normal_x**2 + normal_y**2 + normal_z**2)
        with np.errstate(invalid="ignore", divide="ignore"):
            normal_x /= magnitude
            normal_y /= magnitude
            normal_z /= magnitude
        try:
            from scipy.interpolate import RegularGridInterpolator
        except ImportError as exc:
            raise ImportError(
                "Local-incidence geometry requires SnowIn's optional "
                "'geometry' extra (scipy)"
            ) from exc

        yy, xx = np.meshgrid(y, x, indexing="ij")
        points = np.column_stack((elevation.ravel(), yy.ravel(), xx.ravel()))
        interpolated = []
        for values in sorted_arrays:
            interpolator = RegularGridInterpolator(
                (sorted_height, sorted_y, sorted_x),
                values,
                bounds_error=False,
                fill_value=np.nan,
            )
            interpolated.append(interpolator(points).reshape(elevation.shape))
        with np.errstate(invalid="ignore", divide="ignore"):
            dot = np.clip(
                interpolated[0] * normal_x
                + interpolated[1] * normal_y
                + interpolated[2] * normal_z,
                -1.0,
                1.0,
            )
            angle = np.where(dot > 0.0, np.arccos(dot), np.nan)
        angle_f32 = angle.astype(SCIENCE_FLOAT_DTYPE)
        angle_out = np.where(angle_f32 >= math.pi / 2.0, np.nan, angle_f32).astype(
            SCIENCE_FLOAT_DTYPE
        )
        geometry_execution = "eager"
        geometry_chunk_metadata = "none"
    else:
        chunk_shape = _normalize_geometry_chunks(
            geometry_chunks, (elevation.shape[0], elevation.shape[1])
        )
        _progress(
            f"building blockwise Dask incidence graph with chunks={chunk_shape}",
            progress,
        )
        angle_out = _dask_incidence_array(
            elevation,
            x,
            y,
            dx=dx,
            dy=dy,
            chunk_shape=chunk_shape,
            sorted_height=sorted_height,
            sorted_y=sorted_y,
            sorted_x=sorted_x,
            arrays=tuple(sorted_arrays),  # type: ignore[arg-type]
        )
        geometry_execution = "dask_blockwise"
        geometry_chunk_metadata = f"{chunk_shape[0]},{chunk_shape[1]}"

    result = xr.DataArray(
        angle_out,
        dims=("y", "x"),
        coords={"y": dem.coords["y"], "x": dem.coords["x"]},
        name="incidence_angle",
        attrs={
            "units": "rad",
            "incidence_angle_reference": "local",
            "long_name": f"{source_label} terrain-surface local incidence angle",
            "valid_min": 0.0,
            "valid_max": float(np.pi / 2.0),
            "valid_max_exclusive": True,
            "invalid_geometry_policy": (
                "NaN where the target-to-sensor LOS has no positive projection "
                "onto the local terrain normal"
            ),
            "los_vector_direction": "target_to_sensor",
            "los_interpolation_method": "linear",
            "dem_source": dem_metadata.get("dem_source", dem_source),
            "dem_product": dem_metadata.get(
                "dem_product", _DEM_SOURCE_METADATA[dem_source]["product"]
            ),
            "dem_vertical_datum": dem_metadata.get(
                "vertical_datum", _DEM_SOURCE_METADATA[dem_source]["vertical_datum"]
            ),
            "dem_height_reference": dem_metadata.get(
                "height_reference",
                _DEM_SOURCE_METADATA[dem_source]["height_reference"],
            ),
            "los_height_reference": "WGS84 ellipsoid",
            "vertical_datum_status": vertical_datum_status,
            "vertical_correction_definition": (
                "ellipsoidal_height = orthometric_height + geoid_undulation"
                if correction_applied
                else "not applied"
            ),
            "vertical_correction_source": (
                vertical_correction_m.attrs.get("source", "supplied DataArray")
                if correction_applied
                else "none"
            ),
            "dem_grid_alignment": dem.attrs.get("dem_grid_alignment", "unknown"),
            "dem_resampling_method": dem.attrs.get("dem_resampling_method", "none"),
            "definition": (
                "angle between a target-to-sensor GUNW LOS vector and the "
                "DEM-derived local terrain normal"
            ),
            "geometry_execution": geometry_execution,
            "geometry_chunks": geometry_chunk_metadata,
        },
    )
    if epsg_code is not None:
        result.attrs["epsg_code"] = int(epsg_code)
    return result


def _validate_projected_epsg(epsg_code: int, *, label: str) -> None:
    """Reject geographic CRSs (degrees) when projected metre slopes are required."""
    for module_name, attr_name in (("rasterio.crs", "CRS"), ("pyproj", "CRS")):
        try:
            module = import_module(module_name)
            crs_cls = getattr(module, attr_name)
            crs = crs_cls.from_epsg(int(epsg_code))
        except Exception:
            continue
        if not crs.is_projected:
            raise ValueError(
                f"{label} EPSG:{int(epsg_code)} is not a projected CRS; "
                "local-incidence terrain gradients require projected metre coordinates"
            )
        return


def _coordinate_transform(x: np.ndarray, y: np.ndarray):
    _require_rasterio()
    from rasterio.transform import from_origin

    x = np.asarray(x)
    y = np.asarray(y)
    dx = abs(_regular_axis_spacing("x", x))
    dy = abs(_regular_axis_spacing("y", y))
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return from_origin(float(np.min(x) - dx / 2), float(np.max(y) + dy / 2), dx, dy)


def _axis_flip_flags(x: np.ndarray, y: np.ndarray) -> tuple[bool, bool]:
    """Return (flip_y, flip_x) needed to put a regular grid in north-up east-right order."""
    dx = _regular_axis_spacing("x", x)
    dy = _regular_axis_spacing("y", y)
    return dy > 0.0, dx < 0.0


def _apply_flips(values: np.ndarray, *, flip_y: bool, flip_x: bool) -> np.ndarray:
    result = values
    if flip_y:
        result = np.flip(result, axis=0)
    if flip_x:
        result = np.flip(result, axis=1)
    return np.ascontiguousarray(result)


def _open_vertical_correction(
    correction: str | Path | xr.DataArray,
    *,
    x: np.ndarray,
    y: np.ndarray,
    epsg_code: int | None,
) -> xr.DataArray:
    """Load geoid undulation and align it to the DEM grid.

    The correction is an elevation difference in metres, not an alternate DEM.
    A positive EGM2008 geoid undulation is added to COP30 orthometric height
    according to ``h = H + N``.  Raster inputs must carry a CRS; xarray inputs
    must carry ``epsg_code`` and metre units.
    """
    if isinstance(correction, xr.DataArray):
        if correction.dims != ("y", "x"):
            raise ValueError("vertical_correction_m must use dimensions ('y', 'x')")
        _validate_dem_units(
            correction.attrs.get("units"),
            label="vertical_correction_m DataArray",
            required=True,
        )
        if epsg_code is None:
            raise ValueError(
                "DEM must declare epsg_code when loading a vertical correction"
            )
        correction_epsg = correction.attrs.get("epsg_code")
        if correction_epsg is None:
            raise ValueError("vertical_correction_m DataArray must declare epsg_code")
        if (
            int(correction_epsg) == int(epsg_code)
            and np.array_equal(correction.coords["x"].data, x)
            and np.array_equal(correction.coords["y"].data, y)
        ):
            return correction
        source_values = np.asarray(correction.data, dtype=float)
        source_x = np.asarray(correction.coords["x"].data)
        source_y = np.asarray(correction.coords["y"].data)
        flip_src_y, flip_src_x = _axis_flip_flags(source_x, source_y)
        source_values = _apply_flips(
            source_values, flip_y=flip_src_y, flip_x=flip_src_x
        )
        _require_rasterio()
        from rasterio.crs import CRS

        source_crs = CRS.from_epsg(_integer_epsg_code(correction_epsg))
        source_transform = _coordinate_transform(source_x, source_y)
        source_label = "xarray.DataArray"
    else:
        _require_rasterio()
        import rasterio

        with rasterio.open(Path(correction).expanduser()) as source:
            source_values = source.read(1).astype(float)
            source_crs = source.crs
            source_transform = source.transform
            source_nodata = source.nodata
            source_units = source.units[0] if source.units else None
            _validate_dem_units(
                source_units,
                label="vertical correction raster",
                required=False,
            )
            if source_crs is None:
                raise ValueError("vertical correction raster is missing its CRS")
            if source_nodata is not None and np.isfinite(source_nodata):
                source_values[source_values == source_nodata] = np.nan
        source_label = str(Path(correction).expanduser().resolve())

    if epsg_code is None:
        raise ValueError(
            "DEM must declare epsg_code when loading a vertical correction"
        )
    _require_rasterio()
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    target = np.full((y.size, x.size), np.nan, dtype=float)
    valid_source = np.isfinite(source_values).astype(float)
    source_filled = np.where(np.isfinite(source_values), source_values, 0.0)
    flip_dst_y, flip_dst_x = _axis_flip_flags(x, y)
    target_transform = _coordinate_transform(x, y)
    weights = np.zeros_like(target, dtype=float)
    reproject(
        source_filled,
        target,
        src_transform=source_transform,
        src_crs=source_crs,
        dst_transform=target_transform,
        dst_crs=CRS.from_epsg(int(epsg_code)),
        resampling=Resampling.bilinear,
    )
    reproject(
        valid_source,
        weights,
        src_transform=source_transform,
        src_crs=source_crs,
        dst_transform=target_transform,
        dst_crs=CRS.from_epsg(int(epsg_code)),
        resampling=Resampling.bilinear,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        target = target / weights
    target[weights <= 0] = np.nan
    target = _apply_flips(target, flip_y=flip_dst_y, flip_x=flip_dst_x)
    if not np.isfinite(target).any():
        raise ValueError("vertical correction raster does not overlap the DEM grid")
    return xr.DataArray(
        target,
        dims=("y", "x"),
        coords={"y": y, "x": x},
        name="geoid_undulation",
        attrs={
            "units": "m",
            "epsg_code": int(epsg_code),
            "correction_quantity": "geoid_undulation",
            "source": source_label,
        },
    )


def _open_dem(
    dem: str | Path | xr.DataArray,
    *,
    x: np.ndarray,
    y: np.ndarray,
    epsg_code: int,
    dem_source: DEMSource = "cop30",
) -> xr.DataArray:
    """Read/reproject a named metre-elevation DEM onto the GUNW phase grid.

    DataArray inputs must declare metre units. Raster unit metadata, when
    present, must also declare metres; an untagged raster relies on the
    explicitly selected ``dem_source`` product declaration.
    """
    dem_source = _validate_dem_source(dem_source)
    metadata = _DEM_SOURCE_METADATA[dem_source]
    source_label = metadata["label"]
    if isinstance(dem, xr.DataArray):
        source_attrs = _validate_dem_array_metadata(dem, dem_source)
        if dem.dims != ("y", "x"):
            raise ValueError(f"{source_label} must use dimensions ('y', 'x')")
        dem_epsg = dem.attrs.get("epsg_code")
        if dem_epsg is None:
            raise ValueError(f"{source_label} DataArray must declare epsg_code")
        dem_epsg = _integer_epsg_code(dem_epsg)
        if (
            dem_epsg == epsg_code
            and np.array_equal(dem.coords["x"].data, x)
            and np.array_equal(dem.coords["y"].data, y)
        ):
            result = dem.copy()
            result.attrs.setdefault("horizontal_datum", "WGS84")
            result.attrs.setdefault("vertical_datum", metadata["vertical_datum"])
            result.attrs.setdefault("height_reference", metadata["height_reference"])
            result.attrs.setdefault("dem_source", dem_source)
            result.attrs.setdefault("dem_product", metadata["product"])
            result.attrs["epsg_code"] = dem_epsg
            result.attrs["dem_grid_alignment"] = "already_aligned"
            result.attrs["dem_resampling_method"] = "none"
            return result
        source_values = np.asarray(dem.data, dtype=float)
        source_x = np.asarray(dem.coords["x"].data)
        source_y = np.asarray(dem.coords["y"].data)
        source_crs = dem_epsg
    else:
        source_attrs = {}
        _require_rasterio()
        import rasterio

        with rasterio.open(Path(dem).expanduser()) as source:
            source_values = source.read(1).astype(float)
            source_x = None
            source_y = None
            source_crs = source.crs
            source_transform = source.transform
            source_nodata = source.nodata
            source_units = source.units[0] if source.units else None
            _validate_dem_units(
                source_units,
                label=f"{source_label} raster",
                required=False,
            )
            if source_crs is None:
                raise ValueError(f"{source_label} raster is missing its CRS")
            if source_nodata is not None and np.isfinite(source_nodata):
                source_values[source_values == source_nodata] = np.nan

    _require_rasterio()
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    if source_x is not None:
        flip_src_y, flip_src_x = _axis_flip_flags(source_x, source_y)
        source_values = _apply_flips(
            source_values, flip_y=flip_src_y, flip_x=flip_src_x
        )
        source_transform = _coordinate_transform(source_x, source_y)
        source_crs = CRS.from_epsg(int(source_crs))
    destination = np.full((y.size, x.size), np.nan, dtype=float)
    valid_source = np.isfinite(source_values).astype(float)
    source_filled = np.where(np.isfinite(source_values), source_values, 0.0)
    flip_dst_y, flip_dst_x = _axis_flip_flags(x, y)
    target_transform = _coordinate_transform(x, y)
    target_crs = CRS.from_epsg(epsg_code)
    weights = np.zeros_like(destination, dtype=float)
    reproject(
        source_filled,
        destination,
        src_transform=source_transform,
        src_crs=source_crs,
        dst_transform=target_transform,
        dst_crs=target_crs,
        resampling=Resampling.bilinear,
    )
    reproject(
        valid_source,
        weights,
        src_transform=source_transform,
        src_crs=source_crs,
        dst_transform=target_transform,
        dst_crs=target_crs,
        resampling=Resampling.bilinear,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        destination = destination / weights
    destination[weights <= 0] = np.nan
    destination = _apply_flips(destination, flip_y=flip_dst_y, flip_x=flip_dst_x)
    if not np.isfinite(destination).any():
        raise ValueError(f"{source_label} does not overlap the GUNW phase grid")
    source_epsg_code = (
        int(source_crs)
        if isinstance(source_crs, (int, np.integer))
        else CRS.from_user_input(source_crs).to_epsg()
    )
    result_attrs: dict[str, object] = {
        "units": "m",
        "epsg_code": epsg_code,
        "source_epsg_code": source_epsg_code,
        "horizontal_datum": source_attrs.get("horizontal_datum", "WGS84"),
        "vertical_datum": source_attrs.get(
            "vertical_datum", metadata["vertical_datum"]
        ),
        "height_reference": source_attrs.get(
            "height_reference", metadata["height_reference"]
        ),
        "dem_source": source_attrs.get("dem_source", dem_source),
        "dem_product": source_attrs.get("dem_product", metadata["product"]),
        "dem_grid_alignment": "reprojected",
        "dem_resampling_method": "bilinear",
    }
    return xr.DataArray(
        destination,
        dims=("y", "x"),
        coords={"y": y, "x": x},
        name=f"{dem_source}_elevation",
        attrs=result_attrs,
    )


def _open_cop30_dem(
    dem: str | Path | xr.DataArray,
    *,
    x: np.ndarray,
    y: np.ndarray,
    epsg_code: int,
) -> xr.DataArray:
    """Backward-compatible COP30-specific DEM opener."""
    return _open_dem(dem, x=x, y=y, epsg_code=epsg_code, dem_source="cop30")


def interpolate_radar_grid_to_dem(
    screen: xr.DataArray,
    dem: xr.DataArray,
    *,
    vertical_correction_m: xr.DataArray | str | Path | None = None,
    epsg_code: int | None = None,
    geometry_chunks: int | tuple[int, int] | None = None,
    out_of_bounds: Literal["raise", "nan"] = "raise",
) -> xr.DataArray:
    """Interpolate a 3-D or 2-D NISAR radar-grid screen onto a prepared DEM grid.

    Supports 3-D screens with dimensions ``('radar_height', 'radar_y', 'radar_x')``
    (evaluated at ellipsoidal DEM height ``H + N``) and 2-D screens with
    dimensions ``('radar_y', 'radar_x')``. Returns a Float32 ``xarray.DataArray``
    aligned to ``dem`` on ``('y', 'x')``.
    """
    if not isinstance(screen, xr.DataArray):
        raise TypeError("screen must be an xarray.DataArray")
    if not isinstance(dem, xr.DataArray):
        raise TypeError("dem must be an xarray.DataArray")
    if dem.dims != ("y", "x"):
        raise ValueError("dem must use dimensions ('y', 'x')")
    _validate_dem_units(dem.attrs.get("units"), label="DEM DataArray", required=True)
    if out_of_bounds not in {"raise", "nan"}:
        raise ValueError("out_of_bounds must be 'raise' or 'nan'")

    declared_epsg = dem.attrs.get("epsg_code")
    effective_epsg = (
        _integer_epsg_code(declared_epsg)
        if declared_epsg is not None
        else (_integer_epsg_code(epsg_code) if epsg_code is not None else None)
    )
    if vertical_correction_m is not None:
        if isinstance(vertical_correction_m, (str, Path)):
            vertical_correction_m = _open_vertical_correction(
                vertical_correction_m,
                x=np.asarray(dem.coords["x"].data),
                y=np.asarray(dem.coords["y"].data),
                epsg_code=effective_epsg,
            )
        elif isinstance(vertical_correction_m, xr.DataArray):
            if (
                vertical_correction_m.dims == ("y", "x")
                and vertical_correction_m.attrs.get("epsg_code") is not None
                and (
                    vertical_correction_m.sizes != dem.sizes
                    or not vertical_correction_m.coords["x"].equals(dem.coords["x"])
                    or not vertical_correction_m.coords["y"].equals(dem.coords["y"])
                )
            ):
                vertical_correction_m = _open_vertical_correction(
                    vertical_correction_m,
                    x=np.asarray(dem.coords["x"].data),
                    y=np.asarray(dem.coords["y"].data),
                    epsg_code=effective_epsg,
                )
            _validate_dem_units(
                vertical_correction_m.attrs.get("units"),
                label="vertical_correction_m DataArray",
                required=True,
            )
        else:
            raise TypeError("vertical_correction_m must be an xarray.DataArray or path")
        elevation = np.asarray(dem.data, dtype=float) + np.asarray(
            vertical_correction_m.data, dtype=float
        )
    else:
        elevation = np.asarray(dem.data, dtype=float)

    x = np.asarray(dem.coords["x"].data, dtype=float)
    y = np.asarray(dem.coords["y"].data, dtype=float)
    if not np.isfinite(elevation).any():
        raise ValueError("DEM contains no finite elevation values")

    if screen.dims == ("radar_height", "radar_y", "radar_x"):
        heights = np.asarray(screen.coords["radar_height"].data, dtype=float)
        y_radar = np.asarray(screen.coords["radar_y"].data, dtype=float)
        x_radar = np.asarray(screen.coords["radar_x"].data, dtype=float)
        values = np.asarray(screen.data, dtype=float)
        sorted_height, values = _sorted_axis(heights, values, 0)
        sorted_y, values = _sorted_axis(y_radar, values, 1)
        sorted_x, values = _sorted_axis(x_radar, values, 2)
        if out_of_bounds == "raise" and any(
            np.nanmin(point_axis) < lookup_axis[0]
            or np.nanmax(point_axis) > lookup_axis[-1]
            for point_axis, lookup_axis in zip(
                (elevation, y, x), (sorted_height, sorted_y, sorted_x)
            )
        ):
            raise ValueError(
                f"DEM surface or target grid extends outside radar-grid {screen.name or 'screen'} cube"
            )
        if geometry_chunks is None:
            try:
                from scipy.interpolate import RegularGridInterpolator
            except ImportError as exc:
                raise ImportError(
                    "Radar-grid interpolation requires SnowIn's optional "
                    "'geometry' extra (scipy)"
                ) from exc
            interpolator = RegularGridInterpolator(
                (sorted_height, sorted_y, sorted_x),
                values,
                bounds_error=False,
                fill_value=np.nan,
            )
            yy, xx = np.meshgrid(y, x, indexing="ij")
            points = np.column_stack((elevation.ravel(), yy.ravel(), xx.ravel()))
            out_data = (
                interpolator(points)
                .reshape(elevation.shape)
                .astype(SCIENCE_FLOAT_DTYPE)
            )
            execution = "eager"
        else:
            chunk_shape = _normalize_geometry_chunks(
                geometry_chunks, (elevation.shape[0], elevation.shape[1])
            )
            out_data = _dask_scalar_3d_array(
                elevation,
                x,
                y,
                chunk_shape=chunk_shape,
                sorted_height=sorted_height,
                sorted_y=sorted_y,
                sorted_x=sorted_x,
                values=values,
            )
            execution = "dask_blockwise"
    elif screen.dims == ("radar_y", "radar_x"):
        y_radar = np.asarray(screen.coords["radar_y"].data, dtype=float)
        x_radar = np.asarray(screen.coords["radar_x"].data, dtype=float)
        values = np.asarray(screen.data, dtype=float)
        sorted_y, values = _sorted_axis(y_radar, values, 0)
        sorted_x, values = _sorted_axis(x_radar, values, 1)
        if out_of_bounds == "raise" and any(
            np.nanmin(point_axis) < lookup_axis[0]
            or np.nanmax(point_axis) > lookup_axis[-1]
            for point_axis, lookup_axis in zip((y, x), (sorted_y, sorted_x))
        ):
            raise ValueError(
                f"target grid extends outside 2-D radar-grid {screen.name or 'screen'}"
            )
        try:
            from scipy.interpolate import RegularGridInterpolator
        except ImportError as exc:
            raise ImportError(
                "Radar-grid interpolation requires SnowIn's optional "
                "'geometry' extra (scipy)"
            ) from exc
        interpolator = RegularGridInterpolator(
            (sorted_y, sorted_x),
            values,
            bounds_error=False,
            fill_value=np.nan,
        )
        yy, xx = np.meshgrid(y, x, indexing="ij")
        points = np.column_stack((yy.ravel(), xx.ravel()))
        out_data = (
            interpolator(points).reshape(elevation.shape).astype(SCIENCE_FLOAT_DTYPE)
        )
        execution = "eager"
    else:
        raise ValueError(
            "screen must use dimensions ('radar_height', 'radar_y', 'radar_x') "
            f"or ('radar_y', 'radar_x'); got {screen.dims!r}"
        )

    attrs = dict(screen.attrs)
    attrs.update(
        {
            "interpolated_to_grid": "dem_phase_grid",
            "interpolation_method": "linear",
            "interpolation_execution": execution,
            "out_of_bounds_policy": out_of_bounds,
            "grid_mapping": "spatial_ref",
        }
    )
    return xr.DataArray(
        out_data,
        dims=("y", "x"),
        coords={"y": dem.coords["y"], "x": dem.coords["x"]},
        name=screen.name or "radar_screen",
        attrs=attrs,
    )


__all__ = ["DEMSource", "compute_local_incidence", "interpolate_radar_grid_to_dem"]
