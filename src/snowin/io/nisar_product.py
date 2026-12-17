"""Read NISAR GUNW products and return SnowIn xarray variables.

Retrieval functions receive phase and incidence in SnowIn's required
units and direction; they do not read NISAR source conventions.
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import xarray as xr

from .._phase_contract import PHASE_DEFINITION
from .._precision import as_science_float
from .._validation import (
    preserve_close_callback,
    resolve_epsg_code,
    synthesize_crs_wkt,
    validate_matching_spatial_ref,
)
from ._nisar_hdf5 import (
    IDENTIFICATION_GROUP,
    RADAR_GRID_GROUP,
    _read_gunw_open_metadata,
    _read_radar_grid_incidence_plane,
    _read_radar_los,
    read_gunw_center_frequency_hdf5,
    read_scalar_hdf5,
)
from .geometry import (
    _DEM_SOURCE_METADATA,
    DEMSource,
    _compute_local_incidence_components,
    _open_dem,
    _progress,
    _validate_dem_source,
    _validate_projected_epsg,
)
from .phase_normalization import (
    NISAR_GUNW_PHASE_TRANSFORM,
    NISAR_GUNW_SOURCE_PHASE_DEFINITION,
    _build_phase_normalized_dataset,
    _iso_utc,
    _positive_scalar,
    _require_2d,
    _require_aligned,
    _serializable_attrs,
    normalize_gunw_pair,
)

_SPEED_OF_LIGHT_M_S = 299_792_458.0

_KNOWN_SOURCE_ANGLE_UNITS = {"degree", "degrees", "deg"}
_SUPPORTED_POLARIZATIONS = {"HH", "VV", "HV", "VH"}
_INCIDENCE_VARIABLE_ONLY_ATTRS = frozenset(
    {
        "units",
        "long_name",
        "standard_name",
        "description",
        "definition",
        "grid_mapping",
        "valid_min",
        "valid_max",
        "valid_max_exclusive",
        "valid_range",
        "scale_factor",
        "add_offset",
        "coordinates",
        "ancillary_variables",
        "cell_methods",
        "flag_values",
        "flag_meanings",
        "flag_masks",
        "source_variable",
        "source_units",
        "_FillValue",
        "missing_value",
        "DIMENSION_LIST",
        "DIMENSION_LABELS",
        "CLASS",
        "NAME",
        "REFERENCE_LIST",
    }
)
_PROTECTED_PAIR_DATASET_ATTRS = frozenset(
    {
        "snowin_schema_version",
        "product_kind",
        "reference_time",
        "secondary_time",
        "temporal_edge",
        "phase_difference_definition",
        "source_phase_difference_definition",
        "phase_transform",
        "wavelength_m",
        "source_granule_id",
        "source_dataset_paths",
    }
)


def _dataset_incidence_attrs(
    incidence_attrs: dict[str, Any], *, protect_pair_attrs: bool = False
) -> dict[str, Any]:
    """Filter variable-level CF/HDF5 attrs before updating Dataset.attrs."""
    excluded = (
        _INCIDENCE_VARIABLE_ONLY_ATTRS | _PROTECTED_PAIR_DATASET_ATTRS
        if protect_pair_attrs
        else _INCIDENCE_VARIABLE_ONLY_ATTRS
    )
    return {
        key: value
        for key, value in _serializable_attrs(incidence_attrs).items()
        if key not in excluded
    }


def _validate_non_negative_wrs_block(values: np.ndarray) -> np.ndarray:
    """Validate signed-integer WRS mask blocks eagerly or lazily under Dask."""
    if bool(np.any(values < 0)):
        raise ValueError("GUNW WRS mask must contain non-negative integer values")
    return values


def decode_gunw_wrs_mask(
    wrs_mask: xr.DataArray,
    *,
    fill_value: int = 255,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Decode a NISAR GUNW WRS subswath/water mask into boolean support layers.

    The low byte of the NISAR GUNW ``mask`` layer encodes three decimal digits:
    water (hundreds), reference subswath (tens), and secondary subswath (ones).
    Samples whose low byte matches ``fill_value`` (or ``NaN`` when masked on
    load) or that have either subswath digit equal to zero are marked
    unsupported in ``product_valid``. ``water_mask`` flags non-fill samples
    with a non-zero water digit. Dask backing is preserved lazily when present,
    and negative signed integers fail identically on eager and Dask inputs.
    """
    if not isinstance(wrs_mask, xr.DataArray):
        raise TypeError("wrs_mask must be an xarray.DataArray")
    if isinstance(fill_value, (bool, np.bool_)) or not isinstance(
        fill_value, (int, np.integer)
    ):
        raise TypeError("fill_value must be an integer in [0, 255]")
    fill_int = int(fill_value)
    if fill_int < 0 or fill_int > 255:
        raise ValueError("fill_value must be an integer in [0, 255]")
    if wrs_mask.dtype.kind not in "iuf":
        raise TypeError("GUNW WRS mask must contain numeric integer or float values")
    if wrs_mask.dtype.kind == "i":
        if hasattr(wrs_mask.data, "map_blocks"):
            wrs_mask = wrs_mask.copy(
                data=wrs_mask.data.map_blocks(
                    _validate_non_negative_wrs_block, dtype=wrs_mask.dtype
                )
            )
        else:
            _validate_non_negative_wrs_block(np.asarray(wrs_mask.data))

    if wrs_mask.dtype.kind == "f":
        finite = np.isfinite(wrs_mask)
        non_negative = finite & (wrs_mask >= 0)
        raw_int = wrs_mask.where(non_negative, float(fill_int)).astype(np.uint64)
    else:
        non_negative = xr.ones_like(wrs_mask, dtype=bool)
        raw_int = wrs_mask.astype(np.uint64)

    low_byte = np.bitwise_and(raw_int, np.uint64(0xFF))
    water_digit = low_byte // np.uint64(100)
    reference_subswath = (low_byte // np.uint64(10)) % np.uint64(10)
    secondary_subswath = low_byte % np.uint64(10)
    not_fill = non_negative & (low_byte != np.uint64(fill_int))

    product_valid = (
        not_fill & (reference_subswath > 0) & (secondary_subswath > 0)
    ).rename("product_valid")
    product_valid.attrs = {
        "units": "1",
        "long_name": "valid NISAR GUNW reference and secondary subswath support",
        "source_variable": str(wrs_mask.name or "mask"),
        "definition": (
            "non-fill GUNW WRS mask pixel with positive reference and secondary "
            "subswath digits"
        ),
        "grid_mapping": "spatial_ref",
    }

    water_mask = (not_fill & (water_digit > 0)).rename("water_mask")
    water_mask.attrs = {
        "units": "1",
        "long_name": "NISAR GUNW WRS water flag",
        "source_variable": str(wrs_mask.name or "mask"),
        "definition": "non-fill GUNW WRS mask pixel with positive water digit",
        "grid_mapping": "spatial_ref",
    }
    return product_valid, water_mask


def _decode_connected_components(
    variable: xr.DataArray,
    *,
    y_coord: xr.DataArray,
    x_coord: xr.DataArray,
) -> xr.DataArray:
    """Decode NISAR connectedComponents into int32 with -1 fill, preserving 0 and >=1."""
    raw_fill = variable.attrs.get("_FillValue")
    if raw_fill is None:
        raw_fill = variable.encoding.get("_FillValue")

    fill_scalar: int | float | None = None
    if raw_fill is not None:
        try:
            as_float = float(np.asarray(raw_fill).reshape(-1)[0])
        except (TypeError, ValueError, IndexError):
            as_float = math.nan
        if math.isfinite(as_float):
            fill_scalar = (
                int(as_float)
                if variable.dtype.kind in "iu" and float(int(as_float)) == as_float
                else as_float
            )

    aligned = xr.DataArray(
        variable.data,
        dims=("y", "x"),
        coords={"y": y_coord, "x": x_coord},
        name="connected_component",
    )
    if variable.dtype.kind == "f":
        is_fill = ~np.isfinite(aligned)
        if fill_scalar is not None:
            is_fill = is_fill | (aligned == fill_scalar)
        decoded = xr.where(
            is_fill, np.int32(-1), aligned.where(~is_fill, 0).astype(np.int32)
        ).astype(np.int32)
    elif fill_scalar is not None:
        is_fill = aligned == fill_scalar
        decoded = xr.where(
            is_fill, np.int32(-1), aligned.where(~is_fill, 0).astype(np.int32)
        ).astype(np.int32)
    else:
        decoded = aligned.astype(np.int32)

    layer_attrs = _serializable_attrs(variable.attrs)
    layer_attrs.pop("_FillValue", None)
    layer_attrs.update(
        {
            "units": "1",
            "long_name": "unwrapper connected component label",
            "definition": (
                "integer connected-component label (-1 fill/missing, 0 unconnected, "
                ">= 1 connected component)"
            ),
            "fill_value": -1,
            "source_variable": "connectedComponents",
            "grid_mapping": "spatial_ref",
        }
    )
    if fill_scalar is not None:
        layer_attrs["source_fill_value"] = (
            int(fill_scalar)
            if isinstance(fill_scalar, (int, np.integer))
            else float(fill_scalar)
        )
    decoded.attrs = layer_attrs
    return decoded.rename("connected_component")


def _wavelength_from_center_frequency(
    center_frequency: Any,
    attrs: dict[str, Any],
    *,
    frequency: str,
) -> float:
    path = f"/science/LSAR/GUNW/grids/{frequency}/centerFrequency"
    if center_frequency is None:
        raise ValueError(f"GUNW center-frequency metadata is missing at {path}")
    frequency_units = attrs.get("units")
    if frequency_units is None:
        raise ValueError(f"GUNW center-frequency units are missing at {path}")
    if frequency_units not in {"hertz", "Hz"}:
        raise ValueError(
            f"GUNW center-frequency units {frequency_units!r} are unsupported at "
            f"{path}; expected hertz"
        )
    frequency_hz = _positive_scalar("center_frequency_hz", center_frequency)
    return _SPEED_OF_LIGHT_M_S / frequency_hz


def read_gunw_wavelength_m(
    gunw_file: str | Path,
    *,
    frequency: str = "frequencyA",
) -> float:
    """Resolve wavelength from the GUNW authoritative center-frequency field."""
    center_frequency, attrs = read_gunw_center_frequency_hdf5(
        gunw_file, frequency=frequency
    )
    return _wavelength_from_center_frequency(
        center_frequency, attrs, frequency=frequency
    )


def _open_nisar_gunw_layer(
    path: Path,
    *,
    frequency: str,
    polarization: str | None,
    chunks: dict[str, int] | str | None,
) -> tuple[Any, xr.Dataset, str, xr.DataArray | None]:
    """Open a GUNW layer through nisar_pytools and return its owning tree."""
    try:
        from nisar_pytools import open_nisar
    except ImportError as exc:
        raise ImportError(
            "Opening NISAR GUNW files requires nisar_pytools; install SnowIn "
            "with the 'nisar' extra"
        ) from exc

    tree = open_nisar(path, chunks=chunks)
    try:
        unwrapped_path = f"science/LSAR/GUNW/grids/{frequency}/unwrappedInterferogram"
        unwrapped_node = tree[unwrapped_path]
        available = list(unwrapped_node.children)
        if polarization is None:
            polarization = next(
                (pol for pol in ("HH", "VV", "HV", "VH") if pol in available), None
            )
        if polarization is None or polarization not in available:
            raise ValueError(
                "GUNW does not contain the requested unwrapped phase "
                f"polarization layer; available polarizations: {available}"
            )
        layer_path = f"{unwrapped_path}/{polarization}"
        layer = tree[layer_path].to_dataset()
        if not isinstance(layer, xr.Dataset):
            raise TypeError("nisar_pytools did not expose the GUNW layer as a Dataset")
        parent_ds = unwrapped_node.to_dataset()
        wrs_mask = parent_ds.get("mask")
        return tree, layer, polarization, wrs_mask
    except Exception:
        # nisar_pytools owns the HDF5 handle through a DataTree finalizer.
        # Dropping this reference releases it on exceptional open paths.
        del tree
        raise


def _parse_nisar_acquisition_time(
    value: Any, role: Literal["reference", "secondary"]
) -> str:
    """Parse a NISAR UTC time, whose product format omits the timezone suffix."""
    if value is None or str(value) in {"NaT", ""}:
        raise ValueError(f"GUNW is missing required {role} acquisition time metadata")
    text = str(value).strip()
    parseable = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(parseable)
    except ValueError:
        return _iso_utc(value, f"{role}_time")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        # NISAR's product format defines these fields as UTC while omitting
        # an offset suffix. Make that product-specific rule explicit here;
        # see the NISAR L2 Product Format Document v1.2.1. Generic SnowIn
        # timestamp inputs still require Z or an offset.
        text = f"{text}Z"
    return _iso_utc(text, f"{role}_time")


def open_gunw(
    gunw_file: str | Path,
    *,
    wavelength_m: float | None = None,
    polarization: str | None = None,
    frequency: str = "frequencyA",
    chunks: dict[str, int] | str | None = "auto",
    include_optional_support: bool = False,
    progress: bool = True,
) -> xr.Dataset:
    """Open a NISAR GUNW and preserve its delivered phase without calculating incidence.

    This fast product-inspection step opens the phase, coherence, connected
    components (decoded to ``int32`` with ``-1`` fill while preserving ``0``
    and ``>= 1`` without masking ``phase``), ionospheric screens, tropospheric
    screens, solid-Earth tide screen (``solid_earth_tide``), coordinates,
    metadata, and wavelength. Radar-grid screens retain their native
    ``radar_height``, ``radar_y``, and ``radar_x`` dimensions because they are
    not on the interferogram grid. Correction layers are exposed but never
    applied. It deliberately does not download a DEM or read the radar-grid
    LOS cube. Call :func:`add_gunw_incidence` with the same explicit GUNW path
    when the terrain-surface incidence angle is needed.

    Set ``include_optional_support=True`` to also expose opt-in boolean support
    layers ``connected_component_valid`` (``connected_component >= 1``; does
    not test reference-station component continuity) and ``land_valid``
    (``product_valid & ~water_mask``).

    ``chunks='auto'`` preserves lazy Dask-backed arrays. Pass ``chunks=None``
    for an eager read when Dask is not installed.
    """
    path = Path(gunw_file).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"GUNW file not found: {path}")
    if polarization is not None and polarization not in _SUPPORTED_POLARIZATIONS:
        raise ValueError("polarization must be 'HH', 'VV', 'HV', 'VH', or None")
    _progress(f"opening GUNW phase data from {path.name}", progress)
    tree, phase_ds, pol, wrs_mask = _open_nisar_gunw_layer(
        path,
        frequency=frequency,
        polarization=polarization,
        chunks=chunks,
    )
    try:
        if "unwrappedPhase" not in phase_ds:
            raise ValueError("GUNW phase layer is missing unwrappedPhase")
        if "x" not in phase_ds.coords or "y" not in phase_ds.coords:
            raise ValueError("GUNW phase layer is missing x/y grid coordinates")
        source_projection = phase_ds.get("spatial_ref")
        if source_projection is None:
            # nisar_pytools exposes the GUNW grid-mapping variable as
            # ``projection`` and carries its EPSG code in Dataset attrs.
            source_projection = phase_ds.get("projection")
        if source_projection is None:
            raise ValueError("GUNW phase layer is missing its projection metadata")

        raw_phase = phase_ds["unwrappedPhase"].rename("unwrappedPhase")
        if raw_phase.dims != ("y", "x"):
            raise ValueError(
                "GUNW unwrappedPhase must use dimensions ('y', 'x'); "
                f"got {raw_phase.dims!r}"
            )
        phase_units = raw_phase.attrs.get("units")
        if phase_units is None or (
            isinstance(phase_units, str) and not phase_units.strip()
        ):
            raise ValueError("GUNW unwrappedPhase units are missing; expected radians")
        phase_units = str(phase_units).lower()
        if phase_units not in {"radians", "radian", "rad"}:
            raise ValueError(
                f"GUNW unwrappedPhase units {phase_units!r} are unsupported; "
                "expected radians"
            )
        raw_phase.attrs["units"] = phase_units

        spatial_ref_attrs = _serializable_attrs(source_projection.attrs)
        if "epsg_code" not in spatial_ref_attrs:
            dataset_epsg = phase_ds.attrs.get("projection")
            if dataset_epsg is not None:
                spatial_ref_attrs["epsg_code"] = _serializable_attrs(
                    {"epsg_code": dataset_epsg}
                )["epsg_code"]
        if "crs_wkt" not in spatial_ref_attrs and "epsg_code" in spatial_ref_attrs:
            try:
                crs_wkt = synthesize_crs_wkt(int(spatial_ref_attrs["epsg_code"]))
            except (TypeError, ValueError):
                crs_wkt = None
            if crs_wkt is not None:
                spatial_ref_attrs["crs_wkt"] = crs_wkt
        spatial_ref = xr.DataArray(
            source_projection.data,
            attrs=spatial_ref_attrs,
            name="spatial_ref",
        )
        phase_epsg = resolve_epsg_code(spatial_ref)

        open_metadata = _read_gunw_open_metadata(
            path,
            frequency=frequency,
            read_center_frequency=(wavelength_m is None),
        )

        additional: dict[str, xr.DataArray] = {}
        for source_name, snowin_name in {
            "coherenceMagnitude": "coherence",
            "connectedComponents": "connected_component",
            "ionospherePhaseScreen": "ionosphere",
            "ionospherePhaseScreenUncertainty": "ionosphere_unc",
        }.items():
            if source_name in phase_ds:
                variable = phase_ds[source_name]
                if variable.dims != ("y", "x"):
                    raise ValueError(
                        f"GUNW {source_name} must use dimensions ('y', 'x')"
                    )
                if snowin_name == "connected_component":
                    decoded_cc = _decode_connected_components(
                        variable,
                        y_coord=raw_phase.coords["y"],
                        x_coord=raw_phase.coords["x"],
                    )
                    additional[snowin_name] = decoded_cc
                    if include_optional_support:
                        cc_valid = (decoded_cc >= 1).rename("connected_component_valid")
                        cc_valid.attrs = {
                            "units": "1",
                            "long_name": "pixel assigned to a positive connected component",
                            "definition": (
                                "True where connected_component >= 1 (excludes -1 fill "
                                "and 0 unconnected pixels; does not test whether a "
                                "pixel shares a component with a reference station)"
                            ),
                            "source_variable": "connectedComponents",
                            "grid_mapping": "spatial_ref",
                        }
                        additional["connected_component_valid"] = cc_valid
                    continue
                layer_attrs = _serializable_attrs(variable.attrs)
                layer_attrs.update(
                    {
                        "source_variable": source_name,
                        "grid_mapping": "spatial_ref",
                    }
                )
                if snowin_name in {"ionosphere", "ionosphere_unc"}:
                    layer_attrs["correction_status"] = "available_not_applied"
                if snowin_name == "ionosphere":
                    layer_attrs["phase_difference_definition"] = PHASE_DEFINITION
                additional[snowin_name] = xr.DataArray(
                    variable.data,
                    dims=("y", "x"),
                    coords={
                        "y": raw_phase.coords["y"],
                        "x": raw_phase.coords["x"],
                    },
                    attrs=layer_attrs,
                    name=snowin_name,
                )

        if (
            wrs_mask is not None
            and wrs_mask.dims == ("y", "x")
            and wrs_mask.shape == raw_phase.shape
        ):
            aligned_mask = xr.DataArray(
                wrs_mask.data,
                dims=("y", "x"),
                coords={
                    "y": raw_phase.coords["y"],
                    "x": raw_phase.coords["x"],
                },
                attrs=_serializable_attrs(wrs_mask.attrs),
                name="mask",
            )
            product_valid, water_mask = decode_gunw_wrs_mask(aligned_mask)
            additional["product_valid"] = product_valid
            additional["water_mask"] = water_mask
            if include_optional_support:
                land_valid = (product_valid & (~water_mask)).rename("land_valid")
                land_valid.attrs = {
                    "units": "1",
                    "long_name": "valid non-water NISAR GUNW land support",
                    "definition": (
                        "True where product_valid is True and water_mask is False "
                        "(False on fill, invalid subswath, and water pixels)"
                    ),
                    "source_variable": str(aligned_mask.name or "mask"),
                    "grid_mapping": "spatial_ref",
                }
                additional["land_valid"] = land_valid

        radar_grid_path = "science/LSAR/GUNW/metadata/radarGrid"
        try:
            radar_grid = tree[radar_grid_path].to_dataset()
        except KeyError:
            radar_grid = None
        if radar_grid is not None:
            radar_screen_map = {
                "hydrostaticTroposphericPhaseScreen": "hydro_tropo",
                "wetTroposphericPhaseScreen": "wet_tropo",
                "slantRangeSolidEarthTidesPhase": "solid_earth_tide",
            }
            has_radar_screen = any(name in radar_grid for name in radar_screen_map)
            radar_grid_epsg = open_metadata["radar_grid_epsg"]
            if (
                has_radar_screen
                and phase_epsg is not None
                and radar_grid_epsg is not None
                and radar_grid_epsg != phase_epsg
            ):
                raise ValueError(
                    f"GUNW radarGrid CRS (EPSG:{radar_grid_epsg}) does not match "
                    f"phase grid CRS (EPSG:{phase_epsg})"
                )
            for source_name, snowin_name in radar_screen_map.items():
                if source_name not in radar_grid:
                    continue
                variable = radar_grid[source_name]
                if len(variable.dims) == 3 and variable.dims[-2:] == ("y", "x"):
                    height_dim = variable.dims[0]
                    dimensions = ("radar_height", "radar_y", "radar_x")
                    source_dimensions = (height_dim, "y", "x")
                elif variable.dims == ("y", "x"):
                    dimensions = ("radar_y", "radar_x")
                    source_dimensions = ("y", "x")
                else:
                    raise ValueError(
                        f"GUNW {source_name} must use a radar-grid y/x plane, "
                        "optionally with a leading height dimension; "
                        f"got {variable.dims!r}"
                    )
                coords = {
                    target: xr.DataArray(
                        variable.coords[source].data,
                        dims=(target,),
                        attrs=_serializable_attrs(variable.coords[source].attrs),
                    )
                    for source, target in zip(source_dimensions, dimensions)
                }
                if "radar_height" in coords:
                    coords["radar_height"].attrs.setdefault("units", "m")
                    coords["radar_height"].attrs.setdefault(
                        "long_name", "height above ellipsoid"
                    )
                layer_attrs = _serializable_attrs(variable.attrs)
                layer_attrs.update(
                    {
                        "source_variable": source_name,
                        "source_grid": "NISAR GUNW radarGrid",
                        "grid_mapping": "spatial_ref",
                        "correction_status": "available_not_applied",
                    }
                )
                # ISCE3 writes the tide screen as -4*pi/lambda times motion toward
                # the sensor, the negative of its reference-minus-secondary phase.
                if snowin_name != "solid_earth_tide":
                    layer_attrs["phase_difference_definition"] = PHASE_DEFINITION
                additional[snowin_name] = xr.DataArray(
                    variable.data,
                    dims=dimensions,
                    coords=coords,
                    attrs=layer_attrs,
                    name=snowin_name,
                )

        granule_id = open_metadata["granule_id"]
        ident_metadata = open_metadata["ident_metadata"]
        source_paths = {
            "phase": (
                f"/science/LSAR/GUNW/grids/{frequency}/"
                f"unwrappedInterferogram/{pol}/unwrappedPhase"
            ),
            "center_frequency": (
                f"/science/LSAR/GUNW/grids/{frequency}/centerFrequency"
            ),
        }
        optional_layer_paths = {
            "connected_component": (
                f"/science/LSAR/GUNW/grids/{frequency}/"
                f"unwrappedInterferogram/{pol}/connectedComponents"
            ),
            "connected_component_valid": (
                f"/science/LSAR/GUNW/grids/{frequency}/"
                f"unwrappedInterferogram/{pol}/connectedComponents"
            ),
            "product_valid": (
                f"/science/LSAR/GUNW/grids/{frequency}/unwrappedInterferogram/mask"
            ),
            "water_mask": (
                f"/science/LSAR/GUNW/grids/{frequency}/unwrappedInterferogram/mask"
            ),
            "land_valid": (
                f"/science/LSAR/GUNW/grids/{frequency}/unwrappedInterferogram/mask"
            ),
            "ionosphere": (
                f"/science/LSAR/GUNW/grids/{frequency}/"
                f"unwrappedInterferogram/{pol}/ionospherePhaseScreen"
            ),
            "ionosphere_unc": (
                f"/science/LSAR/GUNW/grids/{frequency}/"
                f"unwrappedInterferogram/{pol}/ionospherePhaseScreenUncertainty"
            ),
            "hydro_tropo": (
                "/science/LSAR/GUNW/metadata/radarGrid/"
                "hydrostaticTroposphericPhaseScreen"
            ),
            "wet_tropo": (
                "/science/LSAR/GUNW/metadata/radarGrid/wetTroposphericPhaseScreen"
            ),
            "solid_earth_tide": (
                "/science/LSAR/GUNW/metadata/radarGrid/slantRangeSolidEarthTidesPhase"
            ),
        }
        source_paths.update(
            {
                name: layer_path
                for name, layer_path in optional_layer_paths.items()
                if name in additional
            }
        )
        source_metadata = {
            "source_dataset_paths": json.dumps(source_paths, sort_keys=True),
            "source_reader": "nisar_pytools.open_nisar; SnowIn identity phase normalization",
            "source_acquisition_time_zone": (
                "UTC per NISAR L2 Product Format Document v1.2.1"
            ),
            "wavelength_source": (
                "explicit wavelength_m override"
                if wavelength_m is not None
                else "NISAR GUNW centerFrequency metadata via c/f"
            ),
            "polarization": pol,
            "incidence_angle_status": "not_computed",
            **ident_metadata,
        }
        resolved_wavelength = (
            _positive_scalar("wavelength_m", wavelength_m)
            if wavelength_m is not None
            else _wavelength_from_center_frequency(
                open_metadata["center_frequency"],
                open_metadata["center_frequency_attrs"],
                frequency=frequency,
            )
        )
        result = _build_phase_normalized_dataset(
            raw_phase,
            spatial_ref,
            source_phase_difference_definition=NISAR_GUNW_SOURCE_PHASE_DEFINITION,
            reference_time=_parse_nisar_acquisition_time(
                open_metadata["reference_time"], "reference"
            ),
            secondary_time=_parse_nisar_acquisition_time(
                open_metadata["secondary_time"], "secondary"
            ),
            wavelength_m=resolved_wavelength,
            source_granule_id=str(granule_id) if granule_id is not None else None,
            additional_variables=additional,
            native_grid_dimensions={
                name: (
                    ("radar_height", "radar_y", "radar_x"),
                    ("radar_y", "radar_x"),
                )
                for name in ("hydro_tropo", "wet_tropo", "solid_earth_tide")
            },
            source_metadata={**source_metadata, "correction_layers_applied": False},
        )
    except Exception:
        del tree
        raise

    tree_holder = [tree]

    def close() -> None:
        tree_holder.clear()

    result.set_close(close)
    return result


def _compute_gunw_incidence_components(
    gunw_file: str | Path,
    target: xr.Dataset,
    *,
    dem_source: DEMSource = "nisar_cop30",
    dem: str | Path | xr.DataArray | None = None,
    vertical_correction_m: xr.DataArray | str | Path | None = None,
    require_vertical_datum_match: bool = False,
    incidence_source: Literal["dem_local", "product_ellipsoid"] = "dem_local",
    radar_cube_index: int | None = None,
    incidence_resampling: str = "linear",
    geometry_chunks: int | tuple[int, int] | None = None,
    out_of_bounds: Literal["raise", "nan"] = "raise",
    include_terrain_geometry: bool = False,
    progress: bool = True,
) -> tuple[xr.DataArray, xr.DataArray | None, xr.DataArray | None]:
    """Compute GUNW incidence plus optional layover mask and slope cosine."""
    if not isinstance(target, xr.Dataset) or "phase" not in target:
        raise TypeError("target must be an xarray.Dataset containing 'phase'")
    _require_2d("phase", target["phase"])
    path = Path(gunw_file).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"GUNW file not found: {path}")
    target_granule_id = target.attrs.get("source_granule_id")
    if target_granule_id is not None:
        gunw_granule_id = read_scalar_hdf5(path, f"{IDENTIFICATION_GROUP}/granuleId")
        if gunw_granule_id is None:
            raise ValueError(
                "GUNW is missing granuleId needed to verify it matches the target"
            )
        if str(gunw_granule_id) != str(target_granule_id):
            raise ValueError(
                "GUNW granuleId does not match target source_granule_id: "
                f"{gunw_granule_id!r} != {target_granule_id!r}"
            )
    dem_source = _validate_dem_source(dem_source)
    if incidence_source not in {"dem_local", "product_ellipsoid"}:
        raise ValueError("incidence_source must be 'dem_local' or 'product_ellipsoid'")
    if incidence_resampling not in {"linear", "nearest"}:
        raise ValueError("incidence_resampling must be 'linear' or 'nearest'")
    spatial_ref_var = (
        target.coords.get("spatial_ref")
        if "spatial_ref" in target.coords
        else target.data_vars.get("spatial_ref")
    )
    if spatial_ref_var is None:
        raise ValueError("target is missing spatial_ref metadata")
    epsg_code = resolve_epsg_code(spatial_ref_var)
    if epsg_code is None:
        raise ValueError("target spatial_ref is missing epsg_code")
    if incidence_source == "product_ellipsoid":
        if include_terrain_geometry:
            raise ValueError(
                "include_terrain_geometry=True requires incidence_source='dem_local'"
            )
        _progress("opening GUNW ellipsoid incidence field", progress)
        (
            values,
            x_radar,
            y_radar,
            source_attrs,
            resolved_cube_index,
            height_m,
        ) = _read_radar_grid_incidence_plane(
            path,
            radar_cube_index=radar_cube_index,
            expected_epsg=int(epsg_code),
        )
        source_incidence_units = source_attrs.get("units")
        if source_incidence_units is None:
            raise ValueError("GUNW incidenceAngle units are missing; expected degrees")
        if source_incidence_units not in _KNOWN_SOURCE_ANGLE_UNITS:
            raise ValueError(
                f"GUNW incidenceAngle units {source_incidence_units!r} are "
                "unsupported; expected degrees"
            )
        raw_incidence = xr.DataArray(
            values,
            dims=("y", "x"),
            coords={"y": y_radar, "x": x_radar},
            attrs=_serializable_attrs(source_attrs),
            name="incidence_angle",
        )
        incidence = raw_incidence * (math.pi / 180.0)
        incidence.attrs = _serializable_attrs(raw_incidence.attrs)
        incidence.attrs.update(
            {
                "units": "rad",
                "incidence_angle_reference": "ellipsoid",
                "incidence_angle_origin": "product_ellipsoid",
                "source_units": source_incidence_units,
                "source_variable": "incidenceAngle",
                "grid_mapping": "spatial_ref",
            }
        )
        phase = target["phase"]
        already_aligned = np.array_equal(
            incidence.coords["x"].data, phase.coords["x"].data
        ) and np.array_equal(incidence.coords["y"].data, phase.coords["y"].data)
        if already_aligned:
            incidence = incidence.assign_coords(
                x=phase.coords["x"], y=phase.coords["y"]
            )
        else:
            incidence = incidence.interp_like(phase, method=incidence_resampling)
        incidence.attrs.update(
            {
                "incidence_angle_source": "NISAR GUNW radarGrid ellipsoid incidenceAngle",
                "incidence_angle_source_dataset_path": (
                    f"{RADAR_GRID_GROUP}/incidenceAngle"
                ),
                "incidence_angle_origin": "product_ellipsoid",
                "incidence_angle_grid_alignment": (
                    "already_aligned" if already_aligned else "resampled_to_phase_grid"
                ),
                "incidence_angle_resampling": (
                    "none" if already_aligned else incidence_resampling
                ),
                "incidence_angle_radar_cube_index": resolved_cube_index,
            }
        )
        if height_m is not None:
            incidence.attrs["incidence_angle_height_above_ellipsoid_m"] = height_m
        incidence_f32 = as_science_float(incidence)
        incidence_f32 = incidence_f32.where(
            (incidence_f32 >= 0.0) & (incidence_f32 < math.pi / 2.0)
        )
        incidence_f32.attrs = dict(incidence.attrs)
        return incidence_f32.rename("incidence_angle"), None, None

    _progress("preparing DEM for local incidence", progress)
    _validate_projected_epsg(int(epsg_code), label="target grid")
    target_x = np.asarray(target.coords["x"].data)
    target_y = np.asarray(target.coords["y"].data)
    if dem is None or (isinstance(dem, str) and dem == "auto"):
        raise ValueError(
            "local incidence requires a caller-supplied prepared DEM path or "
            "xarray.DataArray; SnowIn does not download DEMs"
        )
    if dem_source != "nisar_cop30":
        warnings.warn(
            "SnowIn recommends the NISAR-modified Copernicus DEM "
            '(dem_source="nisar_cop30") for NISAR local-incidence geometry. '
            f"The selected DEM source is {dem_source!r}; verify its vertical "
            "datum and apply any required geoid/ellipsoid correction.",
            UserWarning,
            stacklevel=2,
        )
    dem_input = dem
    dem_grid = _open_dem(
        dem_input,
        x=target_x,
        y=target_y,
        epsg_code=int(epsg_code),
        dem_source=dem_source,
    )
    _progress("reading GUNW radar-grid LOS vectors", progress)
    heights, x_radar, y_radar, los_x, los_y, los_z = _read_radar_los(
        path, expected_epsg=int(epsg_code)
    )
    incidence, layover_mask, terrain_slope_cos = _compute_local_incidence_components(
        dem_grid,
        los_x,
        los_y,
        los_z,
        heights,
        x_radar,
        y_radar,
        epsg_code=int(epsg_code),
        vertical_correction_m=vertical_correction_m,
        require_vertical_datum_match=require_vertical_datum_match,
        dem_source=dem_source,
        geometry_chunks=geometry_chunks,
        out_of_bounds=out_of_bounds,
        include_terrain_geometry=include_terrain_geometry,
        progress=progress,
    )
    source_metadata = _DEM_SOURCE_METADATA[dem_source]
    local_source_paths = {
        "height_above_ellipsoid": f"{RADAR_GRID_GROUP}/heightAboveEllipsoid",
        "los_unit_vector_x": f"{RADAR_GRID_GROUP}/losUnitVectorX",
        "los_unit_vector_y": f"{RADAR_GRID_GROUP}/losUnitVectorY",
        "x_coordinates": f"{RADAR_GRID_GROUP}/xCoordinates",
        "y_coordinates": f"{RADAR_GRID_GROUP}/yCoordinates",
    }
    incidence.attrs.update(
        {
            "incidence_angle_source": (
                "DEM elevation, NISAR radar-grid heightAboveEllipsoid, "
                "LOS unit vectors, and target-grid geometry"
            ),
            "incidence_angle_origin": "terrain_local",
            "incidence_angle_source_datasets": json.dumps(
                local_source_paths, sort_keys=True
            ),
            "incidence_angle_source_units": (
                "DEM elevation and heightAboveEllipsoid in metres; "
                "LOS components dimensionless; projected x/y coordinates in metres"
            ),
            "incidence_angle_los_z_handling": (
                "read from losUnitVectorZ when present; otherwise derived from "
                "losUnitVectorX and losUnitVectorY"
            ),
            "incidence_angle_algorithm": "snowin.io.geometry.compute_local_incidence",
            "incidence_angle_reference": "local",
            "gunw_height_reference": "WGS84 ellipsoid",
            "dem_source": dem_source,
            "dem_product": source_metadata["product"],
            "dem_vertical_datum": source_metadata["vertical_datum"],
            "dem_height_reference": source_metadata["height_reference"],
            "vertical_datum_transform": incidence.attrs.get(
                "vertical_correction_definition", "not applied"
            ),
            "vertical_datum_status": incidence.attrs.get(
                "vertical_datum_status", "unknown"
            ),
            "vertical_correction_source": incidence.attrs.get(
                "vertical_correction_source", "none"
            ),
            "coordinate_orientation": "GUNW projected x/y phase-grid coordinates",
            "dem_input": str(dem_input)
            if not isinstance(dem_input, xr.DataArray)
            else "xarray.DataArray",
            "incidence_angle_resampling": (
                "DEM already aligned with the GUNW phase grid; no resampling"
                if incidence.attrs.get("dem_grid_alignment") == "already_aligned"
                else "DEM bilinearly reprojected to the GUNW phase grid"
            ),
            "grid_mapping": "spatial_ref",
        }
    )
    return incidence.rename("incidence_angle"), layover_mask, terrain_slope_cos


def compute_gunw_incidence(
    gunw_file: str | Path,
    target: xr.Dataset,
    *,
    dem_source: DEMSource = "nisar_cop30",
    dem: str | Path | xr.DataArray | None = None,
    vertical_correction_m: xr.DataArray | str | Path | None = None,
    require_vertical_datum_match: bool = False,
    incidence_source: Literal["dem_local", "product_ellipsoid"] = "dem_local",
    radar_cube_index: int | None = None,
    incidence_resampling: str = "linear",
    geometry_chunks: int | tuple[int, int] | None = None,
    out_of_bounds: Literal["raise", "nan"] = "raise",
    progress: bool = True,
) -> xr.DataArray:
    """Compute incidence for an explicit GUNW and an already-open target.

    The explicit ``gunw_file`` requirement prevents geometry from being
    inferred from, or silently substituted for, another product. For local
    incidence (``incidence_source="dem_local"``), callers must supply a
    prepared DEM through ``dem``; SnowIn does not acquire or cache ancillary
    elevation data. For ``incidence_source="product_ellipsoid"``, omitting
    ``radar_cube_index`` selects the ``heightAboveEllipsoid`` plane closest to
    0 m. When ``target`` records a ``source_granule_id``, SnowIn verifies it
    against the explicit GUNW before reading geometry. The returned
    two-dimensional DataArray is aligned to ``target.phase``;
    :func:`add_gunw_incidence` appends it to the target Dataset.
    """
    incidence, _, _ = _compute_gunw_incidence_components(
        gunw_file,
        target,
        dem_source=dem_source,
        dem=dem,
        vertical_correction_m=vertical_correction_m,
        require_vertical_datum_match=require_vertical_datum_match,
        incidence_source=incidence_source,
        radar_cube_index=radar_cube_index,
        incidence_resampling=incidence_resampling,
        geometry_chunks=geometry_chunks,
        out_of_bounds=out_of_bounds,
        include_terrain_geometry=False,
        progress=progress,
    )
    return incidence


def add_gunw_incidence(
    target: xr.Dataset,
    gunw_file: str | Path,
    *,
    include_terrain_geometry: bool = False,
    **kwargs: Any,
) -> xr.Dataset:
    """Compute incidence and append it to ``target`` in place.

    ``open_gunw`` attaches a close callback to its Dataset to retain ownership
    of the lazy NISAR file handle. Mutating that owner preserves the callback;
    callers should use the returned Dataset (which is the same object).

    Set ``include_terrain_geometry=True`` (with ``incidence_source="dem_local"``)
    to also attach ``layover_mask`` (boolean active radar layover indicator) and
    ``terrain_slope_cos`` (upward ENU normal component ``cos(beta)``).
    """
    progress = kwargs.get("progress", True)
    _progress("starting explicit GUNW incidence calculation", progress)
    incidence, layover_mask, terrain_slope_cos = _compute_gunw_incidence_components(
        gunw_file,
        target,
        include_terrain_geometry=include_terrain_geometry,
        **kwargs,
    )
    _require_aligned(target["phase"], incidence)
    # Caller-created pairs follow the same precision contract as open_gunw.
    # Mutate the owner to preserve its lazy file-resource close callback.
    for name, variable in target.data_vars.items():
        if name != "spatial_ref" and variable.dtype.kind == "f":
            target[name] = as_science_float(variable)
    target["phase"] = as_science_float(target["phase"])
    target["incidence_angle"] = incidence
    target["incidence_angle"].attrs = _serializable_attrs(incidence.attrs)
    geometry_valid = (
        np.isfinite(incidence) & (incidence >= 0.0) & (incidence < math.pi / 2.0)
    ).rename("geometry_valid")
    geometry_valid.attrs = {
        "units": "1",
        "long_name": "valid incidence geometry support",
        "definition": "incidence_angle is finite and in [0, pi/2)",
        "incidence_angle_reference": incidence.attrs.get(
            "incidence_angle_reference", "unknown"
        ),
        "grid_mapping": "spatial_ref",
    }
    target["geometry_valid"] = geometry_valid
    if include_terrain_geometry:
        assert layover_mask is not None
        assert terrain_slope_cos is not None
        _require_aligned(target["phase"], layover_mask)
        _require_aligned(target["phase"], terrain_slope_cos)
        target["layover_mask"] = layover_mask
        target["terrain_slope_cos"] = terrain_slope_cos
    else:
        for stale_var in ("layover_mask", "terrain_slope_cos"):
            if stale_var in target:
                del target[stale_var]
    target.attrs["snowin_data_state"] = "retrieval_ready_pair"
    target.attrs.update(
        _dataset_incidence_attrs(incidence.attrs, protect_pair_attrs=True)
    )
    target.attrs["incidence_angle_status"] = "computed"
    if incidence.attrs.get("incidence_angle_reference") == "local":
        target.attrs["incidence_angle_reference"] = "local"
    target.attrs["incidence_angle_source"] = incidence.attrs.get(
        "incidence_angle_source", "explicit GUNW incidence calculation"
    )
    paths = target.attrs.get("source_dataset_paths")
    if paths is not None:
        try:
            source_paths = json.loads(str(paths))
            if incidence.attrs.get("incidence_angle_origin") == "product_ellipsoid":
                source_paths["incidence_angle"] = incidence.attrs[
                    "incidence_angle_source_dataset_path"
                ]
            elif incidence.attrs.get("incidence_angle_source_datasets"):
                geometry_paths = json.loads(
                    incidence.attrs["incidence_angle_source_datasets"]
                )
                source_paths.update(
                    {
                        f"incidence_geometry_{name}": path
                        for name, path in geometry_paths.items()
                    }
                )
            target.attrs["source_dataset_paths"] = json.dumps(
                source_paths, sort_keys=True
            )
        except (TypeError, json.JSONDecodeError):
            pass
    _progress("incidence_angle appended to SnowIn dataset", progress)
    return target


def attach_incidence(
    pair: xr.Dataset,
    incidence: xr.DataArray,
) -> xr.Dataset:
    """Attach a precomputed, grid-aligned incidence angle raster to a pair Dataset.

    Intended for track/frame reuse where terrain-local incidence is computed
    once and attached to every interferometric pair on the same grid. Validates
    dimensions, coordinates, CRS metadata, radian units, and incidence reference
    without modifying ``pair`` in place, while preserving lazy file-handle
    ownership via the close callback.
    """
    if not isinstance(pair, xr.Dataset) or "phase" not in pair:
        raise TypeError("pair must be an xarray.Dataset containing 'phase'")
    if not isinstance(incidence, xr.DataArray):
        raise TypeError("incidence must be an xarray.DataArray")
    _require_aligned(pair["phase"], incidence)
    validate_matching_spatial_ref(pair, incidence, label="pair and incidence_angle")

    units = incidence.attrs.get("units")
    if units not in {"rad", "radian", "radians"}:
        raise ValueError(
            f"incidence units {units!r} are missing or unsupported; expected radians"
        )
    incidence_ref = incidence.attrs.get("incidence_angle_reference")
    if incidence_ref not in {"local", "ellipsoid"}:
        raise ValueError(
            f"incidence_angle_reference {incidence_ref!r} is missing or unsupported; "
            "expected 'local' or 'ellipsoid'"
        )

    incidence_f32 = as_science_float(incidence).rename("incidence_angle")
    incidence_f32.attrs = _serializable_attrs(incidence.attrs)
    incidence_f32.attrs.update({"units": "rad", "grid_mapping": "spatial_ref"})
    geometry_valid = (
        np.isfinite(incidence_f32)
        & (incidence_f32 >= 0.0)
        & (incidence_f32 < math.pi / 2.0)
    ).rename("geometry_valid")
    geometry_valid.attrs = {
        "units": "1",
        "long_name": "valid incidence geometry support",
        "definition": "incidence_angle is finite and in [0, pi/2)",
        "incidence_angle_reference": incidence_ref,
        "grid_mapping": "spatial_ref",
    }

    result = pair.copy(deep=False)
    for name, variable in result.data_vars.items():
        if name != "spatial_ref" and variable.dtype.kind == "f":
            result[name] = as_science_float(variable)
    result["incidence_angle"] = incidence_f32
    result["geometry_valid"] = geometry_valid
    result.attrs = dict(pair.attrs)
    result.attrs.update(
        _dataset_incidence_attrs(incidence_f32.attrs, protect_pair_attrs=True)
    )
    result.attrs["snowin_data_state"] = "retrieval_ready_pair"
    result.attrs["incidence_angle_status"] = "attached"
    result.attrs["incidence_angle_reference"] = incidence_ref
    return preserve_close_callback(pair, result)


__all__ = [
    "NISAR_GUNW_PHASE_TRANSFORM",
    "NISAR_GUNW_SOURCE_PHASE_DEFINITION",
    "add_gunw_incidence",
    "attach_incidence",
    "compute_gunw_incidence",
    "decode_gunw_wrs_mask",
    "normalize_gunw_pair",
    "open_gunw",
    "read_gunw_wavelength_m",
]
