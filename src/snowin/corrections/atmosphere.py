"""Explicit, auditable atmospheric and ionospheric phase correction operators."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import xarray as xr

from .._phase_contract import PHASE_DEFINITION, require_canonical_phase
from .._precision import as_science_float
from .._validation import (
    preserve_close_callback,
    resolve_epsg_code,
    validate_matching_spatial_ref,
    validate_value_range,
)
from ..io.geometry import (
    _DEM_SOURCE_METADATA,
    DEMSource,
    _integer_epsg_code,
    _open_dem,
    _open_vertical_correction,
    _validate_dem_array_metadata,
    _validate_dem_source,
    interpolate_radar_grid_to_dem,
)

CorrectionOperation = Literal["subtract", "add"]
_VALID_PHASE_UNITS = {"rad", "radian", "radians"}
_VALID_OPERATIONS = {"subtract", "add"}


def apply_phase_corrections(
    pair: xr.Dataset,
    *,
    layers: Sequence[str],
    operations: Mapping[str, CorrectionOperation],
    dem: xr.DataArray | str | Path | None = None,
    dem_source: DEMSource = "nisar_cop30",
    vertical_correction_m: xr.DataArray | str | Path | None = None,
    require_vertical_datum_match: bool = False,
    geometry_chunks: int | tuple[int, int] | None = None,
    out_of_bounds: Literal["raise", "nan"] = "raise",
    phase_variable: str = "phase",
    output_variable: str = "phase_corrected",
    store_interpolated_layers: bool = False,
) -> xr.Dataset:
    """Apply explicitly named phase correction layers with full provenance.

    SnowIn never guesses whether a delivered screen should be added or
    subtracted: callers must declare ``operations[layer]`` as ``'subtract'``
    or ``'add'`` for every requested layer. 2-D layers already on ``('y', 'x')``
    (such as ``ionosphere``) are checked for exact alignment; 3-D/2-D radar-grid
    screens (such as ``hydro_tropo`` and ``wet_tropo``) are interpolated onto
    the phase grid at the ellipsoidal DEM surface via
    :func:`snowin.io.interpolate_radar_grid_to_dem`.

    Raw ``phase`` is preserved untouched, ``output_variable`` is emitted in
    Float32, and lazy file-handle ownership (``_close``) is preserved.
    """
    if not isinstance(pair, xr.Dataset) or phase_variable not in pair:
        raise TypeError(f"pair must be an xarray.Dataset containing {phase_variable!r}")
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a non-empty sequence of layer names")
    layer_names = tuple(dict.fromkeys(layers))
    if not layer_names:
        raise ValueError("layers must contain at least one correction layer name")
    if not isinstance(operations, Mapping):
        raise TypeError("operations must map each layer name to 'subtract' or 'add'")

    missing_layers = [name for name in layer_names if name not in pair]
    if missing_layers:
        raise ValueError(f"requested correction layers are missing: {missing_layers}")
    missing_ops = [name for name in layer_names if name not in operations]
    if missing_ops:
        raise ValueError(
            "operations must explicitly specify 'subtract' or 'add' for every "
            f"requested layer; missing: {missing_ops}"
        )
    for name in layer_names:
        if operations[name] not in _VALID_OPERATIONS:
            raise ValueError(
                f"operation for layer {name!r} must be 'subtract' or 'add'; "
                f"got {operations[name]!r}"
            )

    dem_source = _validate_dem_source(dem_source)
    phase = pair[phase_variable]
    if phase.dims != ("y", "x"):
        raise ValueError(
            f"{phase_variable!r} must use dimensions ('y', 'x'); got {phase.dims!r}"
        )
    phase_units = phase.attrs.get("units")
    if phase_units not in _VALID_PHASE_UNITS:
        raise ValueError(
            f"{phase_variable!r} must declare radian units; got {phase_units!r}"
        )
    require_canonical_phase(pair.attrs, "pair")
    require_canonical_phase(phase.attrs, phase_variable)

    prepared_dem: xr.DataArray | None = None
    prepared_vertical_correction: xr.DataArray | str | Path | None = (
        vertical_correction_m
    )
    pair_epsg: int | None = None
    corrected = validate_value_range(
        phase,
        name=phase_variable,
        message=f"{phase_variable!r} values must be finite or NaN",
    )
    interpolated_store: dict[str, xr.DataArray] = {}
    history: list[dict[str, object]] = []

    for name in layer_names:
        layer = pair[name]
        layer_units = layer.attrs.get("units")
        if layer_units not in _VALID_PHASE_UNITS:
            raise ValueError(
                f"correction layer {name!r} must declare radian units; "
                f"got {layer_units!r}"
            )
        if "phase_difference_definition" in layer.attrs:
            require_canonical_phase(layer.attrs, f"correction layer {name!r}")
        if layer.dims == ("y", "x"):
            if layer.sizes != phase.sizes or not (
                np.array_equal(layer.coords["y"].data, phase.coords["y"].data)
                and np.array_equal(layer.coords["x"].data, phase.coords["x"].data)
            ):
                raise ValueError(
                    f"correction layer {name!r} is not aligned with {phase_variable!r}"
                )
            validate_matching_spatial_ref(
                phase, layer, label=f"correction layer {name!r}"
            )
            aligned_layer = validate_value_range(
                layer,
                name=name,
                message=f"correction layer {name!r} values must be finite or NaN",
            )
            grid_handling = "native_phase_grid"
        elif layer.dims in {
            ("radar_height", "radar_y", "radar_x"),
            ("radar_y", "radar_x"),
        }:
            if dem is None:
                raise ValueError(
                    f"radar-grid correction layer {name!r} requires a prepared DEM"
                )
            if prepared_dem is None:
                spatial_ref_var = pair.coords.get(
                    "spatial_ref", pair.data_vars.get("spatial_ref")
                )
                pair_epsg = resolve_epsg_code(spatial_ref_var)
                if isinstance(dem, xr.DataArray) and (
                    dem.dims == ("y", "x")
                    and dem.sizes == phase.sizes
                    and np.array_equal(dem.coords["y"].data, phase.coords["y"].data)
                    and np.array_equal(dem.coords["x"].data, phase.coords["x"].data)
                ):
                    _validate_dem_array_metadata(dem, dem_source)
                    validate_matching_spatial_ref(pair, dem, label="DEM")
                    declared_epsg = dem.attrs.get("epsg_code")
                    if (
                        pair_epsg is not None
                        and declared_epsg is not None
                        and _integer_epsg_code(declared_epsg) != pair_epsg
                    ):
                        raise ValueError(
                            "DEM DataArray epsg_code conflicts with pair spatial_ref "
                            "epsg_code; reproject the DEM before phase corrections"
                        )
                    prepared_dem = dem
                else:
                    if pair_epsg is None:
                        raise ValueError(
                            "pair spatial_ref must provide epsg_code to align a "
                            "non-aligned or file-based DEM"
                        )
                    prepared_dem = _open_dem(
                        dem,
                        x=np.asarray(phase.coords["x"].data),
                        y=np.asarray(phase.coords["y"].data),
                        epsg_code=int(pair_epsg),
                        dem_source=dem_source,
                    )
                if (
                    isinstance(prepared_vertical_correction, (str, Path))
                    and _DEM_SOURCE_METADATA[dem_source]["height_reference"]
                    != "ellipsoidal"
                ):
                    # Cache path-based geoid reprojection across multiple 3-D screens.
                    prepared_vertical_correction = _open_vertical_correction(
                        prepared_vertical_correction,
                        x=np.asarray(prepared_dem.coords["x"].data),
                        y=np.asarray(prepared_dem.coords["y"].data),
                        epsg_code=pair_epsg
                        or (
                            _integer_epsg_code(prepared_dem.attrs["epsg_code"])
                            if prepared_dem.attrs.get("epsg_code") is not None
                            else None
                        ),
                    )
            aligned_layer = validate_value_range(
                interpolate_radar_grid_to_dem(
                    layer,
                    prepared_dem,
                    vertical_correction_m=prepared_vertical_correction,
                    epsg_code=pair_epsg,
                    dem_source=dem_source,
                    require_vertical_datum_match=require_vertical_datum_match,
                    geometry_chunks=geometry_chunks,
                    out_of_bounds=out_of_bounds,
                ),
                name=name,
                message=f"correction layer {name!r} values must be finite or NaN",
            )
            grid_handling = "interpolated_from_radar_grid"
            if store_interpolated_layers:
                interpolated_store[f"{name}_on_phase_grid"] = aligned_layer
        else:
            raise ValueError(
                f"correction layer {name!r} has unsupported dimensions {layer.dims!r}"
            )

        op = operations[name]
        if op == "subtract":
            corrected = as_science_float(corrected - aligned_layer)
        else:
            corrected = as_science_float(corrected + aligned_layer)
        corrected = validate_value_range(
            corrected,
            name=output_variable,
            message=f"{output_variable!r} values must be finite or NaN",
        )
        history.append(
            {
                "layer": name,
                "operation": op,
                "grid_handling": grid_handling,
                "source_variable": layer.attrs.get("source_variable", name),
            }
        )

    corrected = corrected.rename(output_variable)
    corrected.attrs = dict(phase.attrs)
    corrected.attrs.update(
        {
            "units": "rad",
            "phase_difference_definition": PHASE_DEFINITION,
            "source_phase_variable": phase_variable,
            "correction_layers_applied": True,
            "correction_layers": json.dumps(list(layer_names)),
            "correction_operations": json.dumps(
                {name: operations[name] for name in layer_names}, sort_keys=True
            ),
            "correction_history": json.dumps(history, sort_keys=True),
        }
    )

    result = pair.copy(deep=False)
    result[output_variable] = corrected
    for store_name, store_layer in interpolated_store.items():
        result[store_name] = store_layer
    result.attrs = dict(pair.attrs)
    result.attrs["correction_layers_applied"] = True
    result.attrs["correction_layers"] = json.dumps(list(layer_names))
    result.attrs["correction_history"] = json.dumps(history, sort_keys=True)
    return preserve_close_callback(pair, result)


__all__ = ["CorrectionOperation", "apply_phase_corrections"]
