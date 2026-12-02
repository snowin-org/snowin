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
)
from ..io.geometry import (
    DEMSource,
    _open_dem,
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
    corrected = as_science_float(phase)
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
            aligned_layer = as_science_float(layer)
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
                epsg_code = resolve_epsg_code(spatial_ref_var)
                if isinstance(dem, xr.DataArray) and (
                    dem.dims == ("y", "x")
                    and dem.sizes == phase.sizes
                    and np.array_equal(dem.coords["y"].data, phase.coords["y"].data)
                    and np.array_equal(dem.coords["x"].data, phase.coords["x"].data)
                ):
                    prepared_dem = dem
                else:
                    if epsg_code is None:
                        raise ValueError(
                            "pair spatial_ref must provide epsg_code to align a "
                            "non-aligned or file-based DEM"
                        )
                    prepared_dem = _open_dem(
                        dem,
                        x=np.asarray(phase.coords["x"].data),
                        y=np.asarray(phase.coords["y"].data),
                        epsg_code=int(epsg_code),
                        dem_source=dem_source,
                    )
            aligned_layer = interpolate_radar_grid_to_dem(
                layer,
                prepared_dem,
                vertical_correction_m=vertical_correction_m,
                geometry_chunks=geometry_chunks,
                out_of_bounds=out_of_bounds,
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
