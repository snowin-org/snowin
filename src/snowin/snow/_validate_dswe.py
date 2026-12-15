"""Input checks shared by the phase/dSWE models in :mod:`snowin.snow.dswe`."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import xarray as xr

from .._phase_contract import DSWE_DEFINITION, require_canonical_phase
from .._precision import SCIENCE_FLOAT_DTYPE
from .._validation import (
    validate_matching_spatial_ref,
    validate_positive_scalar,
    validate_value_range,
)

_VALID_ANGLE_UNITS = {"rad", "radian", "radians"}
_VALID_DSWE_UNITS = {"m", "meter", "meters", "metre", "metres"}
_VALID_INCIDENCE_REFERENCES = {"ellipsoid", "local"}
_VALID_DENSITY_UNITS = {"kg m-3", "kg/m3", "kg/m^3", "kg m^-3"}


def _require_data_array(name: str, value: object) -> xr.DataArray:
    if not isinstance(value, xr.DataArray):
        raise TypeError(
            f"{name} must be an xarray.DataArray with explicit units; "
            "wrap scalar or NumPy inputs in a DataArray"
        )
    return value


def _require_radians(name: str, value: xr.DataArray) -> None:
    units = value.attrs.get("units")
    if units not in _VALID_ANGLE_UNITS:
        if units is None:
            detail = "units metadata is missing"
        else:
            detail = f"units={units!r} is not radians"
        raise ValueError(f"{name} has invalid or ambiguous angle units: {detail}")


def _require_incidence_reference(incidence_angle: xr.DataArray) -> str:
    reference = incidence_angle.attrs.get("incidence_angle_reference")
    if reference is None:
        raise ValueError("incidence_angle_reference is missing")
    if reference not in _VALID_INCIDENCE_REFERENCES:
        raise ValueError(
            f"incidence_angle_reference {reference!r} is unsupported; "
            "expected 'local' or 'ellipsoid'"
        )
    return reference


def _require_dswe_metadata(dswe: xr.DataArray) -> None:
    units = dswe.attrs.get("units")
    if units not in _VALID_DSWE_UNITS:
        raise ValueError(f"dswe must declare units in metres; got {units!r}")
    definition = dswe.attrs.get("dswe_difference_definition")
    if definition != DSWE_DEFINITION:
        raise ValueError(
            "dswe must explicitly declare "
            f"dswe_difference_definition={DSWE_DEFINITION!r}; got {definition!r}"
        )


def _validate_alignment(source: xr.DataArray, other: xr.DataArray) -> None:
    # Messages say phase/incidence_angle for every input pair, as before.
    if source.dims != other.dims or source.sizes != other.sizes:
        raise ValueError(
            "phase and incidence_angle must have identical dimensions and sizes; "
            "align or resample them at an adapter boundary"
        )
    for dim in source.dims:
        source_coord = source.coords.get(dim)
        other_coord = other.coords.get(dim)
        if source_coord is None or other_coord is None:
            if source_coord is not None or other_coord is not None:
                raise ValueError(
                    f"phase and incidence_angle have mismatched coordinate metadata for {dim!r}"
                )
        elif not source_coord.equals(other_coord):
            raise ValueError(
                f"phase and incidence_angle coordinates differ for dimension {dim!r}"
            )
    validate_matching_spatial_ref(source, other, label="phase and incidence_angle")


def validate_inputs(
    values: xr.DataArray,
    incidence_angle: xr.DataArray,
    wavelength_m: float,
    *,
    quantity: Literal["phase", "dswe"],
) -> tuple[xr.DataArray, xr.DataArray, float, str]:
    """Check phase (or dSWE), incidence angle and wavelength for any model.

    Returns the inputs cast to science precision, the wavelength as a float,
    and the incidence-angle reference ('local' or 'ellipsoid').
    """
    values = _require_data_array(quantity, values)
    incidence_angle = _require_data_array("incidence_angle", incidence_angle)
    if quantity == "phase":
        _require_radians("phase", values)
    else:
        _require_dswe_metadata(values)
    _require_radians("incidence_angle", incidence_angle)
    incidence_reference = _require_incidence_reference(incidence_angle)
    if quantity == "phase":
        require_canonical_phase(values.attrs, "phase")
    _validate_alignment(values, incidence_angle)

    values = validate_value_range(
        values,
        name=quantity,
        message=f"{quantity} values must be finite; NaN is allowed",
    )
    incidence_angle = validate_value_range(
        incidence_angle,
        name="incidence_angle",
        lower_bound=0.0,
        lower_inclusive=True,
        upper_exclusive=math.pi / 2.0,
        message="incidence_angle values must be in [0, pi/2); NaN is allowed",
    )
    wavelength_m = validate_positive_scalar("wavelength_m", wavelength_m)
    return values, incidence_angle, wavelength_m, incidence_reference


def validate_density(
    like: xr.DataArray, snow_density_kg_m3: xr.DataArray | float
) -> xr.DataArray:
    """Return snow density in kg m-3 on the grid of ``like``."""
    if isinstance(snow_density_kg_m3, xr.DataArray):
        density = snow_density_kg_m3
        if density.attrs.get("units") not in _VALID_DENSITY_UNITS:
            raise ValueError("snow_density_kg_m3 DataArray must declare units='kg m-3'")
        if density.ndim == 0:
            density = density.broadcast_like(like)
        else:
            _validate_alignment(like, density)
    else:
        density_value = validate_positive_scalar(
            "snow_density_kg_m3", snow_density_kg_m3
        )
        with np.errstate(over="ignore", under="ignore"):
            density_f32 = float(SCIENCE_FLOAT_DTYPE.type(density_value))
        if (
            density_value >= 917.0
            or not math.isfinite(density_f32)
            or density_f32 <= 0.0
            or density_f32 >= 917.0
        ):
            raise ValueError("snow_density_kg_m3 values must be in (0, 917)")
        density = xr.full_like(like, density_value, dtype=SCIENCE_FLOAT_DTYPE)

    density = validate_value_range(
        density,
        name="snow_density_kg_m3",
        lower_bound=0.0,
        upper_exclusive=917.0,
        message="snow_density_kg_m3 values must be in (0, 917); NaN is allowed",
    )
    density = density.copy(deep=False).rename("snow_density")
    density.attrs = {"units": "kg m-3"}
    return density
