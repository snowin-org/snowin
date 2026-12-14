"""Named xarray-native phase-to-dSWE retrieval methods.

The public functions accept phase in SnowIn's required convention.
Product-specific phase conventions belong at an adapter boundary. Wavelength
is supplied explicitly or resolved from authoritative product metadata.

Every model here is linear in dSWE: ``phase = phase_per_dswe * dSWE``. Each
model only defines its ``phase_per_dswe`` factor (radians per metre of water
equivalent); the shared code divides by it to retrieve dSWE and multiplies by
it to model phase.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Literal, NamedTuple

import numpy as np
import xarray as xr

from .._phase_contract import DSWE_DEFINITION, PHASE_DEFINITION, require_canonical_phase
from .._precision import SCIENCE_FLOAT_DTYPE, as_science_float
from .._validation import (
    validate_matching_spatial_ref,
    validate_positive_scalar,
    validate_value_range,
)

LEINSS_SNOW_PATH_CONSTANT = 1.59
"""Empirical dry-snow path constant in the Leinss approximation."""

SNOWIN_PHASE_DEFINITION = PHASE_DEFINITION
"""SnowIn's required phase orientation."""

GUNERIUSSEN_WATER_DENSITY_KG_M3 = 1000.0
"""Stock water density used to convert snow-depth change to dSWE."""

OVEISGHARAN_A_THETA_COEFFICIENTS = (-0.6784, 0.2899, -0.8473)
"""Published Oveisgharan et al. (2024) polynomial coefficients, highest order first."""

OVEISGHARAN_2026_A_THETA_COEFFICIENTS = (-0.3385, 0.0486, -0.8647)
"""Published Oveisgharan et al. (2026), Eq. 1 polynomial coefficients, highest order first."""

DensityPermittivityModel = Literal["guneriussen2001", "webb2021", "maetzler"]

_VALID_ANGLE_UNITS = {"rad", "radian", "radians"}
_VALID_DSWE_UNITS = {"m", "meter", "meters", "metre", "metres"}
_VALID_INCIDENCE_REFERENCES = {"ellipsoid", "local"}
_VALID_DENSITY_UNITS = {"kg m-3", "kg/m3", "kg/m^3", "kg m^-3"}

# Typed scalars keep Float32 results for 0-D arrays on NumPy 1.x.
_f32 = SCIENCE_FLOAT_DTYPE.type

# Metadata written on each output quantity
_OUTPUT_ATTRS = {
    "dswe": {
        "units": "m",
        "quantity": "pairwise_dSWE",
        "dswe_difference_definition": DSWE_DEFINITION,
        "long_name": "pairwise change in snow water equivalent",
        "phase_difference_definition": SNOWIN_PHASE_DEFINITION,
    },
    "phase": {
        "units": "rad",
        "quantity": "expected_dry_snow_phase",
        "long_name": "modeled dry-snow interferometric phase",
        "phase_difference_definition": SNOWIN_PHASE_DEFINITION,
        "dswe_difference_definition": DSWE_DEFINITION,
    },
}


class _Model(NamedTuple):
    """One dry-snow model: its phase-per-dSWE factor and provenance."""

    method: str
    phase_per_dswe: xr.DataArray
    dswe_equation: str
    phase_equation: str
    scientific_reference: str
    attrs: dict[str, object]


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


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


def _validate_inputs(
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


def _validate_density(
    like: xr.DataArray, snow_density_kg_m3: xr.DataArray | Real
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
        if density_value >= 917.0:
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


# ---------------------------------------------------------------------------
# Models: each returns its phase-per-dSWE factor [rad per m water equivalent]
# ---------------------------------------------------------------------------


def _leinss_model(
    incidence_angle: xr.DataArray, wavelength_m: float, alpha: float
) -> _Model:
    # Leinss et al. (2015), Eq. 18: phase = 2*pi*alpha*(1.59 + theta^2.5) / lambda * dSWE
    path_factor = _f32(LEINSS_SNOW_PATH_CONSTANT) + incidence_angle ** _f32(2.5)
    phase_per_dswe = _f32(2.0 * math.pi * alpha) * path_factor / _f32(wavelength_m)
    return _Model(
        method="leinss",
        phase_per_dswe=phase_per_dswe,
        dswe_equation=(
            "dSWE = phase * wavelength_m / "
            "(2*pi*alpha*(1.59 + incidence_angle_rad**2.5))"
        ),
        phase_equation=(
            "phase = dSWE * 2*pi*alpha*(1.59 + incidence_angle_rad**2.5) / wavelength_m"
        ),
        scientific_reference="Leinss et al. (2015), Eq. 18",
        attrs={"alpha": alpha, "snow_path_constant": LEINSS_SNOW_PATH_CONSTANT},
    )


def _oveisgharan_model(
    incidence_angle: xr.DataArray,
    wavelength_m: float,
    *,
    coefficients: tuple[float, float, float],
    method: str,
    scientific_reference: str,
) -> _Model:
    # phase = -2 * kappa * A(theta) * dSWE, with A(theta) a fitted quadratic
    c2, c1, c0 = map(_f32, coefficients)
    a_theta = c2 * incidence_angle ** _f32(2) + c1 * incidence_angle + c0
    kappa = _f32(2.0 * math.pi / wavelength_m)
    phase_per_dswe = _f32(-2.0) * kappa * a_theta
    a_theta_text = (
        f"A(theta)={coefficients[0]}*theta**2"
        f"{coefficients[1]:+}*theta{coefficients[2]:+}; "
        "kappa=2*pi/wavelength_m"
    )
    return _Model(
        method=method,
        phase_per_dswe=phase_per_dswe,
        dswe_equation=f"dSWE = phase / (-2*kappa*A(theta)); {a_theta_text}",
        phase_equation=f"phase = -2*kappa*A(theta)*dSWE; {a_theta_text}",
        scientific_reference=scientific_reference,
        attrs={"a_theta_coefficients": list(coefficients)},
    )


def _snow_permittivity(
    density: xr.DataArray,
    permittivity_model: DensityPermittivityModel,
) -> tuple[xr.DataArray, str]:
    """Return dry-snow relative permittivity from density [kg m-3] and its source."""
    if permittivity_model not in {"guneriussen2001", "webb2021", "maetzler"}:
        raise ValueError(
            "permittivity_model must be 'guneriussen2001', 'webb2021', or 'maetzler'"
        )
    density_g_cm3 = density / _f32(1000.0)
    if permittivity_model == "guneriussen2001":
        permittivity = (
            _f32(1.0) + _f32(1.6) * density_g_cm3 + _f32(1.8) * density_g_cm3 ** _f32(3)
        )
        reference = "Mätzler (1996) and Wiesmann & Mätzler (1999) density relation"
    elif permittivity_model == "webb2021":
        permittivity = (
            _f32(1.0) + _f32(0.0014) * density + _f32(2.0e-7) * density ** _f32(2)
        )
        reference = "Webb et al. (2021), Eq. 5; corrected in 2022"
    else:
        # Piecewise: polynomial below 0.4 g cm-3, mixing formula above
        ice_fraction = density_g_cm3 / _f32(0.917)
        permittivity = xr.where(
            density_g_cm3 < _f32(0.4),
            _f32(1.0)
            + _f32(1.5995) * density_g_cm3
            + _f32(1.861) * density_g_cm3 ** _f32(3),
            ((_f32(1.0) - ice_fraction) + _f32(1.4759) * ice_fraction) ** _f32(3),
        )
        reference = (
            "Mätzler (1987), piecewise model reproduced in "
            "Oveisgharan et al. (2024), Eq. 1"
        )
    return permittivity, reference


def _guneriussen_model(
    incidence_angle: xr.DataArray,
    wavelength_m: float,
    density: xr.DataArray,
    snow_density_kg_m3: xr.DataArray | Real,
    permittivity_model: DensityPermittivityModel,
) -> _Model:
    # phase = -2 * kappa * (cos(theta) - sqrt(eps - sin^2(theta))) * snow_depth_change,
    # and snow_depth_change = dSWE * (water density / snow density)
    permittivity, permittivity_reference = _snow_permittivity(
        density, permittivity_model
    )
    theta = incidence_angle
    refraction = np.cos(theta) - np.sqrt(permittivity - np.sin(theta) ** _f32(2))
    kappa = _f32(2.0 * math.pi / wavelength_m)
    depth_per_dswe = _f32(GUNERIUSSEN_WATER_DENSITY_KG_M3) / density
    phase_per_dswe = _f32(-2.0) * kappa * refraction * depth_per_dswe

    attrs: dict[str, object] = {
        "snow_density_source": (
            f"DataArray:{snow_density_kg_m3.name or 'snow_density'}"
            if isinstance(snow_density_kg_m3, xr.DataArray)
            else "scalar parameter"
        ),
        "snow_density_units": "kg m-3",
        "water_density_kg_m3": GUNERIUSSEN_WATER_DENSITY_KG_M3,
        "permittivity_model": permittivity_model,
    }
    if not isinstance(snow_density_kg_m3, xr.DataArray):
        attrs["snow_density_kg_m3"] = float(snow_density_kg_m3)
    return _Model(
        method="guneriussen",
        phase_per_dswe=phase_per_dswe,
        dswe_equation=(
            "snow_depth_change = phase / "
            "(-2*kappa*(cos(theta)-sqrt(epsilon-sin(theta)^2))); "
            "dSWE = snow_depth_change * (snow_density_kg_m3/1000); "
            "kappa=2*pi/wavelength_m"
        ),
        phase_equation=(
            "snow_depth_change = dSWE * (1000/snow_density_kg_m3); "
            "phase = -2*kappa*(cos(theta)-sqrt(epsilon-sin(theta)^2))*snow_depth_change; "
            "kappa=2*pi/wavelength_m"
        ),
        scientific_reference="Guneriussen et al. (2001); " + permittivity_reference,
        attrs=attrs,
    )


# ---------------------------------------------------------------------------
# Shared retrieval (phase -> dSWE) and forward model (dSWE -> phase)
# ---------------------------------------------------------------------------


def _labelled_output(
    values: xr.DataArray,
    source: xr.DataArray,
    model: _Model,
    *,
    quantity: Literal["phase", "dswe"],
    incidence_reference: str,
    wavelength_m: float,
) -> xr.DataArray:
    """Name and cast the output and record the model provenance in its attrs."""
    result = as_science_float(values).rename(quantity)
    attrs = dict(source.attrs)
    attrs.update(_OUTPUT_ATTRS[quantity])
    attrs.update(
        {
            "incidence_angle_reference": incidence_reference,
            "wavelength_m": wavelength_m,
            "wavelength_source": "explicit wavelength_m",
            "retrieval_method": model.method,
            "equation": (
                model.dswe_equation if quantity == "dswe" else model.phase_equation
            ),
            "scientific_reference": model.scientific_reference,
        }
    )
    attrs.update(model.attrs)
    result.attrs = attrs
    return result


def _phase_to_dswe(
    phase: xr.DataArray, model: _Model, incidence_reference: str, wavelength_m: float
) -> xr.DataArray:
    return _labelled_output(
        phase / model.phase_per_dswe,
        phase,
        model,
        quantity="dswe",
        incidence_reference=incidence_reference,
        wavelength_m=wavelength_m,
    )


def _dswe_to_phase(
    dswe: xr.DataArray, model: _Model, incidence_reference: str, wavelength_m: float
) -> xr.DataArray:
    return _labelled_output(
        dswe * model.phase_per_dswe,
        dswe,
        model,
        quantity="phase",
        incidence_reference=incidence_reference,
        wavelength_m=wavelength_m,
    )


# ---------------------------------------------------------------------------
# Public API: phase -> dSWE
# ---------------------------------------------------------------------------


def compute_leinss_dswe(
    phase: xr.DataArray,
    incidence_angle: xr.DataArray,
    *,
    wavelength_m: float,
    alpha: float = 1.0,
) -> xr.DataArray:
    r"""Compute pairwise dSWE with the Leinss et al. approximation.

    ``phase`` must use SnowIn's reference-minus-secondary phase direction in
    radians. ``incidence_angle`` must be aligned radians and declare whether it
    is local or ellipsoid-referenced. Supply wavelength explicitly in metres.

    The stock values are ``alpha=1`` and the empirical path constant ``1.59``.
    Product adapters should resolve wavelength from authoritative metadata.
    Positive snow-related phase gives positive dSWE (secondary minus reference);
    atmosphere and reference offsets must be handled explicitly.
    """
    phase, incidence_angle, wavelength_m, incidence_reference = _validate_inputs(
        phase, incidence_angle, wavelength_m, quantity="phase"
    )
    alpha = validate_positive_scalar("alpha", alpha)
    model = _leinss_model(incidence_angle, wavelength_m, alpha)
    return _phase_to_dswe(phase, model, incidence_reference, wavelength_m)


def compute_guneriussen_dswe(
    phase: xr.DataArray,
    incidence_angle: xr.DataArray,
    *,
    snow_density_kg_m3: xr.DataArray | Real,
    wavelength_m: float,
    permittivity_model: DensityPermittivityModel = "guneriussen2001",
) -> xr.DataArray:
    r"""Compute pairwise dSWE with the density-dependent Guneriussen model.

    Phase is reference-minus-secondary in radians. Positive snow-related phase
    yields positive SWE_secondary - SWE_reference in metres; other measured
    phase contributions require explicit correction and referencing.

    Snow density is required because the phase response depends on both snow
    permittivity and the snow-to-water density ratio. Scalar density values use
    kg m-3; a density DataArray must be aligned with ``phase`` and declare
    ``units='kg m-3'``. The stock density-to-permittivity model is
    ``guneriussen2001``; alternatives are ``webb2021`` and ``maetzler``.

    The published conversion uses water density 1000 kg m-3. Wavelength is
    supplied explicitly in metres.
    """
    phase, incidence_angle, wavelength_m, incidence_reference = _validate_inputs(
        phase, incidence_angle, wavelength_m, quantity="phase"
    )
    density = _validate_density(phase, snow_density_kg_m3)
    model = _guneriussen_model(
        incidence_angle, wavelength_m, density, snow_density_kg_m3, permittivity_model
    )
    return _phase_to_dswe(phase, model, incidence_reference, wavelength_m)


def compute_oveisgharan_dswe(
    phase: xr.DataArray,
    incidence_angle: xr.DataArray,
    *,
    wavelength_m: float,
) -> xr.DataArray:
    r"""Compute pairwise dSWE with the Oveisgharan et al. fitted model.

    Phase is reference-minus-secondary in radians. Positive snow-related phase
    yields positive SWE_secondary - SWE_reference in metres; other measured
    phase contributions require explicit correction and referencing.

    This density-independent method uses the published incidence polynomial;
    it has no snow-density or Leinss ``alpha`` parameter. Supply a wavelength
    explicitly in metres.
    """
    phase, incidence_angle, wavelength_m, incidence_reference = _validate_inputs(
        phase, incidence_angle, wavelength_m, quantity="phase"
    )
    model = _oveisgharan_model(
        incidence_angle,
        wavelength_m,
        coefficients=OVEISGHARAN_A_THETA_COEFFICIENTS,
        method="oveisgharan",
        scientific_reference="Oveisgharan et al. (2024)",
    )
    return _phase_to_dswe(phase, model, incidence_reference, wavelength_m)


def compute_oveisgharan_2026_dswe(
    phase: xr.DataArray,
    incidence_angle: xr.DataArray,
    *,
    wavelength_m: float,
) -> xr.DataArray:
    r"""Compute pairwise dSWE with the Oveisgharan et al. (2026) Eq. 1 model.

    Phase is reference-minus-secondary in radians. Positive snow-related phase
    yields positive SWE_secondary - SWE_reference in metres; other measured
    phase contributions require explicit correction and referencing.

    Uses the updated incidence polynomial
    ``A(theta) = -0.3385*theta**2 + 0.0486*theta - 0.8647`` from Oveisgharan
    et al. (2026), *The Cryosphere*, 20, 4537, Eq. 1. Supply a wavelength
    explicitly in metres.
    """
    phase, incidence_angle, wavelength_m, incidence_reference = _validate_inputs(
        phase, incidence_angle, wavelength_m, quantity="phase"
    )
    model = _oveisgharan_model(
        incidence_angle,
        wavelength_m,
        coefficients=OVEISGHARAN_2026_A_THETA_COEFFICIENTS,
        method="oveisgharan_2026",
        scientific_reference="Oveisgharan et al. (2026), Eq. 1",
    )
    return _phase_to_dswe(phase, model, incidence_reference, wavelength_m)


# ---------------------------------------------------------------------------
# Public API: dSWE -> expected dry-snow phase (exact inverses of the above)
# ---------------------------------------------------------------------------


def compute_leinss_phase(
    dswe: xr.DataArray,
    incidence_angle: xr.DataArray,
    *,
    wavelength_m: float,
    alpha: float = 1.0,
) -> xr.DataArray:
    """Compute expected dry-snow phase from pairwise dSWE via Leinss et al. (2015).

    Exact algebraic inverse of :func:`compute_leinss_dswe`. Returns phase in
    radians using SnowIn's ``reference_minus_secondary`` convention.
    """
    dswe, incidence_angle, wavelength_m, incidence_reference = _validate_inputs(
        dswe, incidence_angle, wavelength_m, quantity="dswe"
    )
    alpha = validate_positive_scalar("alpha", alpha)
    model = _leinss_model(incidence_angle, wavelength_m, alpha)
    return _dswe_to_phase(dswe, model, incidence_reference, wavelength_m)


def compute_guneriussen_phase(
    dswe: xr.DataArray,
    incidence_angle: xr.DataArray,
    *,
    snow_density_kg_m3: xr.DataArray | Real,
    wavelength_m: float,
    permittivity_model: DensityPermittivityModel = "guneriussen2001",
) -> xr.DataArray:
    """Compute expected dry-snow phase from pairwise dSWE via Guneriussen et al. (2001).

    Exact algebraic inverse of :func:`compute_guneriussen_dswe`. Returns phase
    in radians using SnowIn's ``reference_minus_secondary`` convention.
    """
    dswe, incidence_angle, wavelength_m, incidence_reference = _validate_inputs(
        dswe, incidence_angle, wavelength_m, quantity="dswe"
    )
    density = _validate_density(dswe, snow_density_kg_m3)
    model = _guneriussen_model(
        incidence_angle, wavelength_m, density, snow_density_kg_m3, permittivity_model
    )
    return _dswe_to_phase(dswe, model, incidence_reference, wavelength_m)


def compute_oveisgharan_phase(
    dswe: xr.DataArray,
    incidence_angle: xr.DataArray,
    *,
    wavelength_m: float,
) -> xr.DataArray:
    """Compute expected dry-snow phase from pairwise dSWE via Oveisgharan et al. (2024).

    Exact algebraic inverse of :func:`compute_oveisgharan_dswe`. Returns phase
    in radians using SnowIn's ``reference_minus_secondary`` convention.
    """
    dswe, incidence_angle, wavelength_m, incidence_reference = _validate_inputs(
        dswe, incidence_angle, wavelength_m, quantity="dswe"
    )
    model = _oveisgharan_model(
        incidence_angle,
        wavelength_m,
        coefficients=OVEISGHARAN_A_THETA_COEFFICIENTS,
        method="oveisgharan",
        scientific_reference="Oveisgharan et al. (2024)",
    )
    return _dswe_to_phase(dswe, model, incidence_reference, wavelength_m)


def compute_oveisgharan_2026_phase(
    dswe: xr.DataArray,
    incidence_angle: xr.DataArray,
    *,
    wavelength_m: float,
) -> xr.DataArray:
    """Compute expected dry-snow phase from pairwise dSWE via Oveisgharan et al. (2026).

    Exact algebraic inverse of :func:`compute_oveisgharan_2026_dswe`. Returns phase
    in radians using SnowIn's ``reference_minus_secondary`` convention.
    """
    dswe, incidence_angle, wavelength_m, incidence_reference = _validate_inputs(
        dswe, incidence_angle, wavelength_m, quantity="dswe"
    )
    model = _oveisgharan_model(
        incidence_angle,
        wavelength_m,
        coefficients=OVEISGHARAN_2026_A_THETA_COEFFICIENTS,
        method="oveisgharan_2026",
        scientific_reference="Oveisgharan et al. (2026), Eq. 1",
    )
    return _dswe_to_phase(dswe, model, incidence_reference, wavelength_m)
