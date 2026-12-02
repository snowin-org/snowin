"""Named xarray-native phase-to-dSWE retrieval methods.

The public functions accept phase in SnowIn's required convention.
Product-specific phase conventions belong at an adapter boundary. Wavelength
is supplied explicitly or resolved from authoritative product metadata.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Literal

import numpy as np
import xarray as xr

from .._phase_contract import DSWE_DEFINITION, PHASE_DEFINITION, require_canonical_phase
from .._precision import SCIENCE_FLOAT_DTYPE, as_science_float
from .._validation import validate_matching_spatial_ref, validate_positive_scalar

LEINSS_SNOW_PATH_CONSTANT = 1.59
"""Empirical dry-snow path constant in the Leinss approximation."""

SNOWIN_PHASE_DEFINITION = PHASE_DEFINITION
"""SnowIn's required phase orientation."""

_VALID_ANGLE_UNITS = {"rad", "radian", "radians"}
_VALID_DSWE_UNITS = {"m", "meter", "meters", "metre", "metres"}
_VALID_INCIDENCE_REFERENCES = {"ellipsoid", "local"}
_VALID_DENSITY_UNITS = {"kg m-3", "kg/m3", "kg/m^3", "kg m^-3"}
DensityPermittivityModel = Literal["guneriussen2001", "webb2021", "maetzler"]

GUNERIUSSEN_WATER_DENSITY_KG_M3 = 1000.0
"""Stock water density used to convert snow-depth change to dSWE."""

OVEISGHARAN_A_THETA_COEFFICIENTS = (-0.6784, 0.2899, -0.8473)
"""Published Oveisgharan et al. (2024) polynomial coefficients, highest order first."""

OVEISGHARAN_2026_A_THETA_COEFFICIENTS = (-0.3385, 0.0486, -0.8647)
"""Published Oveisgharan et al. (2026), Eq. 1 polynomial coefficients, highest order first."""


def _validate_positive_scalar(name: str, value: object) -> float:
    return validate_positive_scalar(name, value)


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


def _validate_alignment(phase: xr.DataArray, incidence_angle: xr.DataArray) -> None:
    if phase.dims != incidence_angle.dims or phase.sizes != incidence_angle.sizes:
        raise ValueError(
            "phase and incidence_angle must have identical dimensions and sizes; "
            "align or resample them at an adapter boundary"
        )

    for dim in phase.dims:
        phase_coord = phase.coords.get(dim)
        incidence_coord = incidence_angle.coords.get(dim)
        if phase_coord is None or incidence_coord is None:
            if phase_coord is not None or incidence_coord is not None:
                raise ValueError(
                    f"phase and incidence_angle have mismatched coordinate metadata for {dim!r}"
                )
        elif not phase_coord.equals(incidence_coord):
            raise ValueError(
                f"phase and incidence_angle coordinates differ for dimension {dim!r}"
            )
    validate_matching_spatial_ref(
        phase, incidence_angle, label="phase and incidence_angle"
    )


def _validate_domain_block(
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


def _validate_domain(
    value: xr.DataArray,
    *,
    name: str,
    lower_bound: float | None,
    lower_inclusive: bool = False,
    upper_exclusive: float | None,
    message: str,
) -> xr.DataArray:
    """Check eager values now and lazy chunks when a caller computes them."""
    data = value.data
    if np.dtype(data.dtype).kind not in "biuf":
        raise TypeError(f"{name} must contain real numeric values")
    if hasattr(data, "chunks"):
        checked_data = data.map_blocks(
            _validate_domain_block,
            lower_bound=lower_bound,
            lower_inclusive=lower_inclusive,
            upper_exclusive=upper_exclusive,
            message=message,
            dtype=SCIENCE_FLOAT_DTYPE,
        )
        return value.copy(data=checked_data)
    try:
        checked = _validate_domain_block(
            data,
            lower_bound=lower_bound,
            lower_inclusive=lower_inclusive,
            upper_exclusive=upper_exclusive,
            message=message,
        )
    except (TypeError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc) == message:
            raise
        raise TypeError(f"{name} must contain real numeric values") from exc
    return value.copy(data=checked)


def _validate_incidence_domain(incidence_angle: xr.DataArray) -> xr.DataArray:
    return _validate_domain(
        incidence_angle,
        name="incidence_angle",
        lower_bound=0.0,
        lower_inclusive=True,
        upper_exclusive=math.pi / 2.0,
        message="incidence_angle values must be in [0, pi/2); NaN is allowed",
    )


def _validate_common_inputs(
    phase: xr.DataArray,
    incidence_angle: xr.DataArray,
    wavelength_m: float,
) -> tuple[xr.DataArray, xr.DataArray, float, str, str]:
    phase = _require_data_array("phase", phase)
    incidence_angle = _require_data_array("incidence_angle", incidence_angle)
    _require_radians("phase", phase)
    _require_radians("incidence_angle", incidence_angle)

    incidence_reference = incidence_angle.attrs.get("incidence_angle_reference")
    if incidence_reference is None:
        raise ValueError("incidence_angle_reference is missing")
    if incidence_reference not in _VALID_INCIDENCE_REFERENCES:
        raise ValueError(
            f"incidence_angle_reference {incidence_reference!r} is unsupported; "
            "expected 'local' or 'ellipsoid'"
        )

    require_canonical_phase(phase.attrs, "phase")

    _validate_alignment(phase, incidence_angle)
    phase = _validate_domain(
        phase,
        name="phase",
        lower_bound=None,
        upper_exclusive=None,
        message="phase values must be finite; NaN is allowed",
    )
    incidence_angle = _validate_incidence_domain(incidence_angle)
    resolved_wavelength = _validate_positive_scalar("wavelength_m", wavelength_m)
    wavelength_source = "explicit wavelength_m"
    return (
        phase,
        incidence_angle,
        resolved_wavelength,
        incidence_reference,
        wavelength_source,
    )


def _validate_density(
    phase: xr.DataArray, snow_density_kg_m3: xr.DataArray | Real
) -> xr.DataArray:
    if isinstance(snow_density_kg_m3, xr.DataArray):
        density = snow_density_kg_m3
        units = density.attrs.get("units")
        if units not in _VALID_DENSITY_UNITS:
            raise ValueError("snow_density_kg_m3 DataArray must declare units='kg m-3'")
        if density.ndim == 0:
            density = density.broadcast_like(phase)
        else:
            _validate_alignment(phase, density)
    else:
        density_value = _validate_positive_scalar(
            "snow_density_kg_m3", snow_density_kg_m3
        )
        if density_value >= 917.0:
            raise ValueError("snow_density_kg_m3 values must be in (0, 917)")
        density = xr.full_like(phase, density_value, dtype=SCIENCE_FLOAT_DTYPE)

    density = _validate_domain(
        density,
        name="snow_density_kg_m3",
        lower_bound=0.0,
        upper_exclusive=917.0,
        message="snow_density_kg_m3 values must be in (0, 917); NaN is allowed",
    )
    density = density.copy(deep=False).rename("snow_density")
    density.attrs = {"units": "kg m-3"}
    return density


def _result(
    source_phase: xr.DataArray,
    dswe: xr.DataArray,
    incidence_reference: str,
    wavelength_m: float,
    wavelength_source: str,
    *,
    method: str,
    equation: str,
    scientific_reference: str,
    method_attrs: dict[str, object] | None = None,
) -> xr.DataArray:
    result = as_science_float(dswe).rename("dswe")
    attrs = dict(source_phase.attrs)
    attrs.update(
        {
            "units": "m",
            "quantity": "pairwise_dSWE",
            "dswe_difference_definition": DSWE_DEFINITION,
            "long_name": "pairwise change in snow water equivalent",
            "phase_difference_definition": SNOWIN_PHASE_DEFINITION,
            "incidence_angle_reference": incidence_reference,
            "wavelength_m": wavelength_m,
            "wavelength_source": wavelength_source,
            "retrieval_method": method,
            "equation": equation,
            "scientific_reference": scientific_reference,
        }
    )
    if method_attrs:
        attrs.update(method_attrs)
    result.attrs = attrs
    return result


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
    phase, incidence_angle, wavelength_m, incidence_reference, wavelength_source = (
        _validate_common_inputs(
            phase,
            incidence_angle,
            wavelength_m,
        )
    )
    alpha = _validate_positive_scalar("alpha", alpha)
    # Typed scalars also preserve Float32 for 0-D arrays on NumPy 1.x.
    scalar = SCIENCE_FLOAT_DTYPE.type
    dswe = (
        phase
        * scalar(wavelength_m)
        / (
            scalar(2.0 * math.pi * alpha)
            * (scalar(LEINSS_SNOW_PATH_CONSTANT) + incidence_angle ** scalar(2.5))
        )
    )
    result = _result(
        phase,
        dswe,
        incidence_reference,
        wavelength_m,
        wavelength_source,
        method="leinss",
        equation=(
            "dSWE = phase * wavelength_m / "
            "(2*pi*alpha*(1.59 + incidence_angle_rad**2.5))"
        ),
        scientific_reference="Leinss et al. (2015), Eq. 18",
        method_attrs={"alpha": alpha, "snow_path_constant": LEINSS_SNOW_PATH_CONSTANT},
    )
    return result


def _snow_permittivity(
    density: xr.DataArray,
    permittivity_model: DensityPermittivityModel,
) -> tuple[xr.DataArray, str]:
    if permittivity_model not in {"guneriussen2001", "webb2021", "maetzler"}:
        raise ValueError(
            "permittivity_model must be 'guneriussen2001', 'webb2021', or 'maetzler'"
        )
    scalar = SCIENCE_FLOAT_DTYPE.type
    density_g_cm3 = density / scalar(1000.0)
    if permittivity_model == "guneriussen2001":
        permittivity = (
            scalar(1.0)
            + scalar(1.6) * density_g_cm3
            + scalar(1.8) * density_g_cm3 ** scalar(3)
        )
        permittivity_reference = (
            "Mätzler (1996) and Wiesmann & Mätzler (1999) density relation"
        )
    elif permittivity_model == "webb2021":
        permittivity = (
            scalar(1.0)
            + scalar(0.0014) * density
            + scalar(2.0e-7) * density ** scalar(2)
        )
        permittivity_reference = "Webb et al. (2021), Eq. 5; corrected in 2022"
    else:
        permittivity = xr.where(
            density_g_cm3 < scalar(0.4),
            scalar(1.0)
            + scalar(1.5995) * density_g_cm3
            + scalar(1.861) * density_g_cm3 ** scalar(3),
            (
                (scalar(1.0) - density_g_cm3 / scalar(0.917))
                + scalar(1.4759) * (density_g_cm3 / scalar(0.917))
            )
            ** scalar(3),
        )
        permittivity_reference = "Mätzler (1987), piecewise model reproduced in Oveisgharan et al. (2024), Eq. 1"
    return permittivity, permittivity_reference


def _validate_forward_inputs(
    dswe: xr.DataArray,
    incidence_angle: xr.DataArray,
    wavelength_m: float,
) -> tuple[xr.DataArray, xr.DataArray, float, str, str]:
    dswe = _require_data_array("dswe", dswe)
    incidence_angle = _require_data_array("incidence_angle", incidence_angle)
    units = dswe.attrs.get("units")
    if units not in _VALID_DSWE_UNITS:
        raise ValueError(f"dswe must declare units in metres; got {units!r}")
    dswe_definition = dswe.attrs.get("dswe_difference_definition")
    if dswe_definition != DSWE_DEFINITION:
        raise ValueError(
            "dswe must explicitly declare "
            f"dswe_difference_definition={DSWE_DEFINITION!r}; got {dswe_definition!r}"
        )
    _require_radians("incidence_angle", incidence_angle)
    incidence_reference = incidence_angle.attrs.get("incidence_angle_reference")
    if incidence_reference is None:
        raise ValueError("incidence_angle_reference is missing")
    if incidence_reference not in _VALID_INCIDENCE_REFERENCES:
        raise ValueError(
            f"incidence_angle_reference {incidence_reference!r} is unsupported; "
            "expected 'local' or 'ellipsoid'"
        )
    _validate_alignment(dswe, incidence_angle)
    dswe = _validate_domain(
        dswe,
        name="dswe",
        lower_bound=None,
        upper_exclusive=None,
        message="dswe values must be finite; NaN is allowed",
    )
    incidence_angle = _validate_incidence_domain(incidence_angle)
    resolved_wavelength = _validate_positive_scalar("wavelength_m", wavelength_m)
    return (
        dswe,
        incidence_angle,
        resolved_wavelength,
        incidence_reference,
        "explicit wavelength_m",
    )


def _forward_result(
    source_dswe: xr.DataArray,
    phase: xr.DataArray,
    incidence_reference: str,
    wavelength_m: float,
    wavelength_source: str,
    *,
    method: str,
    equation: str,
    scientific_reference: str,
    method_attrs: dict[str, object] | None = None,
) -> xr.DataArray:
    result = as_science_float(phase).rename("phase")
    attrs = dict(source_dswe.attrs)
    attrs.update(
        {
            "units": "rad",
            "quantity": "expected_dry_snow_phase",
            "long_name": "modeled dry-snow interferometric phase",
            "phase_difference_definition": SNOWIN_PHASE_DEFINITION,
            "dswe_difference_definition": DSWE_DEFINITION,
            "incidence_angle_reference": incidence_reference,
            "wavelength_m": wavelength_m,
            "wavelength_source": wavelength_source,
            "retrieval_method": method,
            "equation": equation,
            "scientific_reference": scientific_reference,
        }
    )
    if method_attrs:
        attrs.update(method_attrs)
    result.attrs = attrs
    return result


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
    phase, incidence_angle, wavelength_m, incidence_reference, wavelength_source = (
        _validate_common_inputs(
            phase,
            incidence_angle,
            wavelength_m,
        )
    )
    density = _validate_density(phase, snow_density_kg_m3)
    permittivity, permittivity_reference = _snow_permittivity(
        density, permittivity_model
    )
    scalar = SCIENCE_FLOAT_DTYPE.type
    theta = incidence_angle
    refraction = np.cos(theta) - np.sqrt(permittivity - np.sin(theta) ** scalar(2))
    kappa = scalar(2.0 * math.pi / wavelength_m)
    density_ratio = density / scalar(GUNERIUSSEN_WATER_DENSITY_KG_M3)
    snow_depth_change = phase / (scalar(-2.0) * kappa * refraction)
    dswe = snow_depth_change * density_ratio
    density_source = (
        f"DataArray:{snow_density_kg_m3.name or 'snow_density'}"
        if isinstance(snow_density_kg_m3, xr.DataArray)
        else "scalar parameter"
    )
    method_attrs: dict[str, object] = {
        "snow_density_source": density_source,
        "snow_density_units": "kg m-3",
        "water_density_kg_m3": GUNERIUSSEN_WATER_DENSITY_KG_M3,
        "permittivity_model": permittivity_model,
    }
    if not isinstance(snow_density_kg_m3, xr.DataArray):
        method_attrs["snow_density_kg_m3"] = float(snow_density_kg_m3)
    return _result(
        phase,
        dswe,
        incidence_reference,
        wavelength_m,
        wavelength_source,
        method="guneriussen",
        equation=(
            "snow_depth_change = phase / "
            "(-2*kappa*(cos(theta)-sqrt(epsilon-sin(theta)^2))); "
            "dSWE = snow_depth_change * (snow_density_kg_m3/1000); "
            "kappa=2*pi/wavelength_m"
        ),
        scientific_reference=("Guneriussen et al. (2001); " + permittivity_reference),
        method_attrs=method_attrs,
    )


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
    phase, incidence_angle, wavelength_m, incidence_reference, wavelength_source = (
        _validate_common_inputs(
            phase,
            incidence_angle,
            wavelength_m,
        )
    )
    scalar = SCIENCE_FLOAT_DTYPE.type
    c2, c1, c0 = map(scalar, OVEISGHARAN_A_THETA_COEFFICIENTS)
    a_theta = c2 * incidence_angle ** scalar(2) + c1 * incidence_angle + c0
    kappa = scalar(2.0 * math.pi / wavelength_m)
    dswe = phase / (scalar(-2.0) * kappa * a_theta)
    return _result(
        phase,
        dswe,
        incidence_reference,
        wavelength_m,
        wavelength_source,
        method="oveisgharan",
        equation=(
            "dSWE = phase / (-2*kappa*A(theta)); "
            "A(theta)=-0.6784*theta**2+0.2899*theta-0.8473; "
            "kappa=2*pi/wavelength_m"
        ),
        scientific_reference="Oveisgharan et al. (2024)",
        method_attrs={"a_theta_coefficients": list(OVEISGHARAN_A_THETA_COEFFICIENTS)},
    )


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
    phase, incidence_angle, wavelength_m, incidence_reference, wavelength_source = (
        _validate_common_inputs(
            phase,
            incidence_angle,
            wavelength_m,
        )
    )
    scalar = SCIENCE_FLOAT_DTYPE.type
    c2, c1, c0 = map(scalar, OVEISGHARAN_2026_A_THETA_COEFFICIENTS)
    a_theta = c2 * incidence_angle ** scalar(2) + c1 * incidence_angle + c0
    kappa = scalar(2.0 * math.pi / wavelength_m)
    dswe = phase / (scalar(-2.0) * kappa * a_theta)
    return _result(
        phase,
        dswe,
        incidence_reference,
        wavelength_m,
        wavelength_source,
        method="oveisgharan_2026",
        equation=(
            "dSWE = phase / (-2*kappa*A(theta)); "
            "A(theta)=-0.3385*theta**2+0.0486*theta-0.8647; "
            "kappa=2*pi/wavelength_m"
        ),
        scientific_reference="Oveisgharan et al. (2026), Eq. 1",
        method_attrs={
            "a_theta_coefficients": list(OVEISGHARAN_2026_A_THETA_COEFFICIENTS)
        },
    )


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
    dswe, incidence_angle, wavelength_m, incidence_reference, wavelength_source = (
        _validate_forward_inputs(dswe, incidence_angle, wavelength_m)
    )
    scalar = SCIENCE_FLOAT_DTYPE.type
    c2, c1, c0 = map(scalar, OVEISGHARAN_2026_A_THETA_COEFFICIENTS)
    a_theta = c2 * incidence_angle ** scalar(2) + c1 * incidence_angle + c0
    kappa = scalar(2.0 * math.pi / wavelength_m)
    phase = scalar(-2.0) * kappa * a_theta * dswe
    return _forward_result(
        dswe,
        phase,
        incidence_reference,
        wavelength_m,
        wavelength_source,
        method="oveisgharan_2026",
        equation=(
            "phase = -2*kappa*A(theta)*dSWE; "
            "A(theta)=-0.3385*theta**2+0.0486*theta-0.8647; "
            "kappa=2*pi/wavelength_m"
        ),
        scientific_reference="Oveisgharan et al. (2026), Eq. 1",
        method_attrs={
            "a_theta_coefficients": list(OVEISGHARAN_2026_A_THETA_COEFFICIENTS)
        },
    )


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
    dswe, incidence_angle, wavelength_m, incidence_reference, wavelength_source = (
        _validate_forward_inputs(dswe, incidence_angle, wavelength_m)
    )
    alpha = _validate_positive_scalar("alpha", alpha)
    scalar = SCIENCE_FLOAT_DTYPE.type
    phase = (
        dswe
        * scalar(2.0 * math.pi * alpha)
        * (scalar(LEINSS_SNOW_PATH_CONSTANT) + incidence_angle ** scalar(2.5))
        / scalar(wavelength_m)
    )
    return _forward_result(
        dswe,
        phase,
        incidence_reference,
        wavelength_m,
        wavelength_source,
        method="leinss",
        equation=(
            "phase = dSWE * 2*pi*alpha*(1.59 + incidence_angle_rad**2.5) / wavelength_m"
        ),
        scientific_reference="Leinss et al. (2015), Eq. 18",
        method_attrs={"alpha": alpha, "snow_path_constant": LEINSS_SNOW_PATH_CONSTANT},
    )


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
    dswe, incidence_angle, wavelength_m, incidence_reference, wavelength_source = (
        _validate_forward_inputs(dswe, incidence_angle, wavelength_m)
    )
    density = _validate_density(dswe, snow_density_kg_m3)
    permittivity, permittivity_reference = _snow_permittivity(
        density, permittivity_model
    )
    scalar = SCIENCE_FLOAT_DTYPE.type
    theta = incidence_angle
    refraction = np.cos(theta) - np.sqrt(permittivity - np.sin(theta) ** scalar(2))
    kappa = scalar(2.0 * math.pi / wavelength_m)
    snow_depth_change = dswe * (scalar(GUNERIUSSEN_WATER_DENSITY_KG_M3) / density)
    phase = scalar(-2.0) * kappa * refraction * snow_depth_change
    density_source = (
        f"DataArray:{snow_density_kg_m3.name or 'snow_density'}"
        if isinstance(snow_density_kg_m3, xr.DataArray)
        else "scalar parameter"
    )
    method_attrs: dict[str, object] = {
        "snow_density_source": density_source,
        "snow_density_units": "kg m-3",
        "water_density_kg_m3": GUNERIUSSEN_WATER_DENSITY_KG_M3,
        "permittivity_model": permittivity_model,
    }
    if not isinstance(snow_density_kg_m3, xr.DataArray):
        method_attrs["snow_density_kg_m3"] = float(snow_density_kg_m3)
    return _forward_result(
        dswe,
        phase,
        incidence_reference,
        wavelength_m,
        wavelength_source,
        method="guneriussen",
        equation=(
            "snow_depth_change = dSWE * (1000/snow_density_kg_m3); "
            "phase = -2*kappa*(cos(theta)-sqrt(epsilon-sin(theta)^2))*snow_depth_change; "
            "kappa=2*pi/wavelength_m"
        ),
        scientific_reference=("Guneriussen et al. (2001); " + permittivity_reference),
        method_attrs=method_attrs,
    )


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
    dswe, incidence_angle, wavelength_m, incidence_reference, wavelength_source = (
        _validate_forward_inputs(dswe, incidence_angle, wavelength_m)
    )
    scalar = SCIENCE_FLOAT_DTYPE.type
    c2, c1, c0 = map(scalar, OVEISGHARAN_A_THETA_COEFFICIENTS)
    a_theta = c2 * incidence_angle ** scalar(2) + c1 * incidence_angle + c0
    kappa = scalar(2.0 * math.pi / wavelength_m)
    phase = scalar(-2.0) * kappa * a_theta * dswe
    return _forward_result(
        dswe,
        phase,
        incidence_reference,
        wavelength_m,
        wavelength_source,
        method="oveisgharan",
        equation=(
            "phase = -2*kappa*A(theta)*dSWE; "
            "A(theta)=-0.6784*theta**2+0.2899*theta-0.8473; "
            "kappa=2*pi/wavelength_m"
        ),
        scientific_reference="Oveisgharan et al. (2024)",
        method_attrs={"a_theta_coefficients": list(OVEISGHARAN_A_THETA_COEFFICIENTS)},
    )
