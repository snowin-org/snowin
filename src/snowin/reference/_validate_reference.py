"""Input checks shared by the phase-referencing functions in :mod:`snowin.reference`."""

from __future__ import annotations

import numpy as np
import xarray as xr

from .._phase_contract import require_canonical_phase
from .._precision import as_science_float
from .._validation import validate_matching_spatial_ref

REFERENCE_CONTRIBUTOR_DIM = "reference_contributor"
ANGLE_UNITS = {"rad", "radian", "radians"}


def require_pair(pair: object, phase_variable: str = "phase") -> xr.DataArray:
    """Return the phase variable of a pair Dataset, or raise if there is none."""
    if not isinstance(pair, xr.Dataset) or phase_variable not in pair:
        raise TypeError(f"pair must be an xarray.Dataset containing {phase_variable!r}")
    return pair[phase_variable]


def require_yx(phase: xr.DataArray, phase_variable: str) -> None:
    if phase.dims != ("y", "x"):
        raise ValueError(
            f"{phase_variable!r} must use dimensions ('y', 'x'); got {phase.dims!r}"
        )


def require_grid_aligned(name: str, value: object, phase: xr.DataArray) -> None:
    """Reject a 2-D input that is not on the phase grid.

    Sizes must match, and any x/y coordinates the input carries must equal the
    phase coordinates, so inputs are never combined by position by accident.
    """
    if not isinstance(value, xr.DataArray) or value.dims != ("y", "x"):
        raise TypeError(f"{name} must be a 2-D ('y', 'x') xarray.DataArray")
    if value.sizes != phase.sizes:
        raise ValueError(f"{name} must match the phase grid size")
    for dim in ("y", "x"):
        if dim in value.coords and not np.array_equal(
            value.coords[dim].values, phase.coords[dim].values
        ):
            raise ValueError(f"{name} {dim} coordinates differ from the phase grid")
    validate_matching_spatial_ref(phase, value, label=name)


def require_boolean_mask(name: str, mask: xr.DataArray) -> None:
    # A float mask with NaN would otherwise cast to all-True
    if mask.dtype.kind != "b":
        raise TypeError(f"{name} must contain boolean values")


def declared_expected_phase(name: str, value: object) -> np.ndarray:
    """Return expected phase values only if they declare units and sign convention."""
    if not isinstance(value, xr.DataArray):
        raise TypeError(
            f"{name} must be an xarray.DataArray declaring units='rad' and "
            "phase_difference_definition; compute_*_phase returns one"
        )
    if value.attrs.get("units") not in ANGLE_UNITS:
        raise ValueError(f"{name} must declare radians in its units metadata")
    require_canonical_phase(value.attrs, name)
    return np.asarray(value.values, dtype=float).ravel()


def _contributor_vector(name: str, value: object) -> xr.DataArray:
    if not isinstance(value, xr.DataArray) or value.ndim != 1:
        raise TypeError(f"{name} must be a one-dimensional xarray.DataArray")
    return value.rename({value.dims[0]: REFERENCE_CONTRIBUTOR_DIM})


def contributor_inputs(
    observed_phase: xr.DataArray | None,
    expected_phase: xr.DataArray | None,
    weights: xr.DataArray | None,
    contributor_id: xr.DataArray | None,
    exclusion_reason: xr.DataArray | None,
) -> tuple[xr.DataArray, ...]:
    """Check per-contributor inputs and put them on the contributor dimension.

    Returns observed phase, expected phase and weights (science precision),
    contributor IDs and caller exclusion reasons ('eligible' when not given).
    """
    if observed_phase is None or expected_phase is None or weights is None:
        raise TypeError(
            "observed_phase, expected_phase, and weights are required for "
            "contributor-based reference methods"
        )
    observed = _contributor_vector("observed_phase", observed_phase)
    expected = _contributor_vector("expected_phase", expected_phase)
    weight = _contributor_vector("weights", weights)
    if not (
        observed.sizes == expected.sizes == weight.sizes
        and observed.sizes[REFERENCE_CONTRIBUTOR_DIM] > 0
    ):
        raise ValueError(
            "observed_phase, expected_phase, and weights must have identical "
            "non-empty lengths"
        )
    if observed.attrs.get("units") not in ANGLE_UNITS:
        raise ValueError("observed_phase must declare radians in its units metadata")
    if expected.attrs.get("units") not in ANGLE_UNITS:
        raise ValueError("expected_phase must declare radians in its units metadata")
    require_canonical_phase(observed.attrs, "observed_phase")
    require_canonical_phase(expected.attrs, "expected_phase")
    observed = as_science_float(observed)
    expected = as_science_float(expected)
    weight = as_science_float(weight)

    # Contributor labels: the observed vector's own, or 0..n-1
    n = observed.sizes[REFERENCE_CONTRIBUTOR_DIM]
    label = {
        REFERENCE_CONTRIBUTOR_DIM: observed.coords.get(
            REFERENCE_CONTRIBUTOR_DIM, np.arange(n)
        )
    }
    if contributor_id is None:
        identifiers = xr.DataArray(
            [str(index) for index in range(n)],
            dims=(REFERENCE_CONTRIBUTOR_DIM,),
            coords=label,
            name="reference_contributor_id",
        )
    else:
        identifiers = _contributor_vector("contributor_id", contributor_id)
        if identifiers.sizes != observed.sizes:
            raise ValueError("contributor_id must match reference contributor length")
        identifiers = identifiers.astype(str).rename("reference_contributor_id")

    if exclusion_reason is None:
        caller_reasons = xr.DataArray(
            np.full(n, "eligible", dtype="U8"),
            dims=(REFERENCE_CONTRIBUTOR_DIM,),
            coords=label,
        )
    else:
        caller_reasons = _contributor_vector("exclusion_reason", exclusion_reason)
        if caller_reasons.sizes != observed.sizes:
            raise ValueError("exclusion_reason must match reference contributor length")
        caller_reasons = caller_reasons.astype(str)
    caller_reasons = caller_reasons.rename("reference_caller_exclusion_reason")
    return observed, expected, weight, identifiers, caller_reasons
