"""Input checks shared by the phase-referencing functions in :mod:`snowin.phase_reference`."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping

import numpy as np
import xarray as xr

from .._phase_contract import require_canonical_phase
from .._precision import as_science_float
from .._validation import METRE_UNITS, RADIAN_UNITS, validate_matching_spatial_ref

REFERENCE_CONTRIBUTOR_DIM = "reference_contributor"
_COMPONENT_PROVENANCE_KEYS = (
    "reference_component_ids",
    "reference_includes_unconnected_component",
    "reference_spans_multiple_components",
)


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


def require_radian_units(value: xr.DataArray, name: str) -> None:
    """Require explicit radian units metadata on a phase or angle DataArray."""
    units = value.attrs.get("units")
    if not isinstance(units, str) or units.strip().casefold() not in RADIAN_UNITS:
        raise ValueError(f"{name} must declare radians in its units metadata")


def require_metre_units(value: xr.DataArray, name: str) -> None:
    """Require explicit metre elevation units metadata on a DEM DataArray."""
    units = value.attrs.get("units")
    if not isinstance(units, str) or units.strip().casefold() not in METRE_UNITS:
        raise ValueError(f"{name} must declare elevation units of metres")


def require_canonical_yx_phase(pair: xr.Dataset, phase_variable: str) -> xr.DataArray:
    """Validate canonical 2-D ('y', 'x') radian phase on a pair Dataset."""
    phase = pair[phase_variable]
    require_yx(phase, phase_variable)
    require_radian_units(phase, phase_variable)
    require_canonical_phase(pair.attrs, "pair")
    require_canonical_phase(phase.attrs, phase_variable)
    return phase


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


def require_unique_ids(ids: list[str], *, label: str) -> None:
    """Reject duplicate station or contributor identifiers."""
    seen: set[str] = set()
    duplicates: list[str] = []
    for item in ids:
        if item in seen and item not in duplicates:
            duplicates.append(item)
        seen.add(item)
    if duplicates:
        raise ValueError(f"{label} contains duplicate IDs: {duplicates}")


def _require_expected_phase_dataarray(name: str, value: object) -> xr.DataArray:
    if not isinstance(value, xr.DataArray):
        raise TypeError(
            f"{name} must be an xarray.DataArray declaring units='rad' and "
            "phase_difference_definition; compute_*_phase returns one"
        )
    return value


def declared_expected_phase_1d(
    name: str,
    value: object,
    *,
    expected_ids: list[str] | None = None,
) -> np.ndarray:
    """Return 1-D expected phase values after validating shape, units, sign, and labels."""
    da = _require_expected_phase_dataarray(name, value)
    if da.ndim != 1:
        raise ValueError(f"{name} must be a 1-D xarray.DataArray; got {da.ndim}-D")
    require_radian_units(da, name)
    require_canonical_phase(da.attrs, name)
    dim = da.dims[0]
    if expected_ids is not None:
        if da.sizes[dim] != len(expected_ids):
            raise ValueError(f"{name} length must match number of stations")
        if dim in da.coords:
            coord_labels = [str(v) for v in np.asarray(da.coords[dim].values).ravel()]
            if coord_labels != expected_ids:
                raise ValueError(
                    f"{name} coordinate labels {coord_labels} do not match "
                    f"station IDs {expected_ids}"
                )
    return np.asarray(da.values, dtype=float)


def declared_expected_phase_2d(
    name: str, value: object, phase: xr.DataArray
) -> np.ndarray:
    """Return 2-D grid-aligned expected phase after validating units and sign."""
    da = _require_expected_phase_dataarray(name, value)
    require_grid_aligned(name, da, phase)
    require_radian_units(da, name)
    require_canonical_phase(da.attrs, name)
    return np.asarray(da.values, dtype=float)


def _contributor_vector(name: str, value: object) -> xr.DataArray:
    if not isinstance(value, xr.DataArray) or value.ndim != 1:
        raise TypeError(f"{name} must be a one-dimensional xarray.DataArray")
    return value.rename({value.dims[0]: REFERENCE_CONTRIBUTOR_DIM})


def _require_matching_contributor_coords(
    name: str,
    candidate: xr.DataArray,
    reference: xr.DataArray,
) -> None:
    if (
        REFERENCE_CONTRIBUTOR_DIM in candidate.coords
        and REFERENCE_CONTRIBUTOR_DIM in reference.coords
        and not np.array_equal(
            candidate.coords[REFERENCE_CONTRIBUTOR_DIM].values,
            reference.coords[REFERENCE_CONTRIBUTOR_DIM].values,
        )
    ):
        raise ValueError(
            f"{name} coordinate labels do not match observed_phase contributor coordinates"
        )


def _aligned_contributor_vector(
    name: str, value: object, reference: xr.DataArray
) -> xr.DataArray:
    vector = _contributor_vector(name, value)
    if vector.sizes != reference.sizes:
        raise ValueError(f"{name} must match reference contributor length")
    _require_matching_contributor_coords(name, vector, reference)
    return vector


def _normalize_exclusion_reasons(raw: xr.DataArray) -> np.ndarray:
    """Normalize None, NaN, and empty/whitespace strings to 'eligible'."""
    values = np.asarray(raw.values, dtype=object).ravel()
    normalized: list[str] = []
    for item in values:
        if item is None or (
            isinstance(item, (float, np.floating)) and math.isnan(float(item))
        ):
            normalized.append("eligible")
        else:
            text = (
                item.decode("utf-8", errors="replace").strip()
                if isinstance(item, (bytes, np.bytes_))
                else str(item).strip()
            )
            normalized.append(text or "eligible")
    return np.asarray(normalized, dtype=str)


def summarize_connected_components(values: np.ndarray) -> dict[str, object]:
    """Summarize connected-component provenance over valid non-fill labels."""
    arr = np.asarray(values, dtype=np.int64).ravel()
    non_fill = sorted({int(v) for v in arr if int(v) >= 0})
    positive = [c for c in non_fill if c >= 1]
    includes_unconnected = 0 in non_fill
    spans_multiple = len(positive) > 1 or (includes_unconnected and len(positive) >= 1)
    return {
        "reference_component_ids": json.dumps(non_fill),
        "reference_includes_unconnected_component": includes_unconnected,
        "reference_spans_multiple_components": spans_multiple,
    }


def extract_component_provenance(attrs: Mapping[str, object]) -> dict[str, object]:
    """Copy connected-component provenance attributes when present on an estimate."""
    return {key: attrs[key] for key in _COMPONENT_PROVENANCE_KEYS if key in attrs}


def contributor_inputs(
    observed_phase: xr.DataArray | None,
    expected_phase: xr.DataArray | None,
    weights: xr.DataArray | None,
    contributor_id: xr.DataArray | None,
    exclusion_reason: xr.DataArray | None,
    connected_component: xr.DataArray | None = None,
) -> tuple[xr.DataArray, ...]:
    """Check per-contributor inputs and put them on the contributor dimension.

    Returns observed phase, expected phase, weights (science precision),
    contributor IDs, caller exclusion reasons ('eligible' when missing/empty),
    and optional int32 connected_component vector (or None).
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
    _require_matching_contributor_coords("expected_phase", expected, observed)
    _require_matching_contributor_coords("weights", weight, observed)
    require_radian_units(observed, "observed_phase")
    require_radian_units(expected, "expected_phase")
    require_canonical_phase(observed.attrs, "observed_phase")
    require_canonical_phase(expected.attrs, "expected_phase")
    observed = as_science_float(observed)
    expected = as_science_float(expected)
    weight = as_science_float(weight)

    # Contributor labels: preserve observed coordinate attrs across xarray versions
    n = observed.sizes[REFERENCE_CONTRIBUTOR_DIM]
    if REFERENCE_CONTRIBUTOR_DIM in observed.coords:
        obs_coord = observed.coords[REFERENCE_CONTRIBUTOR_DIM]
        label_coord: xr.Variable | np.ndarray = xr.Variable(
            (REFERENCE_CONTRIBUTOR_DIM,),
            obs_coord.values,
            attrs=dict(obs_coord.attrs),
        )
    else:
        label_coord = np.arange(n)
    label = {REFERENCE_CONTRIBUTOR_DIM: label_coord}
    if contributor_id is None:
        identifiers = xr.DataArray(
            [str(index) for index in range(n)],
            dims=(REFERENCE_CONTRIBUTOR_DIM,),
            coords=label,
            name="reference_contributor_id",
        )
    else:
        identifiers = _aligned_contributor_vector(
            "contributor_id", contributor_id, observed
        )
        id_list = [str(v) for v in np.asarray(identifiers.values).ravel()]
        require_unique_ids(id_list, label="contributor_id")
        identifiers = xr.DataArray(
            np.asarray(id_list, dtype=str),
            dims=(REFERENCE_CONTRIBUTOR_DIM,),
            coords=label,
            name="reference_contributor_id",
        )

    if exclusion_reason is None:
        caller_reasons = xr.DataArray(
            np.full(n, "eligible", dtype="U8"),
            dims=(REFERENCE_CONTRIBUTOR_DIM,),
            coords=label,
        )
    else:
        raw_reasons = _aligned_contributor_vector(
            "exclusion_reason", exclusion_reason, observed
        )
        caller_reasons = xr.DataArray(
            _normalize_exclusion_reasons(raw_reasons),
            dims=(REFERENCE_CONTRIBUTOR_DIM,),
            coords=label,
        )
    caller_reasons = caller_reasons.rename("reference_caller_exclusion_reason")

    component_out: xr.DataArray | None = None
    if connected_component is not None:
        raw_cc = _aligned_contributor_vector(
            "connected_component", connected_component, observed
        )
        if raw_cc.dtype.kind not in "iu":
            raise TypeError("connected_component must contain integer labels")
        component_out = xr.DataArray(
            np.asarray(raw_cc.values, dtype=np.int32),
            dims=(REFERENCE_CONTRIBUTOR_DIM,),
            coords=label,
            name="reference_connected_component",
            attrs={
                "units": "1",
                "fill_value": -1,
                "definition": (
                    "modal connected-component label per contributor "
                    "(-1 fill/missing, 0 unconnected, >= 1 connected component)"
                ),
            },
        )
    return observed, expected, weight, identifiers, caller_reasons, component_out
