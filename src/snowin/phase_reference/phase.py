"""Reference-phase strategies for InSAR snow workflows."""

from __future__ import annotations

import json

import numpy as np
import xarray as xr

from .._phase_contract import PHASE_DEFINITION, require_canonical_phase
from .._precision import SCIENCE_FLOAT_DTYPE, as_science_float
from .._validation import preserve_close_callback, validate_finite_scalar
from ._validate_reference import (
    REFERENCE_CONTRIBUTOR_DIM,
    contributor_inputs,
    extract_component_provenance,
    require_pair,
    require_radian_units,
    summarize_connected_components,
)

MANUAL_OFFSET_METHOD = "manual_offset"
SINGLE_STATION_METHOD = "single_station_offset"
MEAN_OFFSET_METHOD = "mean_additive_offset"
MEDIAN_OFFSET_METHOD = "median_additive_offset"
COHERENCE_WEIGHTED_METHOD = "coherence_weighted_additive_offset"
REFERENCE_METHODS = {
    MANUAL_OFFSET_METHOD,
    SINGLE_STATION_METHOD,
    MEAN_OFFSET_METHOD,
    MEDIAN_OFFSET_METHOD,
    COHERENCE_WEIGHTED_METHOD,
}

# Contributor methods: (formula recorded in metadata, role of the weights)
_CONTRIBUTOR_METHODS = {
    SINGLE_STATION_METHOD: (
        "observed_phase - expected_phase for the one eligible contributor",
        "support_only_not_aggregation",
    ),
    MEAN_OFFSET_METHOD: (
        "mean(observed_phase - expected_phase) over eligible contributors",
        "not_used_unweighted_mean",
    ),
    MEDIAN_OFFSET_METHOD: (
        "median(observed_phase - expected_phase) over eligible contributors",
        "not_used_robust_median",
    ),
    COHERENCE_WEIGHTED_METHOD: (
        "sum(weight * (observed_phase - expected_phase)) / "
        "sum(weight) over eligible contributors",
        "calibration_weight",
    ),
}

_f32 = SCIENCE_FLOAT_DTYPE.type


def _values(value: xr.DataArray) -> np.ndarray:
    """Materialize a (small) DataArray as NumPy, computing Dask if needed."""
    return np.asarray(value.values)


def aggregate_offset(residual: np.ndarray, weight: np.ndarray, method: str) -> float:
    """Combine eligible residuals (observed - expected) into one offset [rad].

    ``residual`` and ``weight`` hold only the eligible samples. Sums use Float64.
    """
    if method == SINGLE_STATION_METHOD:
        return float(np.sum(residual, dtype=np.float64))
    if method == MEAN_OFFSET_METHOD:
        return float(np.mean(residual, dtype=np.float64))
    if method == MEDIAN_OFFSET_METHOD:
        return float(np.median(residual.astype(np.float64)))
    if method == COHERENCE_WEIGHTED_METHOD:
        # Weighted mean: sum(w * r) / sum(w)
        return float(
            np.sum(weight * residual, dtype=np.float64)
            / np.sum(weight, dtype=np.float64)
        )
    raise ValueError(f"unsupported reference aggregation method: {method!r}")


def offset_estimate(
    *,
    method: str,
    offset: float,
    total_weight: float,
    eligible_count: int,
    contributor_count: int,
    status: str,
    formula: str | None = None,
    weight_role: str | None = None,
    contributor_vars: dict[str, xr.DataArray] | None = None,
    coords: dict[str, object] | None = None,
    extra_attrs: dict[str, object] | None = None,
) -> xr.Dataset:
    """Build the reference-estimate Dataset that apply_reference_offset reads."""
    attrs: dict[str, object] = {
        "reference_method": method,
        "reference_offset_units": "rad",
        "phase_difference_definition": PHASE_DEFINITION,
        "reference_status": status,
    }
    if formula is not None:
        attrs["reference_formula"] = formula
        attrs["reference_weight_role"] = weight_role
    attrs["reference_contributor_count"] = contributor_count
    attrs["reference_eligible_count"] = eligible_count
    if extra_attrs:
        attrs.update(extra_attrs)

    result = xr.Dataset(
        {
            **(contributor_vars or {}),
            "reference_offset_rad": xr.DataArray(
                _f32(offset),
                attrs={"units": "rad", "phase_difference_definition": PHASE_DEFINITION},
            ),
            "reference_total_weight": xr.DataArray(
                _f32(total_weight), attrs={"units": "1"}
            ),
            "reference_eligible_count": xr.DataArray(eligible_count),
        },
        coords=coords,
        attrs=attrs,
    )
    return result


def estimate_reference_offset(
    observed_phase: xr.DataArray | None = None,
    expected_phase: xr.DataArray | None = None,
    weights: xr.DataArray | None = None,
    *,
    contributor_id: xr.DataArray | None = None,
    exclusion_reason: xr.DataArray | None = None,
    connected_component: xr.DataArray | None = None,
    method: str = COHERENCE_WEIGHTED_METHOD,
    offset_rad: float | None = None,
) -> xr.Dataset:
    """Estimate an auditable additive phase offset from reference contributors.

    The estimator supports explicit reference policies without embedding
    station selection or SNOTEL I/O.  The Colorado-frozen/Zhou method is the
    coherence-weighted calibration algebra:

    ``C_hat = sum(w_i * (observed_i - expected_i)) / sum(w_i)``.

    ``manual_offset`` accepts an explicitly supplied ``offset_rad`` and does
    not require contributors.  ``single_station_offset`` requires exactly one
    eligible contributor.  ``mean_additive_offset`` takes the unweighted mean
    residual across eligible contributors.  ``median_additive_offset`` takes
    the robust median residual.  ``coherence_weighted_additive_offset`` uses
    contributor weights as calibration weights.  The latter is the only method
    here tied to the Colorado/Zhou scientific retrieval; the others are
    explicit aggregation or operational-input policies.

    For contributor-based methods, ``observed_phase`` and ``expected_phase``
    are radians with explicit reference-minus-secondary metadata. Manual offsets
    use that same convention. Non-finite values, non-positive weights, and
    caller-marked exclusions are retained in contributor-level metadata. If support is
    insufficient, the result has a NaN offset and an explicit unsupported
    status rather than inventing zero support.
    """
    if method not in REFERENCE_METHODS:
        raise ValueError(
            f"unsupported reference method: {method!r}; expected one of "
            f"{sorted(REFERENCE_METHODS)}"
        )
    if method == MANUAL_OFFSET_METHOD:
        try:
            validated_offset = validate_finite_scalar("offset_rad", offset_rad)
        except (TypeError, ValueError) as exc:
            raise ValueError("manual_offset requires a finite offset_rad") from exc
        return offset_estimate(
            method=method,
            offset=validated_offset,
            total_weight=np.nan,
            eligible_count=0,
            contributor_count=0,
            status="SUPPORTED_MANUAL",
            formula="caller-supplied reference_offset_rad",
            weight_role="not_used_manual",
        )

    (
        observed,
        expected,
        weight,
        identifiers,
        caller_reasons,
        component_da,
    ) = contributor_inputs(
        observed_phase,
        expected_phase,
        weights,
        contributor_id,
        exclusion_reason,
        connected_component=connected_component,
    )
    # Capture coord attrs before xr.where (xarray 2024.1 clears shared IndexVariable attrs).
    coord_attrs = (
        dict(observed.coords[REFERENCE_CONTRIBUTOR_DIM].attrs)
        if REFERENCE_CONTRIBUTOR_DIM in observed.coords
        else {}
    )

    # First failing check names the exclusion; a caller exclusion takes precedence
    input_reasons = xr.full_like(observed, "eligible", dtype="U8")
    for failed, reason in reversed(
        [
            (~np.isfinite(observed), "observed_phase_nonfinite"),
            (~np.isfinite(expected), "expected_phase_nonfinite"),
            (~np.isfinite(weight), "weight_nonfinite"),
            (weight <= 0, "weight_nonpositive"),
        ]
    ):
        input_reasons = xr.where(failed, reason, input_reasons)
    reasons = xr.where(
        caller_reasons != "eligible", caller_reasons, input_reasons
    ).rename("reference_exclusion_reason")
    eligible = (reasons == "eligible").rename("reference_eligible")

    residual = (observed - expected).rename("reference_residual")
    contribution = (
        (weight * residual).where(eligible).rename("reference_weighted_contribution")
    )

    # Aggregate the eligible samples in NumPy (contributor vectors are small)
    eligible_mask = _values(eligible)
    eligible_residual = _values(residual)[eligible_mask]
    eligible_weight = _values(weight)[eligible_mask]
    eligible_count = int(eligible_mask.sum())
    total_weight = float(np.sum(eligible_weight, dtype=np.float64))
    if method == SINGLE_STATION_METHOD and eligible_count > 1:
        offset = float("nan")
        status = "UNSUPPORTED_SINGLE_STATION_REQUIRES_ONE_ELIGIBLE_CONTRIBUTOR"
    elif eligible_count:
        offset = aggregate_offset(eligible_residual, eligible_weight, method)
        status = "SUPPORTED"
    else:
        offset = float("nan")
        status = "UNSUPPORTED_NO_ELIGIBLE_CONTRIBUTORS"

    formula, weight_role = _CONTRIBUTOR_METHODS[method]
    contributor_vars = {
        "reference_contributor_id": identifiers,
        "reference_observed_phase": observed.rename("reference_observed_phase"),
        "reference_expected_phase": expected.rename("reference_expected_phase"),
        "reference_weight": weight.rename("reference_weight"),
        "reference_residual": residual,
        "reference_weighted_contribution": contribution,
        "reference_eligible": eligible,
        "reference_exclusion_reason": reasons,
        "reference_caller_exclusion_reason": caller_reasons,
    }
    component_attrs: dict[str, object] | None = None
    if component_da is not None:
        contributor_vars["reference_connected_component"] = component_da
        eligible_cc = _values(component_da)[eligible_mask]
        component_attrs = summarize_connected_components(eligible_cc)
    result = offset_estimate(
        method=method,
        offset=offset,
        total_weight=total_weight,
        eligible_count=eligible_count,
        contributor_count=int(observed.sizes[REFERENCE_CONTRIBUTOR_DIM]),
        status=status,
        formula=formula,
        weight_role=weight_role,
        contributor_vars=contributor_vars,
        coords={
            REFERENCE_CONTRIBUTOR_DIM: observed.coords.get(
                REFERENCE_CONTRIBUTOR_DIM,
                np.arange(observed.sizes[REFERENCE_CONTRIBUTOR_DIM]),
            )
        },
        extra_attrs=component_attrs,
    )
    if coord_attrs:
        result[REFERENCE_CONTRIBUTOR_DIM].attrs = coord_attrs
    for name in (
        "reference_observed_phase",
        "reference_expected_phase",
        "reference_residual",
        "reference_weighted_contribution",
    ):
        result[name].attrs["units"] = "rad"
    result["reference_weight"].attrs["units"] = "1"
    return result


def apply_reference_offset(
    pair: xr.Dataset,
    estimate: xr.Dataset,
    *,
    phase_variable: str = "phase",
    output_variable: str = "phase_referenced",
) -> xr.Dataset:
    """Apply an estimated reference offset to ``pair[phase_variable]``.

    The phase, contributors, and offset must use reference-minus-secondary.
    Subtraction preserves dSWE = SWE_secondary - SWE_reference.
    """
    phase = require_pair(pair, phase_variable)
    require_radian_units(phase, f"pair {phase_variable}")
    require_canonical_phase(pair.attrs, "pair")
    require_canonical_phase(phase.attrs, f"pair {phase_variable}")
    if not isinstance(estimate, xr.Dataset):
        raise TypeError("estimate must be an xarray.Dataset")
    missing = {"reference_offset_rad", "reference_eligible_count"}.difference(
        estimate.variables
    )
    if missing:
        raise ValueError(f"reference estimate is missing {sorted(missing)}")
    require_canonical_phase(estimate.attrs, "reference estimate")
    require_canonical_phase(estimate["reference_offset_rad"].attrs, "reference offset")
    require_radian_units(estimate["reference_offset_rad"], "reference offset")

    phase = as_science_float(phase)
    offset = float(_values(as_science_float(estimate["reference_offset_rad"])).item())
    eligible_count = int(_values(estimate["reference_eligible_count"]).item())
    method = estimate.attrs.get("reference_method", "unknown")
    status = estimate.attrs.get("reference_status", "UNKNOWN")
    supported = np.isfinite(offset) and (
        eligible_count > 0 or status == "SUPPORTED_MANUAL"
    )
    referenced = (
        phase - _f32(offset) if supported else xr.full_like(phase, np.nan)
    ).rename(output_variable)
    referenced.attrs = {
        **phase.attrs,
        "units": "rad",
        "source_phase_variable": phase_variable,
        "phase_reference_method": method,
        "reference_offset_rad": offset,
        "reference_status": status,
    }

    result = pair.copy(deep=False)
    for name, variable in result.data_vars.items():
        if name != "spatial_ref" and variable.dtype.kind == "f":
            result[name] = as_science_float(variable)
    result[phase_variable] = phase
    result[output_variable] = referenced
    result["reference_estimate_supported"] = xr.DataArray(
        bool(supported),
        attrs={
            "scope": "global_reference_estimate",
            "meaning": "reference offset is supported for this pair",
        },
    )
    details = {
        "method": method,
        "status": status,
        "offset_rad": offset,
        "eligible_count": eligible_count,
    }
    component_provenance = extract_component_provenance(estimate.attrs)
    result.attrs = {
        **pair.attrs,
        "phase_reference_method": method,
        "phase_reference_status": status,
        "phase_reference_offset_rad": offset,
        "phase_reference_offset_units": "rad",
        "phase_reference_eligible_count": eligible_count,
        "phase_reference_contributor_count": estimate.attrs.get(
            "reference_contributor_count", 0
        ),
        "phase_reference_estimate_details": json.dumps(details, sort_keys=True),
        "reference_source_phase_variable": phase_variable,
        **component_provenance,
    }
    # Carry the estimate's audit variables onto the pair
    for name, variable in estimate.data_vars.items():
        if name.startswith("reference_"):
            result[name] = (
                as_science_float(variable) if variable.dtype.kind == "f" else variable
            )
    return preserve_close_callback(pair, result)


def reference_phase(
    pair: xr.Dataset,
    observed_phase: xr.DataArray | None = None,
    expected_phase: xr.DataArray | None = None,
    weights: xr.DataArray | None = None,
    *,
    contributor_id: xr.DataArray | None = None,
    exclusion_reason: xr.DataArray | None = None,
    connected_component: xr.DataArray | None = None,
    method: str = COHERENCE_WEIGHTED_METHOD,
    offset_rad: float | None = None,
    phase_variable: str = "phase",
    output_variable: str = "phase_referenced",
) -> xr.Dataset:
    """Estimate and apply an explicit xarray-native phase reference.

    For contributor methods, the caller supplies reference observations,
    expected phase, and support weights.  ``method='manual_offset'`` instead
    accepts ``offset_rad`` directly.  Pass ``phase_variable`` /
    ``output_variable`` to compose cleanly after
    :func:`snowin.apply_phase_corrections` or alongside
    :func:`snowin.phase_reference.apply_reference_ramp`.
    """
    estimate = estimate_reference_offset(
        observed_phase,
        expected_phase,
        weights,
        contributor_id=contributor_id,
        exclusion_reason=exclusion_reason,
        connected_component=connected_component,
        method=method,
        offset_rad=offset_rad,
    )
    return apply_reference_offset(
        pair,
        estimate,
        phase_variable=phase_variable,
        output_variable=output_variable,
    )


__all__ = [
    "COHERENCE_WEIGHTED_METHOD",
    "MANUAL_OFFSET_METHOD",
    "MEAN_OFFSET_METHOD",
    "MEDIAN_OFFSET_METHOD",
    "REFERENCE_CONTRIBUTOR_DIM",
    "REFERENCE_METHODS",
    "SINGLE_STATION_METHOD",
    "apply_reference_offset",
    "estimate_reference_offset",
    "reference_phase",
]
