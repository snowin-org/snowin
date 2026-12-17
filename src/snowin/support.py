"""Explicit xarray support semantics for SnowIn operations."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence

import numpy as np
import xarray as xr

from ._precision import SCIENCE_FLOAT_DTYPE, as_science_float
from ._validation import validate_aligned_dataarrays

SUPPORT_CATEGORIES = (
    "product_valid",
    "land_valid",
    "geometry_valid",
    "connected_component_valid",
    "reference_supported",
    "pairwise_supported",
    "temporal_path_supported",
    "evaluation_supported",
    "snow_state_supported",
    "coherence_valid",
)


def _validate_binary_support_block(
    values: np.ndarray, *, support_name: str
) -> np.ndarray:
    """Validate one eager or Dask block without materializing other blocks."""
    valid = np.isnan(values) | (values == 0) | (values == 1)
    if not valid.all():
        raise ValueError(
            f"support layer {support_name!r} must contain only 0, 1, or NaN"
        )
    return values


def _validate_layer(name: str, layer: xr.DataArray) -> xr.DataArray:
    if not isinstance(layer, xr.DataArray):
        raise TypeError(f"support layer {name!r} must be an xarray.DataArray")
    if layer.ndim == 0:
        raise ValueError(f"support layer {name!r} must have spatial dimensions")
    if layer.dtype.kind not in "biuf":
        raise TypeError(
            f"support layer {name!r} must contain boolean or numeric 0/1 values"
        )
    if layer.dtype.kind == "b":
        return layer
    data = layer.data
    if hasattr(data, "map_blocks"):
        checked_data = data.map_blocks(
            _validate_binary_support_block,
            support_name=name,
            dtype=data.dtype,
        )
        checked = layer.copy(data=checked_data)
        return as_science_float(checked) if layer.dtype.kind == "f" else checked
    values = np.asarray(data.compute() if hasattr(data, "compute") else data)
    _validate_binary_support_block(values, support_name=name)
    return as_science_float(layer) if layer.dtype.kind == "f" else layer


def _support_boolean(layer: xr.DataArray) -> xr.DataArray:
    """Return supported=True while treating unknown samples as unsupported."""
    if layer.dtype.kind == "b":
        return layer
    return (np.isfinite(layer) & layer.fillna(False).astype(bool)).rename(layer.name)


def _iter_validated_layers(
    items: Iterable[tuple[str, xr.DataArray]], *, label_prefix: str
) -> Iterator[tuple[str, xr.DataArray]]:
    """Validate binary values and grid/CRS alignment across named support layers."""
    reference: xr.DataArray | None = None
    for name, raw_layer in items:
        layer = _validate_layer(name, raw_layer)
        if reference is None:
            reference = layer
        else:
            label = f"{label_prefix} {name!r}"
            validate_aligned_dataarrays(
                reference,
                layer,
                label=label,
                dims_message=f"{label} dimensions/sizes do not match the support grid",
            )
        yield name, layer


def build_support_dataset(
    layers: Mapping[str, xr.DataArray] | None = None,
    *,
    require_canonical_categories: bool = False,
    **support_layers: xr.DataArray,
) -> xr.Dataset:
    """Validate and package named support layers without combining them.

    Missing support evidence is not replaced with an all-true layer. Numeric
    layers may use NaN to represent unknown support; boolean layers represent
    known true/false support. For Dask-backed layers, binary-value validation
    stays lazy and raises when an invalid block is computed.
    """
    combined: dict[str, xr.DataArray] = {}
    if layers is not None:
        combined.update(dict(layers))
    combined.update(support_layers)
    if not combined:
        raise ValueError("at least one named support layer is required")

    for name in combined:
        if not isinstance(name, str) or not name or name == "quality_mask":
            raise ValueError(
                "support layers require non-empty names other than 'quality_mask'"
            )
        if require_canonical_categories and name not in SUPPORT_CATEGORIES:
            raise ValueError(
                f"support category {name!r} is not in SUPPORT_CATEGORIES: "
                f"{SUPPORT_CATEGORIES}"
            )

    variables = {
        name: layer.rename(name)
        for name, layer in _iter_validated_layers(
            combined.items(), label_prefix="support layer"
        )
    }
    return xr.Dataset(
        variables,
        attrs={
            "support_semantics": "named_support_layers; no universal quality mask",
            "support_categories": json.dumps(sorted(variables)),
        },
    )


def compose_support_mask(
    support: xr.Dataset,
    required: Sequence[str],
    *,
    name: str = "support_mask",
) -> xr.DataArray:
    """Combine explicitly named support variables into a mask.

    Every requested layer must be present. Unknown samples are treated as
    unsupported in the derived mask, while the original layers remain
    available for distinguishing unknown from explicitly false support.
    """
    if not isinstance(support, xr.Dataset):
        raise TypeError("support must be an xarray.Dataset")
    if isinstance(required, (str, bytes)) or not isinstance(required, Sequence):
        raise TypeError("required must be a sequence of support category names")
    required_names = tuple(dict.fromkeys(required))
    if not required_names:
        raise ValueError("required must contain at least one support category")
    missing = [category for category in required_names if category not in support]
    if missing:
        raise ValueError(f"required support layers are missing: {missing}")

    mask: xr.DataArray | None = None
    for _, layer in _iter_validated_layers(
        ((category, support[category]) for category in required_names),
        label_prefix="support category",
    ):
        supported = _support_boolean(layer)
        mask = supported if mask is None else mask & supported
    assert mask is not None
    mask = mask.copy(deep=False).rename(name)
    mask.attrs = {
        "meaning": "explicit conjunction of named support layers",
        "support_components": json.dumps(required_names),
        "unknown_policy": "unknown treated as unsupported in derived mask",
        "source_support_semantics": "named layers remain separately available",
    }
    return mask


def summarize_support(
    support: xr.Dataset,
    *,
    categories: Sequence[str] | None = None,
) -> xr.Dataset:
    """Summarize known and supported counts for named support layers.

    Scalar reductions intentionally compute their final counts, including for
    Dask-backed inputs. The original support layers remain lazy and unchanged.
    ``support_fraction`` is supported/known, while ``known_fraction`` is
    known/total; these distinguish false support from unavailable evidence.
    """
    if not isinstance(support, xr.Dataset):
        raise TypeError("support must be an xarray.Dataset")
    if categories is not None and (
        isinstance(categories, (str, bytes)) or not isinstance(categories, Sequence)
    ):
        raise TypeError("categories must be a sequence of support category names")
    selected = tuple(categories) if categories is not None else tuple(support.data_vars)
    if not selected:
        raise ValueError("support contains no categories to summarize")
    missing = [category for category in selected if category not in support]
    if missing:
        raise ValueError(f"support categories are missing: {missing}")

    total_counts: list[int] = []
    known_exprs: list[xr.DataArray] = []
    supported_exprs: list[xr.DataArray] = []
    has_dask = False
    for _, layer in _iter_validated_layers(
        ((category, support[category]) for category in selected),
        label_prefix="support category",
    ):
        total_counts.append(int(layer.size))
        known_sum = np.isfinite(layer).sum()
        supported_sum = _support_boolean(layer).sum()
        if hasattr(known_sum.data, "compute") or hasattr(supported_sum.data, "compute"):
            has_dask = True
        known_exprs.append(known_sum)
        supported_exprs.append(supported_sum)

    if has_dask:
        import dask

        computed = dask.compute(
            *[expr.data for expr in known_exprs],
            *[expr.data for expr in supported_exprs],
        )
        n_cats = len(selected)
        known_counts = [int(np.asarray(val).item()) for val in computed[:n_cats]]
        supported_counts = [int(np.asarray(val).item()) for val in computed[n_cats:]]
    else:
        known_counts = [int(np.asarray(expr.data).item()) for expr in known_exprs]
        supported_counts = [
            int(np.asarray(expr.data).item()) for expr in supported_exprs
        ]

    total = np.asarray(total_counts, dtype=np.int64)
    known = np.asarray(known_counts, dtype=np.int64)
    supported = np.asarray(supported_counts, dtype=np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Compute ratios in Float64 first so large (>2^24 pixel) rasters never
        # suffer integer rounding in Float32 before division.
        support_fraction = (
            supported.astype(np.float64) / known.astype(np.float64)
        ).astype(SCIENCE_FLOAT_DTYPE)
        known_fraction = (known.astype(np.float64) / total.astype(np.float64)).astype(
            SCIENCE_FLOAT_DTYPE
        )
    return xr.Dataset(
        {
            "total_count": xr.DataArray(total, dims=("support_category",)),
            "known_count": xr.DataArray(known, dims=("support_category",)),
            "supported_count": xr.DataArray(supported, dims=("support_category",)),
            "support_fraction": xr.DataArray(
                support_fraction, dims=("support_category",)
            ),
            "known_fraction": xr.DataArray(known_fraction, dims=("support_category",)),
        },
        coords={"support_category": list(selected)},
        attrs={
            "support_semantics": "named support summary",
            "support_fraction_definition": "supported_count / known_count",
            "known_fraction_definition": "known_count / total_count",
            "unknown_support_is_not_false": True,
        },
    )


__all__ = [
    "SUPPORT_CATEGORIES",
    "build_support_dataset",
    "compose_support_mask",
    "summarize_support",
]
