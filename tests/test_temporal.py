"""Temporal-edge and accumulation invariants."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from snowin import accumulate_dswe

COORDS = {"y": [100.0, 80.0], "x": [10.0, 20.0]}


def _edge(
    values: list[list[float]],
    reference_time: str,
    secondary_time: str,
    *,
    support: list[list[bool]] | None = None,
    coords: dict[str, list[float]] | None = None,
) -> xr.Dataset:
    dswe = xr.DataArray(
        values,
        dims=("y", "x"),
        coords=coords or COORDS,
        name="dswe",
        attrs={
            "units": "m",
            "quantity": "pairwise_dSWE",
            "dswe_difference_definition": "secondary_minus_reference",
        },
    )
    variables = {"dswe": dswe}
    if support is not None:
        variables["pairwise_supported"] = xr.DataArray(
            support,
            dims=("y", "x"),
            coords=coords or COORDS,
        )
    return xr.Dataset(
        variables,
        attrs={
            "reference_time": reference_time,
            "secondary_time": secondary_time,
            "temporal_edge": "reference_to_secondary",
        },
    )


def test_accumulation_preserves_path_support_and_coordinates():
    edges = [
        _edge(
            [[1.0, np.nan], [2.0, 3.0]],
            "2025-01-01T00:00:00Z",
            "2025-01-13T00:00:00Z",
        ),
        _edge(
            [[4.0, 5.0], [6.0, 7.0]],
            "2025-01-13T00:00:00Z",
            "2025-01-25T00:00:00Z",
        ),
    ]
    result = accumulate_dswe(edges)

    assert result.cumulative_dswe.dims == ("time", "y", "x")
    np.testing.assert_array_equal(result.cumulative_dswe.coords["y"], COORDS["y"])
    np.testing.assert_array_equal(result.cumulative_dswe.coords["x"], COORDS["x"])
    np.testing.assert_allclose(
        result.cumulative_dswe.values,
        [
            [[1.0, np.nan], [2.0, 3.0]],
            [[5.0, np.nan], [8.0, 10.0]],
        ],
        equal_nan=True,
    )
    np.testing.assert_array_equal(
        result.temporal_path_supported.values,
        [
            [[True, False], [True, True]],
            [[True, False], [True, True]],
        ],
    )
    assert result.attrs["temporal_edge_count"] == 2
    assert result.cumulative_dswe.attrs["units"] == "m"
    assert result.cumulative_dswe.attrs["quantity"] == "cumulative_dSWE"
    assert result.attrs["missing_support_policy"].startswith("propagate_missing")


def test_explicit_pairwise_support_is_not_replaced_by_zero():
    result = accumulate_dswe(
        [
            _edge(
                [[1.0, 2.0], [3.0, 4.0]],
                "2025-01-01T00:00:00Z",
                "2025-01-13T00:00:00Z",
                support=[[True, False], [True, True]],
            )
        ]
    )
    np.testing.assert_allclose(
        result.cumulative_dswe.values,
        [[[1.0, np.nan], [3.0, 4.0]]],
        equal_nan=True,
    )
    assert not bool(result.temporal_path_supported.values[0, 0, 1])


def test_non_chronological_edge_fails():
    with pytest.raises(ValueError, match="not chronological"):
        accumulate_dswe(
            [
                _edge(
                    [[1.0, 1.0], [1.0, 1.0]],
                    "2025-01-13T00:00:00Z",
                    "2025-01-01T00:00:00Z",
                )
            ]
        )


def test_non_contiguous_path_fails():
    first = _edge(
        [[1.0, 1.0], [1.0, 1.0]],
        "2025-01-01T00:00:00Z",
        "2025-01-13T00:00:00Z",
    )
    second = _edge(
        [[1.0, 1.0], [1.0, 1.0]],
        "2025-01-25T00:00:00Z",
        "2025-02-06T00:00:00Z",
    )
    with pytest.raises(ValueError, match="does not continue"):
        accumulate_dswe([first, second])


def test_contiguous_edges_match_across_explicit_timezone_offsets():
    first = _edge(
        [[1.0, 1.0], [1.0, 1.0]],
        "2025-01-01T05:00:00+05:00",
        "2025-01-13T00:00:00Z",
    )
    second = _edge(
        [[2.0, 2.0], [2.0, 2.0]],
        "2025-01-12T19:00:00-05:00",
        "2025-01-25T00:00:00Z",
    )

    result = accumulate_dswe([first, second])

    np.testing.assert_allclose(
        result.cumulative_dswe.values,
        [[[1.0, 1.0], [1.0, 1.0]], [[3.0, 3.0], [3.0, 3.0]]],
    )


def test_reverse_order_does_not_get_silently_sorted():
    first = _edge(
        [[1.0, 1.0], [1.0, 1.0]],
        "2025-01-13T00:00:00Z",
        "2025-01-25T00:00:00Z",
    )
    second = _edge(
        [[1.0, 1.0], [1.0, 1.0]],
        "2025-01-01T00:00:00Z",
        "2025-01-13T00:00:00Z",
    )
    with pytest.raises(ValueError, match="does not continue"):
        accumulate_dswe([first, second])


def test_incompatible_edge_grid_fails():
    first = _edge(
        [[1.0, 1.0], [1.0, 1.0]],
        "2025-01-01T00:00:00Z",
        "2025-01-13T00:00:00Z",
    )
    second = _edge(
        [[1.0, 1.0], [1.0, 1.0]],
        "2025-01-13T00:00:00Z",
        "2025-01-25T00:00:00Z",
        coords={"y": [100.0, 70.0], "x": [10.0, 20.0]},
    )
    with pytest.raises(ValueError, match="coordinates differ"):
        accumulate_dswe([first, second])


def test_edges_require_direction_and_initial_time():
    edge = _edge(
        [[1.0, 1.0], [1.0, 1.0]],
        "2025-01-01T00:00:00Z",
        "2025-01-13T00:00:00Z",
    )
    edge.attrs.pop("temporal_edge")
    with pytest.raises(ValueError, match="temporal_edge"):
        accumulate_dswe([edge])

    edge.attrs["temporal_edge"] = "reference_to_secondary"
    with pytest.raises(ValueError, match="initial_time"):
        accumulate_dswe([edge], initial_time="2025-01-02T00:00:00Z")


def test_accumulation_rejects_invalid_units_and_phase_definition():
    edge = _edge(
        [[1.0, 1.0], [1.0, 1.0]],
        "2025-01-01T00:00:00Z",
        "2025-01-13T00:00:00Z",
    )
    edge.dswe.attrs["units"] = "cm"
    with pytest.raises(ValueError, match="units in metres"):
        accumulate_dswe([edge])

    edge.dswe.attrs["units"] = "m"
    edge.dswe.attrs["phase_difference_definition"] = "secondary_minus_reference"
    with pytest.raises(ValueError, match="SnowIn convention"):
        accumulate_dswe([edge])


def test_dask_backed_accumulation_is_lazy_and_equivalent():
    pytest.importorskip("dask.array")
    edges = [
        _edge(
            [[1.0, 2.0], [3.0, 4.0]],
            "2025-01-01T00:00:00Z",
            "2025-01-13T00:00:00Z",
        ),
        _edge(
            [[5.0, 6.0], [7.0, 8.0]],
            "2025-01-13T00:00:00Z",
            "2025-01-25T00:00:00Z",
        ),
    ]
    for edge in edges:
        edge["dswe"] = edge.dswe.chunk({"y": 1, "x": 1})
    result = accumulate_dswe(edges)
    assert hasattr(result.cumulative_dswe.data, "chunks")
    np.testing.assert_allclose(
        result.cumulative_dswe.compute().values,
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[6.0, 8.0], [10.0, 12.0]],
        ],
    )


@pytest.mark.parametrize("edges", [[], "not-an-edge-sequence"])
def test_accumulation_rejects_empty_or_nonsequence_edges(edges):
    error = TypeError if isinstance(edges, str) else ValueError
    with pytest.raises(error):
        accumulate_dswe(edges)


@pytest.mark.parametrize(
    "timestamp, message",
    [
        (None, "is missing"),
        ("2025-01-01T00:00:00", "explicit UTC offset"),
        ("not-a-time", "is invalid"),
    ],
)
def test_accumulation_requires_explicit_valid_utc_timestamps(timestamp, message):
    edge = _edge(
        [[1.0, 1.0], [1.0, 1.0]], "2025-01-01T00:00:00Z", "2025-01-13T00:00:00Z"
    )
    edge.attrs["reference_time"] = timestamp

    with pytest.raises(ValueError, match=message):
        accumulate_dswe([edge])


def test_accumulation_rejects_missing_different_or_malformed_d_swe_layers():
    edge = _edge(
        [[1.0, 1.0], [1.0, 1.0]],
        "2025-01-01T00:00:00Z",
        "2025-01-13T00:00:00Z",
    )
    with pytest.raises(ValueError, match="missing 'missing'"):
        accumulate_dswe([edge], dswe_variable="missing")

    edge["pairwise_supported"] = xr.DataArray(
        np.ones((2, 2), dtype=np.uint8), dims=("y", "x"), coords=COORDS
    )
    with pytest.raises(TypeError, match="boolean values"):
        accumulate_dswe([edge])

    edge = _edge(
        [[1.0, 1.0], [1.0, 1.0]],
        "2025-01-01T00:00:00Z",
        "2025-01-13T00:00:00Z",
    )
    edge["dswe"] = xr.DataArray(1.0, attrs={"units": "m"})
    with pytest.raises(ValueError, match="at least one spatial dimension"):
        accumulate_dswe([edge])


@pytest.mark.parametrize("schema_location", [None, "dataset", "variable"])
@pytest.mark.parametrize("lazy", [False, True])
def test_accumulation_requires_definition_on_dswe_variable(schema_location, lazy):
    edge = _edge(
        [[0.04, -0.01], [0.0, np.nan]],
        "2025-01-01T00:00:00Z",
        "2025-01-13T00:00:00Z",
    )
    if schema_location == "dataset":
        edge.attrs["snowin_schema_version"] = "0.2"
    elif schema_location == "variable":
        edge.dswe.attrs["snowin_schema_version"] = "0.2"
    # Dataset metadata must not silently stand in for the variable's definition.
    edge.attrs["dswe_difference_definition"] = "secondary_minus_reference"
    edge.dswe.attrs.pop("dswe_difference_definition")
    edge = edge.rename({"dswe": "snow_change"})
    if lazy:
        pytest.importorskip("dask.array")
        edge = edge.chunk({"y": 1, "x": 1})
    with pytest.raises(
        ValueError, match="snow_change dswe_difference_definition is missing"
    ):
        accumulate_dswe([edge], dswe_variable="snow_change")


@pytest.mark.parametrize(
    "definition", [None, "", "unknown", "reference_minus_secondary"]
)
def test_accumulation_rejects_invalid_dswe_definition(definition):
    edge = _edge(
        [[0.04, -0.01], [0.0, np.nan]],
        "2025-01-01T00:00:00Z",
        "2025-01-13T00:00:00Z",
    )
    edge.attrs["snowin_schema_version"] = "0.2"
    edge.dswe.attrs["dswe_difference_definition"] = definition
    with pytest.raises(ValueError, match="dswe_difference_definition"):
        accumulate_dswe([edge])


def test_explicit_schema_02_definition_preserves_signed_accumulation():
    first = _edge(
        [[0.04, -0.01], [0.0, np.nan]],
        "2025-01-01T00:00:00Z",
        "2025-01-13T00:00:00Z",
    )
    second = _edge(
        [[-0.01, 0.02], [0.0, 1.0]],
        "2025-01-13T00:00:00Z",
        "2025-01-25T00:00:00Z",
    )
    for edge in (first, second):
        edge.attrs["snowin_schema_version"] = "0.2"
    result = accumulate_dswe([first, second])
    assert result.cumulative_dswe.dtype == np.float32
    # Independent two-edge prefix sums: Float32 input rounding and addition.
    np.testing.assert_allclose(
        result.cumulative_dswe,
        [[[0.04, -0.01], [0.0, np.nan]], [[0.03, 0.01], [0.0, np.nan]]],
        rtol=2e-7,
        atol=2e-9,
        equal_nan=True,
    )
    assert (
        result.cumulative_dswe.attrs["dswe_difference_definition"]
        == "secondary_minus_reference"
    )
    assert result.attrs["dswe_difference_definition"] == "secondary_minus_reference"


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf])
@pytest.mark.parametrize("lazy", [False, True])
def test_accumulation_rejects_non_finite_dswe(bad_value, lazy):
    edge = _edge(
        [[0.05, bad_value], [0.01, np.nan]],
        "2025-01-01T00:00:00Z",
        "2025-01-13T00:00:00Z",
    )
    if lazy:
        pytest.importorskip("dask.array")
        edge["dswe"] = edge.dswe.chunk({"y": 1, "x": 1})
        result = accumulate_dswe([edge])
        assert result.cumulative_dswe.chunks is not None
        with pytest.raises(ValueError, match="dswe values must be finite or NaN"):
            result.cumulative_dswe.compute()
    else:
        with pytest.raises(ValueError, match="dswe values must be finite or NaN"):
            accumulate_dswe([edge])


@pytest.mark.parametrize("lazy", [False, True])
def test_include_initial_epoch_masks_unsupported_edge0_pixels(lazy):
    first = _edge(
        [[0.05, np.nan], [0.02, 0.04]],
        "2025-01-01T00:00:00Z",
        "2025-01-13T00:00:00Z",
        support=[[True, True], [False, True]],
    )
    second = _edge(
        [[0.03, 0.01], [0.01, np.nan]],
        "2025-01-13T00:00:00Z",
        "2025-01-25T00:00:00Z",
        support=[[True, True], [True, True]],
    )
    if lazy:
        pytest.importorskip("dask.array")
        first = first.chunk({"y": 1, "x": 1})
        second = second.chunk({"y": 1, "x": 1})

    result = accumulate_dswe([first, second], include_initial_epoch=True)
    if lazy:
        assert result.cumulative_dswe.chunks is not None
        assert result.temporal_path_supported.chunks is not None
        result = result.compute()

    # Pixel (0, 0): supported on edge 0 & 1 -> [0.0, 0.05, 0.08]
    # Pixel (0, 1): NaN on edge 0 -> [NaN, NaN, NaN] (never 0.0 / True at t0)
    # Pixel (1, 0): pairwise_supported=False on edge 0 -> [NaN, NaN, NaN]
    # Pixel (1, 1): supported on edge 0, NaN on edge 1 -> [0.0, 0.04, NaN]
    np.testing.assert_allclose(
        result.cumulative_dswe.values,
        [
            [[0.0, np.nan], [np.nan, 0.0]],
            [[0.05, np.nan], [np.nan, 0.04]],
            [[0.08, np.nan], [np.nan, np.nan]],
        ],
        rtol=2e-6,
        equal_nan=True,
    )
    np.testing.assert_array_equal(
        result.temporal_path_supported.values,
        [
            [[True, False], [False, True]],
            [[True, False], [False, True]],
            [[True, False], [False, False]],
        ],
    )


def test_accumulation_drops_single_edge_attrs_from_cumulative_output():
    first = _edge(
        [[0.05, 0.01], [0.02, 0.03]],
        "2025-01-01T00:00:00Z",
        "2025-01-13T00:00:00Z",
    )
    second = _edge(
        [[0.02, 0.01], [0.01, 0.02]],
        "2025-01-13T00:00:00Z",
        "2025-01-25T00:00:00Z",
    )
    single_edge_attrs = {
        "reference_time": "2025-01-01T00:00:00Z",
        "secondary_time": "2025-01-13T00:00:00Z",
        "source_granule_id": "NISAR_L2_PR_GUNW_EDGE0",
        "phase_reference_offset_rad": 0.42,
        "reference_offset_rad": 0.42,
        "phase_reference_method": "coherence_weighted_additive_offset",
        "reference_status": "SUPPORTED",
        "source_phase_variable": "phase_corrected",
        "correction_layers_applied": True,
        "correction_layers": '["ionosphere"]',
        "correction_operations": '{"ionosphere": "subtract"}',
        "correction_history": "[]",
        "ramp_terms": '["constant", "x", "y"]',
    }
    first.dswe.attrs.update(
        {
            **single_edge_attrs,
            "retrieval_method": "leinss",
            "wavelength_m": 0.2384,
            "grid_mapping": "spatial_ref",
        }
    )

    result = accumulate_dswe([first, second])
    for key in single_edge_attrs:
        assert key not in result.cumulative_dswe.attrs
    assert result.cumulative_dswe.attrs["retrieval_method"] == "leinss"
    assert result.cumulative_dswe.attrs["wavelength_m"] == pytest.approx(0.2384)
    assert result.cumulative_dswe.attrs["grid_mapping"] == "spatial_ref"
