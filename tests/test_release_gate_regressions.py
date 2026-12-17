"""Regression tests for SnowIn v0.1.0 release-gate correctness fixes."""

from __future__ import annotations

import math

import numpy as np
import pytest
import xarray as xr

from snowin import accumulate_dswe, compute_leinss_dswe, reference_phase
from snowin.io import (
    add_gunw_incidence,
    compute_gunw_incidence,
    compute_local_incidence,
    normalize_gunw_pair,
    open_gunw,
)
from snowin.io.geometry import _open_dem
from snowin.phase_reference import MANUAL_OFFSET_METHOD, MEDIAN_OFFSET_METHOD


@pytest.mark.parametrize("ascending_y", [False, True])
@pytest.mark.parametrize("descending_x", [False, True])
def test_open_dem_reprojection_preserves_sloped_plane_all_orientations(
    tmp_path, ascending_y, descending_x
):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    # North-up, east-right source GeoTIFF covering x in [500000, 500090], y in [4300000, 4300090]
    src_x = np.arange(500000.0, 500100.0, 10.0)
    src_y = np.arange(4300090.0, 4299990.0, -10.0)
    xx, yy = np.meshgrid(src_x, src_y)
    # Linear plane z(x, y) = 1000 + 0.5*(x - 500000) + 2.0*(y - 4300000)
    plane = (1000.0 + 0.5 * (xx - 500000.0) + 2.0 * (yy - 4300000.0)).astype("float32")

    dem_path = tmp_path / "sloped_dem.tif"
    with rasterio.open(
        dem_path,
        "w",
        driver="GTiff",
        height=src_y.size,
        width=src_x.size,
        count=1,
        dtype="float32",
        crs="EPSG:32613",
        transform=from_origin(500000.0 - 5.0, 4300090.0 + 5.0, 10.0, 10.0),
    ) as dst:
        dst.write(plane, 1)

    # Interior target grid with every (y, x) axis orientation
    target_x = np.arange(500020.0, 500080.0, 10.0)
    target_y = np.arange(4300020.0, 4300080.0, 10.0)
    if descending_x:
        target_x = target_x[::-1]
    if not ascending_y:
        target_y = target_y[::-1]

    reprojected = _open_dem(
        dem_path,
        x=target_x,
        y=target_y,
        epsg_code=32613,
        dem_source="nisar_cop30",
    )
    tx, ty = np.meshgrid(target_x, target_y)
    expected = 1000.0 + 0.5 * (tx - 500000.0) + 2.0 * (ty - 4300000.0)
    np.testing.assert_allclose(reprojected.values, expected, rtol=1e-5, atol=1e-3)
    assert reprojected.attrs["dem_grid_alignment"] == "reprojected"

    # Also verify DataArray DEM input in ascending-y/descending-x orientation
    da_x = src_x[::-1] if descending_x else src_x
    da_y = src_y[::-1] if ascending_y else src_y
    dxx, dyy = np.meshgrid(da_x, da_y)
    da_plane = 1000.0 + 0.5 * (dxx - 500000.0) + 2.0 * (dyy - 4300000.0)
    dem_da = xr.DataArray(
        da_plane,
        dims=("y", "x"),
        coords={"y": da_y, "x": da_x},
        attrs={"units": "m", "epsg_code": 32613},
    )
    reprojected_da = _open_dem(
        dem_da,
        x=target_x,
        y=target_y,
        epsg_code=32613,
        dem_source="nisar_cop30",
    )
    np.testing.assert_allclose(reprojected_da.values, expected, rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("geometry_chunks", [None, (2, 2)])
def test_grazing_incidence_float32_rounding_masks_to_nan_and_feeds_dswe(
    geometry_chunks,
):
    pytest.importorskip("scipy")
    if geometry_chunks is not None:
        pytest.importorskip("dask.array")

    # Flat DEM with LOS nearly horizontal: dot = 1e-8 -> float64 arccos < pi/2
    # but float32(arccos(1e-8)) rounds up to 1.5707964f > math.pi / 2.0.
    dem = xr.DataArray(
        np.full((4, 4), 100.0),
        dims=("y", "x"),
        coords={"y": [30.0, 20.0, 10.0, 0.0], "x": [0.0, 10.0, 20.0, 30.0]},
        attrs={"units": "m", "epsg_code": 32613},
    )
    dot_grazing = 1e-8
    los_z = np.full((2, 4, 4), dot_grazing)
    los_x = np.full((2, 4, 4), math.sqrt(1.0 - dot_grazing**2))
    los_y = np.zeros((2, 4, 4))

    incidence = compute_local_incidence(
        dem,
        los_x,
        los_y,
        los_z,
        heights=np.array([0.0, 200.0]),
        x_radar=np.array([0.0, 10.0, 20.0, 30.0]),
        y_radar=np.array([0.0, 10.0, 20.0, 30.0]),
        geometry_chunks=geometry_chunks,
        progress=False,
    )
    values = (
        incidence.compute().values
        if hasattr(incidence.data, "compute")
        else incidence.values
    )
    assert np.isnan(values).all()

    phase = xr.DataArray(
        np.ones((4, 4), dtype=np.float32),
        dims=("y", "x"),
        coords=incidence.coords,
        attrs={
            "units": "rad",
            "phase_difference_definition": "reference_minus_secondary",
        },
    )
    dswe = compute_leinss_dswe(phase, incidence, wavelength_m=0.2384)
    dswe_vals = dswe.compute().values if hasattr(dswe.data, "compute") else dswe.values
    assert np.isnan(dswe_vals).all()


def test_vertical_correction_dataarray_reprojects_and_uses_explicit_epsg():
    pytest.importorskip("rasterio")
    pytest.importorskip("scipy")

    # DEM omits epsg_code in attrs, relies on explicit epsg_code argument
    dem = xr.DataArray(
        np.full((4, 4), 100.0),
        dims=("y", "x"),
        coords={
            "y": np.array([4300020.0, 4300030.0, 4300040.0, 4300050.0]),
            "x": np.array([500020.0, 500030.0, 500040.0, 500050.0]),
        },
        attrs={
            "units": "m",
            "vertical_datum": "EGM2008",
            "height_reference": "orthometric",
        },
    )
    # Coarser, larger vertical correction DataArray in ascending y
    corr = xr.DataArray(
        np.full((4, 4), 15.0),
        dims=("y", "x"),
        coords={
            "y": np.array([4300000.0, 4300030.0, 4300060.0, 4300090.0]),
            "x": np.array([500000.0, 500030.0, 500060.0, 500090.0]),
        },
        attrs={"units": "m", "epsg_code": 32613},
    )
    shape = (2, 4, 4)
    angle = math.radians(30.0)
    incidence = compute_local_incidence(
        dem,
        np.full(shape, math.sin(angle)),
        np.zeros(shape),
        np.full(shape, math.cos(angle)),
        heights=np.array([110.0, 120.0]),
        x_radar=np.array([500020.0, 500030.0, 500040.0, 500050.0]),
        y_radar=np.array([4300020.0, 4300030.0, 4300040.0, 4300050.0]),
        epsg_code=32613,
        vertical_correction_m=corr,
        require_vertical_datum_match=True,
        dem_source="cop30",
        progress=False,
    )
    np.testing.assert_allclose(incidence.values, angle, atol=1e-6)
    assert incidence.attrs["vertical_datum_status"] == (
        "corrected_with_supplied_geoid_undulation"
    )


def test_geographic_crs_and_all_nan_dem_are_rejected_cleanly():
    pytest.importorskip("rasterio")
    geo_dem = xr.DataArray(
        np.full((3, 3), 100.0),
        dims=("y", "x"),
        coords={"y": [40.0, 40.01, 40.02], "x": [-105.0, -104.99, -104.98]},
        attrs={"units": "m", "epsg_code": 4326},
    )
    with pytest.raises(ValueError, match="not a projected CRS"):
        compute_local_incidence(
            geo_dem,
            np.zeros((2, 3, 3)),
            np.zeros((2, 3, 3)),
            np.ones((2, 3, 3)),
            heights=np.array([0.0, 200.0]),
            x_radar=np.array([-105.0, -104.99, -104.98]),
            y_radar=np.array([40.0, 40.01, 40.02]),
            progress=False,
        )

    nan_dem = xr.DataArray(
        np.full((3, 3), np.nan),
        dims=("y", "x"),
        coords={"y": [20.0, 10.0, 0.0], "x": [0.0, 10.0, 20.0]},
        attrs={"units": "m", "epsg_code": 32613},
    )
    with pytest.raises(ValueError, match="no finite elevation"):
        compute_local_incidence(
            nan_dem,
            np.zeros((2, 3, 3)),
            np.zeros((2, 3, 3)),
            np.ones((2, 3, 3)),
            heights=np.array([0.0, 200.0]),
            x_radar=np.array([0.0, 10.0, 20.0]),
            y_radar=np.array([0.0, 10.0, 20.0]),
            progress=False,
        )


def test_accumulate_dswe_preserves_attrs_long_name_spatial_ref_and_initial_epoch():
    coords = {"y": [20.0, 10.0], "x": [100.0, 110.0]}
    sr = xr.DataArray(0, name="spatial_ref", attrs={"epsg_code": 32613})

    def _make_edge(val: float, t0: str, t1: str, *, sr_as_var: bool = False):
        da = xr.DataArray(
            np.full((2, 2), val, dtype=np.float32),
            dims=("y", "x"),
            coords=coords,
            attrs={
                "units": "metres",
                "quantity": "pairwise_dSWE",
                "long_name": "pairwise change in snow water equivalent",
                "dswe_difference_definition": "secondary_minus_reference",
                "retrieval_method": "leinss",
                "wavelength_m": 0.2384,
                "grid_mapping": "spatial_ref",
            },
        )
        if sr_as_var:
            return xr.Dataset(
                {"dswe": da, "spatial_ref": sr},
                attrs={
                    "reference_time": t0,
                    "secondary_time": t1,
                    "temporal_edge": "reference_to_secondary",
                },
            )
        return xr.Dataset(
            {"dswe": da},
            coords={"spatial_ref": sr},
            attrs={
                "reference_time": t0,
                "secondary_time": t1,
                "temporal_edge": "reference_to_secondary",
            },
        )

    e1 = _make_edge(
        0.05, "2025-01-01T00:00:00Z", "2025-01-13T00:00:00Z", sr_as_var=True
    )
    e2 = _make_edge(
        0.03, "2025-01-13T00:00:00Z", "2025-01-25T00:00:00Z", sr_as_var=True
    )

    for edges in ([e1], [e1, e2]):
        acc = accumulate_dswe(edges)
        assert acc.cumulative_dswe.attrs["long_name"] == (
            "cumulative change in snow water equivalent"
        )
        assert acc.cumulative_dswe.attrs["retrieval_method"] == "leinss"
        assert acc.cumulative_dswe.attrs["grid_mapping"] == "spatial_ref"
        assert acc.cumulative_dswe.attrs["wavelength_m"] == pytest.approx(0.2384)
        assert "spatial_ref" in acc.coords
        assert acc.coords["spatial_ref"].attrs["epsg_code"] == 32613

    acc_init = accumulate_dswe([e1, e2], include_initial_epoch=True)
    assert acc_init.sizes["time"] == 3
    np.testing.assert_allclose(acc_init.cumulative_dswe.values[0], 0.0)
    np.testing.assert_allclose(acc_init.cumulative_dswe.values[1], 0.05)
    np.testing.assert_allclose(acc_init.cumulative_dswe.values[2], 0.08)
    assert bool(acc_init.temporal_path_supported.values[0].all())

    # Mismatched CRS across edges must fail
    e2_bad_crs = _make_edge(0.03, "2025-01-13T00:00:00Z", "2025-01-25T00:00:00Z")
    e2_bad_crs = e2_bad_crs.assign_coords(
        spatial_ref=xr.DataArray(0, attrs={"epsg_code": 32612})
    )
    with pytest.raises(ValueError, match="CRS mismatch"):
        accumulate_dswe([e1, e2_bad_crs])


def test_bool_scalars_inf_phase_and_crs_mismatch_are_rejected():
    phase = xr.DataArray(
        [[1.0, 2.0]],
        dims=("y", "x"),
        coords={
            "y": [10.0],
            "x": [1.0, 2.0],
            "spatial_ref": xr.DataArray(0, attrs={"epsg_code": 32613}),
        },
        attrs={
            "units": "rad",
            "phase_difference_definition": "reference_minus_secondary",
        },
    )
    incidence = xr.DataArray(
        [[math.radians(35.0), math.radians(35.0)]],
        dims=("y", "x"),
        coords=phase.coords,
        attrs={"units": "rad", "incidence_angle_reference": "local"},
    )
    with pytest.raises(TypeError, match="not bool"):
        compute_leinss_dswe(phase, incidence, wavelength_m=True)
    with pytest.raises(TypeError, match="not bool"):
        compute_leinss_dswe(phase, incidence, wavelength_m=0.24, alpha=True)
    with pytest.raises(TypeError, match="not bool"):
        normalize_gunw_pair(
            phase,
            incidence,
            wavelength_m=True,
            reference_time="2025-01-01T00:00:00Z",
            secondary_time="2025-01-13T00:00:00Z",
            source_phase_difference_definition="reference_minus_secondary",
            spatial_ref=xr.DataArray(0, attrs={"epsg_code": 32613}),
        )

    pair = xr.Dataset(
        {"phase": phase},
        attrs={"phase_difference_definition": "reference_minus_secondary"},
    )
    for bad_offset in (True, False, "1.0", np.array([1.0, 2.0])):
        with pytest.raises(ValueError, match="finite offset_rad"):
            reference_phase(pair, method=MANUAL_OFFSET_METHOD, offset_rad=bad_offset)

    inf_phase = phase.copy(data=np.array([[np.inf, 1.0]]))
    with pytest.raises(ValueError, match="phase values must be finite"):
        compute_leinss_dswe(inf_phase, incidence, wavelength_m=0.24)

    bad_crs_inc = incidence.assign_coords(
        spatial_ref=xr.DataArray(0, attrs={"epsg_code": 32611})
    )
    with pytest.raises(ValueError, match="CRS mismatch"):
        compute_leinss_dswe(phase, bad_crs_inc, wavelength_m=0.24)


def test_multichunk_dask_median_reference_offset_succeeds():
    da = pytest.importorskip("dask.array")
    pair = xr.Dataset(
        {
            "phase": xr.DataArray(
                da.from_array(
                    np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), chunks=(1, 1)
                ),
                dims=("y", "x"),
                attrs={
                    "units": "rad",
                    "phase_difference_definition": "reference_minus_secondary",
                },
            )
        },
        attrs={"phase_difference_definition": "reference_minus_secondary"},
    )
    attrs = {"units": "rad", "phase_difference_definition": "reference_minus_secondary"}
    obs = xr.DataArray(
        da.from_array(np.array([1.0, 2.0, 100.0, 3.0], dtype=np.float32), chunks=2),
        dims=("station",),
        attrs=attrs,
    )
    exp = xr.DataArray(
        da.from_array(np.array([0.0, 1.0, 2.0, 2.0], dtype=np.float32), chunks=2),
        dims=("station",),
        attrs=attrs,
    )
    wts = xr.DataArray(
        da.from_array(np.ones(4, dtype=np.float32), chunks=2),
        dims=("station",),
        attrs={"units": "1"},
    )
    res = reference_phase(pair, obs, exp, wts, method=MEDIAN_OFFSET_METHOD)
    assert res.attrs["phase_reference_offset_rad"] == pytest.approx(1.0)
    assert hasattr(res.phase_referenced.data, "chunks")
    np.testing.assert_allclose(
        res.phase_referenced.compute().values, [[0.0, 1.0], [2.0, 3.0]]
    )


def test_chained_lazy_reference_phase_preserves_close_and_crs_wkt(tmp_path):
    h5netcdf = pytest.importorskip("h5netcdf")
    pytest.importorskip("dask.array")
    pytest.importorskip("rasterio")
    from tests.test_nisar_adapter import _synthetic_dem, _write_synthetic_gunw

    path = tmp_path / "chained_lazy.h5"
    _write_synthetic_gunw(h5netcdf, path)

    referenced = reference_phase(
        open_gunw(path, chunks="auto", progress=False),
        method=MANUAL_OFFSET_METHOD,
        offset_rad=0.5,
    )
    try:
        assert "crs_wkt" in referenced.coords["spatial_ref"].attrs
        assert hasattr(referenced.phase_referenced.data, "chunks")
        np.testing.assert_allclose(
            referenced.phase_referenced.compute().values,
            [[0.5, 1.5], [2.5, 3.5]],
        )
        # Harmonized local reference attr on Dataset
        add_gunw_incidence(
            referenced,
            path,
            dem=_synthetic_dem(),
            dem_source="nisar_cop30",
            progress=False,
        )
        assert referenced.attrs["incidence_angle_reference"] == "local"
        assert referenced.incidence_angle.attrs["incidence_angle_reference"] == "local"

        # crs_wkt-only spatial_ref works in compute_gunw_incidence
        wkt_only = referenced.copy(deep=False)
        wkt = wkt_only.coords["spatial_ref"].attrs["crs_wkt"]
        wkt_only = wkt_only.assign_coords(
            spatial_ref=xr.DataArray(0, name="spatial_ref", attrs={"crs_wkt": wkt})
        )
        inc = compute_gunw_incidence(
            path,
            wkt_only,
            incidence_source="product_ellipsoid",
            progress=False,
        )
        assert inc.shape == (2, 2)
    finally:
        referenced.close()


def test_validation_wkt_crs_and_chained_close_callback():
    from snowin._validation import (
        preserve_close_callback,
        validate_matching_spatial_ref,
    )

    a = xr.DataArray(
        [1.0],
        dims=("x",),
        coords={"spatial_ref": xr.DataArray(0, attrs={"crs_wkt": "CUSTOM_WKT_A"})},
    )
    b = xr.DataArray(
        [1.0],
        dims=("x",),
        coords={"spatial_ref": xr.DataArray(0, attrs={"crs_wkt": "CUSTOM_WKT_B"})},
    )
    with pytest.raises(ValueError, match="CRS metadata does not match"):
        validate_matching_spatial_ref(a, b, label="pair")

    closed: list[str] = []
    src = xr.Dataset({"v": ("x", [1.0])})
    dst = xr.Dataset({"v": ("x", [1.0])})
    src.set_close(lambda: closed.append("src"))
    dst.set_close(lambda: closed.append("dst"))
    preserve_close_callback(src, dst)
    # Closing dst releases dst's own handle but leaves shared src handle open
    # until src also closes. Double-closing dst is idempotent.
    dst.close()
    dst.close()
    assert closed == ["dst"]
    src.close()
    src.close()
    assert closed == ["dst", "src"]

    # Reverse close order: closing src first keeps shared handle open until dst closes.
    closed_rev: list[str] = []
    src2 = xr.Dataset({"v": ("x", [1.0])})
    dst2 = xr.Dataset({"v": ("x", [1.0])})
    src2.set_close(lambda: closed_rev.append("src"))
    dst2.set_close(lambda: closed_rev.append("dst"))
    preserve_close_callback(src2, dst2)
    src2.close()
    assert closed_rev == []
    dst2.close()
    assert closed_rev == ["dst", "src"]

    # Garbage-collecting an unclosed parent releases its reference via weakref.finalize.
    import gc

    closed_gc: list[str] = []
    child = xr.Dataset({"v": ("x", [1.0])})

    def _derive_from_temporary() -> xr.Dataset:
        temp = xr.Dataset({"v": ("x", [1.0])})
        temp.set_close(lambda: closed_gc.append("temp"))
        return preserve_close_callback(temp, child)

    _derive_from_temporary()
    gc.collect()
    assert closed_gc == []
    child.close()
    assert closed_gc == ["temp"]

    # Simulate newer xarray.Dataset.copy(deep=False) aliasing source._close onto target
    closed_alias: list[str] = []
    parent = xr.Dataset({"v": ("x", [1.0])})
    parent.set_close(lambda: closed_alias.append("shared"))
    shallow_copy = xr.Dataset({"v": ("x", [1.0])})
    shallow_copy.set_close(parent._close)
    preserve_close_callback(parent, shallow_copy)
    # Second-generation shallow copy aliasing an already-refcounted releaser
    grandchild = xr.Dataset({"v": ("x", [1.0])})
    grandchild.set_close(shallow_copy._close)
    preserve_close_callback(shallow_copy, grandchild)
    shallow_copy.close()
    assert closed_alias == []
    parent.close()
    assert closed_alias == []
    grandchild.close()
    assert closed_alias == ["shared"]
