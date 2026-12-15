"""Geometry invariants and optional real-product regression coverage."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from snowin.io._nisar_hdf5 import _read_radar_los
from snowin.io.geometry import (
    _open_dem,
    compute_local_incidence,
)


def _constant_los(angle_rad: float, shape: tuple[int, int, int]):
    height, y, x = shape
    return (
        np.full(shape, np.sin(angle_rad)),
        np.zeros((height, y, x)),
        np.full(shape, np.cos(angle_rad)),
    )


def _dem(values: np.ndarray, *, x=None, y=None, attrs=None) -> xr.DataArray:
    y = np.arange(values.shape[0], dtype=float) if y is None else y
    x = np.arange(values.shape[1], dtype=float) if x is None else x
    return xr.DataArray(
        values,
        dims=("y", "x"),
        coords={"y": y, "x": x},
        attrs={"units": "m", "epsg_code": 32613, **(attrs or {})},
    )


def test_flat_dem_returns_known_incidence_angle():
    incidence = compute_local_incidence(
        _dem(np.full((3, 3), 100.0)),
        *_constant_los(np.deg2rad(30.0), (2, 3, 3)),
        heights=np.array([0.0, 200.0]),
        x_radar=np.array([0.0, 1.0, 2.0]),
        y_radar=np.array([0.0, 1.0, 2.0]),
    )
    np.testing.assert_allclose(incidence, np.deg2rad(30.0), atol=1e-6)
    assert incidence.attrs["units"] == "rad"
    assert incidence.attrs["incidence_angle_reference"] == "local"


def test_default_dem_source_is_nisar_cop30():
    incidence = compute_local_incidence(
        _dem(np.full((3, 3), 100.0)),
        *_constant_los(np.deg2rad(30.0), (2, 3, 3)),
        heights=np.array([0.0, 200.0]),
        x_radar=np.array([0.0, 1.0, 2.0]),
        y_radar=np.array([0.0, 1.0, 2.0]),
        require_vertical_datum_match=True,
        progress=False,
    )
    assert incidence.attrs["dem_source"] == "nisar_cop30"
    assert incidence.attrs["dem_vertical_datum"] == "WGS84 ellipsoid"
    assert incidence.attrs["dem_height_reference"] == "ellipsoidal"
    assert incidence.attrs["vertical_datum_status"] == "matched"


@pytest.mark.parametrize("dem_source", ["nisar_cop30", "tandem30"])
def test_ellipsoidal_dem_rejects_vertical_correction_to_prevent_double_geoid(
    dem_source,
):
    dem = _dem(np.full((3, 3), 100.0))
    correction = xr.DataArray(
        np.full((3, 3), 15.0),
        dims=("y", "x"),
        coords=dem.coords,
        attrs={"units": "m"},
    )
    with pytest.raises(ValueError, match="already declared WGS84 ellipsoidal"):
        compute_local_incidence(
            dem,
            *_constant_los(np.deg2rad(30.0), (2, 3, 3)),
            heights=np.array([0.0, 200.0]),
            x_radar=np.array([0.0, 1.0, 2.0]),
            y_radar=np.array([0.0, 1.0, 2.0]),
            vertical_correction_m=correction,
            dem_source=dem_source,
            progress=False,
        )


def test_open_dem_rejects_conflicting_compound_vertical_crs(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.crs import CRS
    from rasterio.transform import from_origin

    egm2008_path = tmp_path / "cop30_egm2008.tif"
    with rasterio.open(
        egm2008_path,
        "w",
        driver="GTiff",
        height=3,
        width=3,
        count=1,
        dtype="float32",
        crs=CRS.from_string("EPSG:32613+3855"),
        transform=from_origin(-0.5, 2.5, 1.0, 1.0),
    ) as dst:
        dst.write(np.full((3, 3), 2500.0, dtype="float32"), 1)

    with pytest.raises(ValueError, match="non-ellipsoidal vertical datum"):
        _open_dem(
            egm2008_path,
            x=np.arange(3.0),
            y=np.array([2.0, 1.0, 0.0]),
            epsg_code=32613,
            dem_source="nisar_cop30",
        )

    # Matching orthometric declaration succeeds; conflicting orthometric datum fails.
    matched = _open_dem(
        egm2008_path,
        x=np.arange(3.0),
        y=np.array([2.0, 1.0, 0.0]),
        epsg_code=32613,
        dem_source="cop30",
    )
    np.testing.assert_allclose(matched.values, 2500.0, rtol=0.0, atol=1e-6)
    with pytest.raises(ValueError, match="conflicts with dem_source"):
        _open_dem(
            egm2008_path,
            x=np.arange(3.0),
            y=np.array([2.0, 1.0, 0.0]),
            epsg_code=32613,
            dem_source="srtm30",
        )

    # Other orthometric datums (e.g. CGVD2013) and 3-D ellipsoidal CRSs (EPSG:4979)
    # must also be rejected when they contradict dem_source.
    cgvd_path = tmp_path / "cgvd2013.tif"
    with rasterio.open(
        cgvd_path,
        "w",
        driver="GTiff",
        height=3,
        width=3,
        count=1,
        dtype="float32",
        crs=CRS.from_string("EPSG:32613+6647"),
        transform=from_origin(-0.5, 2.5, 1.0, 1.0),
    ) as dst:
        dst.write(np.full((3, 3), 2500.0, dtype="float32"), 1)
    with pytest.raises(ValueError, match="conflicts with dem_source"):
        _open_dem(
            cgvd_path,
            x=np.arange(3.0),
            y=np.array([2.0, 1.0, 0.0]),
            epsg_code=32613,
            dem_source="cop30",
        )

    ellip_3d_path = tmp_path / "wgs84_3d.tif"
    with rasterio.open(
        ellip_3d_path,
        "w",
        driver="GTiff",
        height=3,
        width=3,
        count=1,
        dtype="float32",
        crs=CRS.from_string("EPSG:4979"),
        transform=from_origin(-105.001, 40.003, 0.001, 0.001),
    ) as dst:
        dst.write(np.full((3, 3), 2500.0, dtype="float32"), 1)
    with pytest.raises(ValueError, match="3-D ellipsoidal heights"):
        _open_dem(
            ellip_3d_path,
            x=np.arange(3.0),
            y=np.array([2.0, 1.0, 0.0]),
            epsg_code=32613,
            dem_source="cop30",
        )


def test_vertical_correction_raster_works_with_dem_carrying_spatial_ref(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    geoid_path = tmp_path / "geoid.tif"
    with rasterio.open(
        geoid_path,
        "w",
        driver="GTiff",
        height=3,
        width=3,
        count=1,
        dtype="float32",
        crs="EPSG:32613",
        transform=from_origin(-0.5, 2.5, 1.0, 1.0),
    ) as dst:
        dst.write(np.full((3, 3), 10.0, dtype="float32"), 1)

    dem = _dem(
        np.full((3, 3), 100.0),
        attrs={"vertical_datum": "EGM2008", "height_reference": "orthometric"},
    ).assign_coords(spatial_ref=xr.DataArray(0, attrs={"epsg_code": 32613}))
    incidence = compute_local_incidence(
        dem,
        *_constant_los(np.deg2rad(30.0), (2, 3, 3)),
        heights=np.array([105.0, 115.0]),
        x_radar=np.array([0.0, 1.0, 2.0]),
        y_radar=np.array([0.0, 1.0, 2.0]),
        vertical_correction_m=geoid_path,
        require_vertical_datum_match=True,
        dem_source="cop30",
        progress=False,
    )
    np.testing.assert_allclose(incidence, np.deg2rad(30.0), atol=1e-6)

    dem_bad_sr = _dem(np.full((3, 3), 100.0)).assign_coords(
        spatial_ref=xr.DataArray(0, attrs={"epsg_code": 32611})
    )
    dem_bad_sr.attrs.pop("epsg_code")
    with pytest.raises(ValueError, match="conflicts with the target epsg_code"):
        compute_local_incidence(
            dem_bad_sr,
            *_constant_los(np.deg2rad(30.0), (2, 3, 3)),
            heights=np.array([0.0, 200.0]),
            x_radar=np.array([0.0, 1.0, 2.0]),
            y_radar=np.array([0.0, 1.0, 2.0]),
            epsg_code=32613,
            progress=False,
        )


def test_open_dem_masks_internal_raster_mask_int16_nodata_and_sparse_void_edges(
    tmp_path,
):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    # 1. Internal GDAL mask band without a nodata tag must become NaN.
    masked_path = tmp_path / "masked_dem.tif"
    arr = np.full((4, 4), 100.0, dtype="float32")
    arr[0, 0] = -9999.0
    with rasterio.open(
        masked_path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype="float32",
        crs="EPSG:32613",
        transform=from_origin(-0.5, 3.5, 1.0, 1.0),
    ) as dst:
        dst.write(arr, 1)
        band_mask = np.full((4, 4), 255, dtype="uint8")
        band_mask[0, 0] = 0
        dst.write_mask(band_mask)
    reproj_masked = _open_dem(
        masked_path,
        x=np.arange(4.0),
        y=np.array([3.0, 2.0, 1.0, 0.0]),
        epsg_code=32613,
    )
    assert np.isnan(reproj_masked.values[0, 0])
    np.testing.assert_allclose(reproj_masked.values[1:, 1:], 100.0, atol=1e-6)

    # 2. int16 raster (e.g., SRTM) with integer nodata masks cleanly to NaN.
    int16_path = tmp_path / "srtm_int16.tif"
    int_arr = np.full((3, 3), 1200, dtype="int16")
    int_arr[0, 0] = -32768
    with rasterio.open(
        int16_path,
        "w",
        driver="GTiff",
        height=3,
        width=3,
        count=1,
        dtype="int16",
        crs="EPSG:32613",
        transform=from_origin(-0.5, 2.5, 1.0, 1.0),
        nodata=-32768,
    ) as dst:
        dst.write(int_arr, 1)
    reproj_int = _open_dem(
        int16_path,
        x=np.arange(3.0),
        y=np.array([2.0, 1.0, 0.0]),
        epsg_code=32613,
        dem_source="srtm30",
    )
    assert np.isnan(reproj_int.values[0, 0])
    np.testing.assert_allclose(reproj_int.values[1:, 1:], 1200.0, atol=1e-6)

    # 3. Void-edge bilinear weight < 0.5 masks to NaN instead of extrapolating.
    void_path = tmp_path / "void_edge.tif"
    void_arr = np.full((4, 4), np.nan, dtype="float32")
    void_arr[0, 0] = 100.0
    void_arr[0, 1] = 100.0
    void_arr[1, 0] = 100.0
    void_arr[1, 1] = 100.0
    with rasterio.open(
        void_path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype="float32",
        crs="EPSG:32613",
        transform=from_origin(-0.5, 3.5, 1.0, 1.0),
        nodata=np.nan,
    ) as dst:
        dst.write(void_arr, 1)
    # x=0.5, y=2.5 sits in the 2x2 valid block (weight=1.0);
    # x=1.9, y=1.1 is 0.9 cells past the void boundary (weight=0.01 < 0.5).
    reproj_void = _open_dem(
        void_path,
        x=np.array([0.5, 1.9]),
        y=np.array([2.5, 1.1]),
        epsg_code=32613,
    )
    np.testing.assert_allclose(reproj_void.values[0, 0], 100.0, atol=1e-6)
    assert np.isnan(reproj_void.values[1, 1])


def test_sloped_dem_returns_known_incidence_angle():
    x = np.arange(3, dtype=float)
    dem = _dem(np.broadcast_to(0.1 * x, (3, 3)), x=x)
    dem.attrs.pop("epsg_code")
    incidence = compute_local_incidence(
        dem,
        *_constant_los(0.0, (2, 3, 3)),
        heights=np.array([-1.0, 1.0]),
        x_radar=x,
        y_radar=np.arange(3, dtype=float),
    )
    np.testing.assert_allclose(incidence, np.arctan(0.1), atol=1e-6)
    assert incidence.attrs["terrain_normal_frame"] == "projected_grid_assumed_enu"


def test_back_facing_terrain_has_missing_incidence_support():
    x = np.arange(3, dtype=float)
    dem = _dem(np.broadcast_to(10.0 * x, (3, 3)), x=x)
    incidence = compute_local_incidence(
        dem,
        *_constant_los(np.deg2rad(40.0), (2, 3, 3)),
        heights=np.array([-1.0, 21.0]),
        x_radar=x,
        y_radar=np.arange(3, dtype=float),
    )
    assert np.isnan(incidence.values).all()
    assert incidence.attrs["valid_max_exclusive"] is True


def test_larger_grid_geometry_is_finite_and_shape_preserving():
    y = np.arange(16, dtype=float)
    x = np.arange(20, dtype=float)
    dem = _dem(np.broadcast_to(0.02 * x[None, :], (y.size, x.size)), x=x, y=y)
    dem.attrs.pop("epsg_code")
    incidence = compute_local_incidence(
        dem,
        *_constant_los(np.deg2rad(35.0), (3, y.size, x.size)),
        heights=np.array([-1.0, 100.0, 201.0]),
        x_radar=x,
        y_radar=y,
    )
    assert incidence.shape == (16, 20)
    assert np.isfinite(incidence.values).all()
    expected = np.arccos(
        (np.sin(np.deg2rad(35.0)) * -0.02 + np.cos(np.deg2rad(35.0)))
        / np.sqrt(1.0 + 0.02**2)
    )
    np.testing.assert_allclose(incidence.values, expected, atol=1e-6)


def test_irregular_dem_coordinates_fail_before_deriving_terrain_normals():
    x = np.array([0.0, 1.0, 3.0])
    dem = _dem(
        np.broadcast_to((100.0 + 0.1 * x)[None, :], (3, 3)),
        x=x,
    )

    with pytest.raises(ValueError, match="x coordinates must be regularly spaced"):
        compute_local_incidence(
            dem,
            *_constant_los(0.0, (2, 3, 3)),
            heights=np.array([0.0, 200.0]),
            x_radar=x,
            y_radar=np.arange(3, dtype=float),
        )


def test_reprojected_dem_rejects_irregular_source_coordinates():
    dem = _dem(
        np.ones((3, 3)),
        x=np.array([0.0, 1.0, 3.0]),
    )

    with pytest.raises(ValueError, match="x coordinates must be regularly spaced"):
        _open_dem(
            dem,
            x=np.arange(3, dtype=float),
            y=np.arange(3, dtype=float),
            epsg_code=32613,
        )


def test_dem_dataarray_rejects_non_metre_elevation_units():
    dem = _dem(np.ones((3, 3)), attrs={"units": "ft"})

    with pytest.raises(ValueError, match="elevation units of metres"):
        compute_local_incidence(
            dem,
            *_constant_los(0.0, (2, 3, 3)),
            heights=np.array([0.0, 2.0]),
            x_radar=np.arange(3, dtype=float),
            y_radar=np.arange(3, dtype=float),
        )


def test_dem_raster_rejects_declared_non_metre_elevation_units(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    dem_path = tmp_path / "dem_feet.tif"
    with rasterio.open(
        dem_path,
        "w",
        driver="GTiff",
        height=3,
        width=3,
        count=1,
        dtype="float32",
        crs="EPSG:32613",
        transform=from_origin(-0.5, 2.5, 1.0, 1.0),
    ) as destination:
        destination.write(np.ones((3, 3), dtype="float32"), 1)
        destination.set_band_unit(1, "ft")

    with pytest.raises(ValueError, match="raster must use elevation units of metres"):
        _open_dem(
            dem_path,
            x=np.arange(3, dtype=float),
            y=np.arange(3, dtype=float),
            epsg_code=32613,
            dem_source="nisar_cop30",
        )


def test_vertical_correction_is_explicit_and_additive():
    dem = _dem(
        np.full((3, 3), 100.0),
        attrs={"vertical_datum": "EGM2008", "height_reference": "orthometric"},
    )
    correction = xr.DataArray(
        np.full((3, 3), 10.0),
        dims=("y", "x"),
        coords=dem.coords,
        attrs={"units": "m"},
    )
    incidence = compute_local_incidence(
        dem,
        *_constant_los(np.deg2rad(30.0), (2, 3, 3)),
        heights=np.array([105.0, 115.0]),
        x_radar=np.array([0.0, 1.0, 2.0]),
        y_radar=np.array([0.0, 1.0, 2.0]),
        vertical_correction_m=correction,
        require_vertical_datum_match=True,
        dem_source="cop30",
    )
    np.testing.assert_allclose(incidence, np.deg2rad(30.0), atol=1e-6)
    assert incidence.attrs["vertical_datum_status"] == (
        "corrected_with_supplied_geoid_undulation"
    )


def test_vertical_datum_match_can_be_required():
    dem = _dem(
        np.full((3, 3), 100.0),
        attrs={"vertical_datum": "EGM2008", "height_reference": "orthometric"},
    )
    with pytest.raises(ValueError, match="vertical_correction_m"):
        compute_local_incidence(
            dem,
            *_constant_los(np.deg2rad(30.0), (2, 3, 3)),
            heights=np.array([0.0, 200.0]),
            x_radar=np.array([0.0, 1.0, 2.0]),
            y_radar=np.array([0.0, 1.0, 2.0]),
            require_vertical_datum_match=True,
            dem_source="cop30",
        )


def test_vertical_correction_requires_metre_units():
    dem = _dem(
        np.full((3, 3), 100.0),
        attrs={"vertical_datum": "EGM2008", "height_reference": "orthometric"},
    )
    correction = xr.DataArray(
        np.zeros((3, 3)),
        dims=("y", "x"),
        coords=dem.coords,
        attrs={"units": "feet"},
    )
    with pytest.raises(ValueError, match="units of metres"):
        compute_local_incidence(
            dem,
            *_constant_los(np.deg2rad(30.0), (2, 3, 3)),
            heights=np.array([0.0, 200.0]),
            x_radar=np.array([0.0, 1.0, 2.0]),
            y_radar=np.array([0.0, 1.0, 2.0]),
            vertical_correction_m=correction,
            dem_source="cop30",
        )


def test_vertical_correction_raster_is_reprojected(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    correction_path = tmp_path / "egm2008_geoid_undulation.tif"
    with rasterio.open(
        correction_path,
        "w",
        driver="GTiff",
        height=3,
        width=3,
        count=1,
        dtype="float32",
        crs="EPSG:32613",
        transform=from_origin(-0.5, 2.5, 1.0, 1.0),
        nodata=-9999.0,
    ) as dst:
        dst.write(np.full((3, 3), 10.0, dtype="float32"), 1)

    dem = _dem(
        np.full((3, 3), 100.0),
        attrs={"vertical_datum": "EGM2008", "height_reference": "orthometric"},
    )
    incidence = compute_local_incidence(
        dem,
        *_constant_los(np.deg2rad(30.0), (2, 3, 3)),
        heights=np.array([105.0, 115.0]),
        x_radar=np.array([0.0, 1.0, 2.0]),
        y_radar=np.array([0.0, 1.0, 2.0]),
        vertical_correction_m=correction_path,
        require_vertical_datum_match=True,
        dem_source="cop30",
    )
    np.testing.assert_allclose(incidence, np.deg2rad(30.0), atol=1e-6)
    assert incidence.attrs["vertical_datum_status"] == (
        "corrected_with_supplied_geoid_undulation"
    )
    assert incidence.attrs["vertical_correction_source"] == str(correction_path)


def test_non_monotonic_los_coordinates_fail():
    with pytest.raises(ValueError, match="strictly monotonic"):
        compute_local_incidence(
            _dem(np.ones((3, 3))),
            *_constant_los(0.0, (2, 3, 3)),
            heights=np.array([0.0, 1.0]),
            x_radar=np.array([0.0, 2.0, 1.0]),
            y_radar=np.arange(3, dtype=float),
        )


def test_out_of_range_los_interpolation_fails():
    with pytest.raises(ValueError, match="outside the GUNW LOS lookup cube"):
        compute_local_incidence(
            _dem(np.full((3, 3), 100.0)),
            *_constant_los(0.0, (2, 3, 3)),
            heights=np.array([0.0, 1.0]),
            x_radar=np.arange(3, dtype=float),
            y_radar=np.arange(3, dtype=float),
        )


def test_dem_without_crs_fails(tmp_path):
    dem = _dem(np.ones((3, 3)), attrs={"epsg_code": None})
    dem.attrs.pop("epsg_code")
    with pytest.raises(ValueError, match="declare epsg_code"):
        _open_dem(dem, x=np.arange(3.0), y=np.arange(3.0), epsg_code=32613)


def test_non_overlapping_dem_fails():
    dem = _dem(
        np.ones((3, 3)),
        x=np.array([1000.0, 1001.0, 1002.0]),
        y=np.array([1000.0, 1001.0, 1002.0]),
    )
    with pytest.raises(ValueError, match="does not overlap"):
        _open_dem(dem, x=np.arange(3.0), y=np.arange(3.0), epsg_code=32613)


def test_aligned_nisar_dem_metadata_records_that_no_resampling_occurred():
    dem = _dem(
        np.ones((3, 3)),
        attrs={
            "vertical_datum": "WGS84 ellipsoid",
            "height_reference": "ellipsoidal",
            "dem_source": "nisar_cop30",
        },
    )
    aligned = _open_dem(
        dem,
        x=dem.x.values,
        y=dem.y.values,
        epsg_code=32613,
        dem_source="nisar_cop30",
    )

    assert aligned.attrs["vertical_datum"] == "WGS84 ellipsoid"
    assert aligned.attrs["height_reference"] == "ellipsoidal"
    assert aligned.attrs["dem_grid_alignment"] == "already_aligned"
    assert aligned.attrs["dem_resampling_method"] == "none"


@pytest.mark.parametrize(
    "attrs",
    [
        {"vertical_datum": "EGM2008"},
        {"height_reference": "orthometric"},
        {"dem_source": "cop30"},
        {"dem_product": "Copernicus DEM GLO-30"},
    ],
)
def test_dem_source_metadata_conflicts_fail_explicitly(attrs):
    dem = _dem(np.ones((3, 3)), attrs=attrs)
    with pytest.raises(ValueError, match="conflicts with dem_source"):
        _open_dem(
            dem,
            x=dem.x.values,
            y=dem.y.values,
            epsg_code=32613,
            dem_source="nisar_cop30",
        )


def test_direct_local_incidence_rejects_conflicting_dem_metadata_and_crs():
    dem = _dem(
        np.ones((3, 3)),
        attrs={
            "vertical_datum": "EGM2008",
            "height_reference": "orthometric",
        },
    )
    with pytest.raises(ValueError, match=r"vertical_datum=.*conflicts with dem_source"):
        compute_local_incidence(
            dem,
            *_constant_los(0.0, (2, 3, 3)),
            heights=np.array([0.0, 2.0]),
            x_radar=np.arange(3.0),
            y_radar=np.arange(3.0),
            dem_source="nisar_cop30",
        )

    dem = _dem(np.ones((3, 3)), attrs={"epsg_code": 32611})
    with pytest.raises(ValueError, match="conflicts with the target epsg_code"):
        compute_local_incidence(
            dem,
            *_constant_los(0.0, (2, 3, 3)),
            heights=np.array([0.0, 2.0]),
            x_radar=np.arange(3.0),
            y_radar=np.arange(3.0),
            epsg_code=32613,
        )


def test_missing_los_z_is_derived_from_xy(tmp_path):
    h5netcdf = pytest.importorskip("h5netcdf")

    path = tmp_path / "missing_z.h5"
    with h5netcdf.File(path, "w") as root:
        group = root.create_group("science/LSAR/GUNW/metadata/radarGrid")
        group.dimensions = {"height": 2, "y": 2, "x": 2}
        group.create_variable("heightAboveEllipsoid", ("height",), float)[:] = [
            0.0,
            1.0,
        ]
        group.create_variable("xCoordinates", ("x",), float)[:] = [0.0, 1.0]
        group.create_variable("yCoordinates", ("y",), float)[:] = [1.0, 0.0]
        group.create_variable("losUnitVectorX", ("height", "y", "x"), float)[:] = 0.6
        group.create_variable("losUnitVectorY", ("height", "y", "x"), float)[:] = 0.0

    _, _, _, los_x, los_y, los_z = _read_radar_los(path)
    np.testing.assert_allclose(los_x, 0.6)
    np.testing.assert_allclose(los_y, 0.0)
    np.testing.assert_allclose(los_z, 0.8)


def test_missing_xy_cannot_derive_los_z(tmp_path):
    h5netcdf = pytest.importorskip("h5netcdf")
    path = tmp_path / "missing_xy.h5"
    with h5netcdf.File(path, "w") as root:
        group = root.create_group("science/LSAR/GUNW/metadata/radarGrid")
        group.dimensions = {"height": 2, "y": 2, "x": 2}
        group.create_variable("heightAboveEllipsoid", ("height",), float)[:] = [
            0.0,
            1.0,
        ]
        group.create_variable("xCoordinates", ("x",), float)[:] = [0.0, 1.0]
        group.create_variable("yCoordinates", ("y",), float)[:] = [1.0, 0.0]
        group.create_variable("losUnitVectorX", ("height", "y", "x"), float)[:] = 0.6

    with pytest.raises(ValueError, match="missing LOS datasets"):
        _read_radar_los(path)


@pytest.mark.parametrize(
    ("epsg_code", "x0", "y0"),
    [
        (32613, 319000.0, 4310000.0),  # UTM 13N Colorado (~-1.2 deg convergence)
        (
            3413,
            -350000.0,
            -1400000.0,
        ),  # Polar Stereographic Greenland (large rot + scale)
        (
            3413,
            200000.0,
            1500000.0,
        ),  # Polar Stereographic opposite quadrant (~135+ deg)
        (5070, -1100000.0, 1800000.0),  # Non-conformal Conus Albers (anisotropic scale)
    ],
)
@pytest.mark.parametrize("geometry_chunks", [None, (3, 3)])
def test_projected_dem_normals_transform_to_local_geographic_enu(
    epsg_code, x0, y0, geometry_chunks
):
    pytest.importorskip("rasterio")
    pytest.importorskip("scipy")
    if geometry_chunks is not None:
        pytest.importorskip("dask.array")
    from rasterio.crs import CRS
    from rasterio.warp import transform

    # Construct a true ENU-sloped surface (rising due East at s_E = 0.25, due North
    # at s_N = -0.15) directly from WGS84 ECEF displacements so any projection
    # rotation, scale factor, or anisotropy must be undone by the ENU Jacobian.
    step = 30.0
    x = x0 + np.arange(-2, 3, dtype=float) * step
    y = y0 + np.arange(2, -3, -1, dtype=float) * step
    xx, yy = np.meshgrid(x, y)
    lon_deg, lat_deg = transform(
        CRS.from_epsg(epsg_code), CRS.from_epsg(4326), xx.ravel(), yy.ravel()
    )
    lon = np.deg2rad(np.asarray(lon_deg, dtype=float)).reshape(xx.shape)
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float)).reshape(xx.shape)
    lon0, lat0 = lon[2, 2], lat[2, 2]
    a, f = 6_378_137.0, 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    n_rad = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    h0 = 2500.0
    ecef_x = (n_rad + h0) * np.cos(lat) * np.cos(lon)
    ecef_y = (n_rad + h0) * np.cos(lat) * np.sin(lon)
    ecef_z = (n_rad * (1.0 - e2) + h0) * np.sin(lat)
    dx_e = ecef_x - ecef_x[2, 2]
    dy_e = ecef_y - ecef_y[2, 2]
    dz_e = ecef_z - ecef_z[2, 2]
    east = -np.sin(lon0) * dx_e + np.cos(lon0) * dy_e
    north = (
        -np.sin(lat0) * np.cos(lon0) * dx_e
        - np.sin(lat0) * np.sin(lon0) * dy_e
        + np.cos(lat0) * dz_e
    )

    s_e, s_n = 0.25, -0.15
    elev = h0 + s_e * east + s_n * north
    dem = _dem(elev, x=x, y=y, attrs={"epsg_code": epsg_code})

    # Constant ENU LOS (East-looking ascending geometry, 38 deg off-nadir, rotated azimuth)
    u_e, u_n, u_u = 0.55, 0.25, np.sqrt(1.0 - 0.55**2 - 0.25**2)
    shape = (2, y.size, x.size)
    incidence = compute_local_incidence(
        dem,
        np.full(shape, u_e),
        np.full(shape, u_n),
        np.full(shape, u_u),
        heights=np.array([2000.0, 3000.0]),
        x_radar=x,
        y_radar=y,
        geometry_chunks=geometry_chunks,
        progress=False,
    )
    vals = (
        incidence.compute().values
        if hasattr(incidence.data, "compute")
        else incidence.values
    )
    n_true = np.array([-s_e, -s_n, 1.0])
    n_true /= np.linalg.norm(n_true)
    expected_center = np.arccos(u_e * n_true[0] + u_n * n_true[1] + u_u * n_true[2])
    assert incidence.attrs["terrain_normal_frame"] == "local_geographic_enu"
    np.testing.assert_allclose(vals[2, 2], expected_center, atol=2e-5)


def test_subsampled_enu_jacobian_matches_eager_and_dask_on_large_grid():
    pytest.importorskip("rasterio")
    pytest.importorskip("scipy")
    pytest.importorskip("dask.array")

    ny, nx = 80, 72
    x = 315000.0 + np.arange(nx, dtype=float) * 30.0
    y = 4315000.0 - np.arange(ny, dtype=float) * 30.0
    xx, yy = np.meshgrid(x - x[0], y - y[-1])
    elev = 2800.0 + 0.12 * xx - 0.08 * yy
    dem = _dem(elev, x=x, y=y, attrs={"epsg_code": 32613})
    los = _constant_los(np.deg2rad(35.0), (2, 2, 2))
    heights = np.array([2000.0, 4000.0])
    x_r = np.array([x[0] - 10.0, x[-1] + 10.0])
    y_r = np.array([y[-1] - 10.0, y[0] + 10.0])

    eager = compute_local_incidence(
        dem, *los, heights=heights, x_radar=x_r, y_radar=y_r, progress=False
    )
    chunked = compute_local_incidence(
        dem,
        *los,
        heights=heights,
        x_radar=x_r,
        y_radar=y_r,
        geometry_chunks=(25, 24),
        progress=False,
    )
    np.testing.assert_array_equal(chunked.compute().values, eager.values)


def test_non_metre_projected_crs_is_rejected():
    pytest.importorskip("rasterio")
    dem = _dem(np.full((3, 3), 100.0), attrs={"epsg_code": 2232})
    with pytest.raises(ValueError, match="non-metre linear units"):
        compute_local_incidence(
            dem,
            *_constant_los(np.deg2rad(30.0), (2, 3, 3)),
            heights=np.array([0.0, 200.0]),
            x_radar=np.arange(3.0),
            y_radar=np.arange(3.0),
            progress=False,
        )


@pytest.mark.parametrize("geometry_chunks", [None, (2, 2)])
def test_active_layover_shadow_cross_range_and_nadir_geometry(geometry_chunks):
    pytest.importorskip("scipy")
    if geometry_chunks is not None:
        pytest.importorskip("dask.array")
    from snowin.io.geometry import _compute_local_incidence_components

    x = np.arange(4, dtype=float) * 10.0
    y = np.arange(4, dtype=float) * 10.0
    heights = np.array([-500.0, 500.0])
    theta_el = np.deg2rad(35.0)
    los_east = _constant_los(
        theta_el, (2, 4, 4)
    )  # radar due East: u = (+sin35, 0, cos35)

    def _run(elev, los):
        dem = _dem(elev, x=x, y=y)
        dem.attrs.pop("epsg_code")
        inc, lay, scos = _compute_local_incidence_components(
            dem,
            *los,
            heights=heights,
            x_radar=x,
            y_radar=y,
            geometry_chunks=geometry_chunks,
            include_terrain_geometry=True,
            progress=False,
        )
        if geometry_chunks is not None:
            inc, lay, scos = inc.compute(), lay.compute(), scos.compute()
        return inc.values, lay.values, scos.values

    # 1. Radar-facing foreshortened slope (25 deg < 35 deg): valid, NOT layover.
    slope_25 = -np.tan(np.deg2rad(25.0))  # height decreases East => normal tilts East
    inc_f, lay_f, scos_f = _run(np.broadcast_to(slope_25 * x, (4, 4)), los_east)
    assert not lay_f.any()
    np.testing.assert_allclose(inc_f, np.deg2rad(10.0), atol=1e-6)
    np.testing.assert_allclose(scos_f, np.cos(np.deg2rad(25.0)), atol=1e-6)

    # 2. Active layover slope (45 deg > 35 deg, where dot = cos(10 deg) > 0!):
    # MUST be masked to NaN with layover_mask=True.
    slope_45 = -np.tan(np.deg2rad(45.0))
    inc_l, lay_l, scos_l = _run(np.broadcast_to(slope_45 * x, (4, 4)), los_east)
    assert lay_l.all()
    assert np.isnan(inc_l).all()
    np.testing.assert_allclose(scos_l, np.cos(np.deg2rad(45.0)), atol=1e-6)

    # 3. Critical layover (beta == theta_el == 35 deg): masked to NaN, layover=True.
    slope_35 = -np.tan(theta_el)
    inc_c, lay_c, _ = _run(np.broadcast_to(slope_35 * x, (4, 4)), los_east)
    assert lay_c.all()
    assert np.isnan(inc_c).all()

    # 4. Back-facing radar shadow (slope 65 deg away from radar): NaN, layover=False.
    slope_shadow = np.tan(np.deg2rad(65.0))
    inc_s, lay_s, _ = _run(np.broadcast_to(slope_shadow * x, (4, 4)), los_east)
    assert not lay_s.any()
    assert np.isnan(inc_s).all()

    # 5. Pure cross-range steep slope (50 deg North-South): valid, layover=False.
    slope_cr = np.tan(np.deg2rad(50.0))
    inc_cr, lay_cr, _ = _run(np.broadcast_to(slope_cr * y[:, None], (4, 4)), los_east)
    assert not lay_cr.any()
    expected_cr = np.arccos(np.cos(theta_el) * np.cos(np.deg2rad(50.0)))
    np.testing.assert_allclose(inc_cr, expected_cr, atol=1e-6)

    # 6. Nadir LOS on 45-deg slope: NOT layover, incidence == slope angle.
    inc_n, lay_n, _ = _run(
        np.broadcast_to(slope_45 * x, (4, 4)), _constant_los(0.0, (2, 4, 4))
    )
    assert not lay_n.any()
    np.testing.assert_allclose(inc_n, np.deg2rad(45.0), atol=1e-6)


def test_los_validation_and_post_interpolation_renormalization():
    pytest.importorskip("scipy")
    dem = _dem(np.full((3, 3), 100.0))
    dem.attrs.pop("epsg_code")
    heights = np.array([0.0, 200.0])
    x = np.arange(3.0)
    y = np.arange(3.0)

    # Non-unit input LOS rejected
    with pytest.raises(ValueError, match="unit vectors"):
        compute_local_incidence(
            dem,
            np.full((2, 3, 3), 2.0),
            np.zeros((2, 3, 3)),
            np.full((2, 3, 3), 2.0),
            heights=heights,
            x_radar=x,
            y_radar=y,
            progress=False,
        )

    # Downward-pointing LOS (sensor-to-target sign error) rejected
    with pytest.raises(ValueError, match="target-to-sensor"):
        compute_local_incidence(
            dem,
            np.full((2, 3, 3), 0.6),
            np.zeros((2, 3, 3)),
            np.full((2, 3, 3), -0.8),
            heights=heights,
            x_radar=x,
            y_radar=y,
            progress=False,
        )

    # Infinite LOS rejected
    bad_inf = np.full((2, 3, 3), 0.6)
    bad_inf[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        compute_local_incidence(
            dem,
            bad_inf,
            np.zeros((2, 3, 3)),
            np.full((2, 3, 3), 0.8),
            heights=heights,
            x_radar=x,
            y_radar=y,
            progress=False,
        )

    # Midpoint interpolation between two distinct unit vectors (20 deg and 60 deg):
    # Linear midpoint vector is (sin20+sin60)/2, 0, (cos20+cos60)/2 with norm cos(20 deg) < 1;
    # after renormalization the exact midpoint direction is 40 deg!
    lx = np.empty((2, 3, 3))
    ly = np.zeros((2, 3, 3))
    lz = np.empty((2, 3, 3))
    lx[0] = np.sin(np.deg2rad(20.0))
    lz[0] = np.cos(np.deg2rad(20.0))
    lx[1] = np.sin(np.deg2rad(60.0))
    lz[1] = np.cos(np.deg2rad(60.0))
    inc = compute_local_incidence(
        dem, lx, ly, lz, heights=heights, x_radar=x, y_radar=y, progress=False
    )
    np.testing.assert_allclose(inc.values, np.deg2rad(40.0), atol=1e-6)


def test_polar_singularity_does_not_poison_adjacent_valid_nodes():
    pytest.importorskip("rasterio")
    pytest.importorskip("scipy")
    # 5x5 EPSG:3413 grid centered exactly on the North Pole (0, 0).
    # Only the pole cell (2, 2) has undefined ENU azimuth; its 24 neighbors must remain finite.
    coords = np.array([-60.0, -30.0, 0.0, 30.0, 60.0])
    dem = _dem(
        np.full((5, 5), 100.0), x=coords, y=coords[::-1], attrs={"epsg_code": 3413}
    )
    inc = compute_local_incidence(
        dem,
        *_constant_los(np.deg2rad(30.0), (2, 5, 5)),
        heights=np.array([0.0, 200.0]),
        x_radar=coords,
        y_radar=coords,
        progress=False,
    )
    assert np.isnan(inc.values[2, 2])
    mask = np.ones((5, 5), dtype=bool)
    mask[2, 2] = False
    assert np.isfinite(inc.values[mask]).all()
    np.testing.assert_allclose(inc.values[mask], np.deg2rad(30.0), atol=1e-5)


@pytest.mark.integration
def test_real_product_geometry_regression():
    manifest_path = Path(__file__).parent / "fixtures" / "real_product_geometry.json"
    manifest = json.loads(manifest_path.read_text())
    gunw = os.environ.get("SNOWIN_GEOMETRY_GUNW")
    dem_path = os.environ.get("SNOWIN_GEOMETRY_COP30_DEM")
    if not gunw or not dem_path:
        pytest.skip("set SNOWIN_GEOMETRY_GUNW and SNOWIN_GEOMETRY_COP30_DEM")

    gunw_path = Path(gunw)
    assert gunw_path.name == manifest["gunw_filename"]
    x = np.linspace(
        manifest["target_grid"]["x_start"],
        manifest["target_grid"]["x_stop"],
        manifest["target_grid"]["width"],
    )
    y = np.linspace(
        manifest["target_grid"]["y_start"],
        manifest["target_grid"]["y_stop"],
        manifest["target_grid"]["height"],
    )
    dem = _open_dem(
        dem_path,
        x=x,
        y=y,
        epsg_code=manifest["epsg_code"],
        dem_source="cop30",
    )
    heights, x_radar, y_radar, los_x, los_y, los_z = _read_radar_los(gunw_path)
    incidence = compute_local_incidence(
        dem,
        los_x,
        los_y,
        los_z,
        heights,
        x_radar,
        y_radar,
        epsg_code=manifest["epsg_code"],
        dem_source="cop30",
    )
    values = incidence.values
    expected = manifest["expected_incidence_rad"]
    assert float(np.isfinite(values).mean()) == pytest.approx(
        expected["valid_fraction"], abs=1e-12
    )
    for statistic in ("min", "max", "mean", "std", "p50"):
        actual = {
            "min": np.nanmin(values),
            "max": np.nanmax(values),
            "mean": np.nanmean(values),
            "std": np.nanstd(values),
            "p50": np.nanpercentile(values, 50),
        }[statistic]
        assert float(actual) == pytest.approx(
            expected[statistic], abs=manifest["tolerance_rad"]
        )
