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
    incidence = compute_local_incidence(
        dem,
        *_constant_los(0.0, (2, 3, 3)),
        heights=np.array([-1.0, 1.0]),
        x_radar=x,
        y_radar=np.arange(3, dtype=float),
    )
    np.testing.assert_allclose(incidence, np.arctan(0.1), atol=1e-6)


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
