"""Tests for Step 3: 3-D radar-grid interp, blockwise geometry, corrections, and spatial referencing."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import xarray as xr

from snowin import (
    apply_phase_corrections,
    compute_leinss_phase,
    extract_station_contributors,
    reference_phase,
    reference_to_snow_free_mask,
)
from snowin.io import compute_local_incidence, interpolate_radar_grid_to_dem
from snowin.phase_reference import (
    COHERENCE_WEIGHTED_METHOD,
    MEAN_OFFSET_METHOD,
    MEDIAN_OFFSET_METHOD,
    apply_reference_ramp,
    estimate_reference_ramp,
)


def _curved_dem(ny: int = 12, nx: int = 14) -> xr.DataArray:
    y = np.linspace(4300110.0, 4300000.0, ny)
    x = np.linspace(500000.0, 500130.0, nx)
    xx, yy = np.meshgrid(x - 500000.0, y - 4300000.0)
    elev = 2500.0 + 0.08 * xx + 0.05 * yy + 2e-4 * xx**2 - 1.5e-4 * yy**2
    return xr.DataArray(
        elev,
        dims=("y", "x"),
        coords={"y": y, "x": x},
        attrs={"units": "m", "epsg_code": 32613, "height_reference": "ellipsoidal"},
        name="dem",
    )


def test_blockwise_dask_local_incidence_matches_eager_including_boundaries():
    da = pytest.importorskip("dask.array")
    pytest.importorskip("scipy")

    dem = _curved_dem(12, 14)
    heights = np.array([2000.0, 3500.0])
    y_r = np.array([4299990.0, 4300120.0])
    x_r = np.array([499990.0, 500140.0])
    angle = math.radians(36.0)
    shape = (2, 2, 2)
    los_x = np.full(shape, math.sin(angle))
    los_y = np.zeros(shape)
    los_z = np.full(shape, math.cos(angle))

    eager = compute_local_incidence(
        dem,
        los_x,
        los_y,
        los_z,
        heights,
        x_r,
        y_r,
        dem_source="nisar_cop30",
        progress=False,
    )
    chunked = compute_local_incidence(
        dem,
        los_x,
        los_y,
        los_z,
        heights,
        x_r,
        y_r,
        dem_source="nisar_cop30",
        geometry_chunks=(4, 5),
        progress=False,
    )
    assert isinstance(chunked.data, da.Array)
    assert chunked.attrs["geometry_execution"] == "dask_blockwise"
    np.testing.assert_allclose(
        chunked.compute().values, eager.values, rtol=1e-6, atol=1e-6
    )


def test_local_incidence_out_of_bounds_nan_masks_corner_instead_of_raising():
    pytest.importorskip("scipy")
    dem = _curved_dem(6, 6)
    dem_with_spike = dem.copy(deep=True)
    dem_with_spike.values[0, 0] = 5000.0  # outside [2000, 3500]

    heights = np.array([2000.0, 3500.0])
    y_r = np.array([4299990.0, 4300120.0])
    x_r = np.array([499990.0, 500140.0])
    angle = math.radians(36.0)
    shape = (2, 2, 2)
    los = (
        np.full(shape, math.sin(angle)),
        np.zeros(shape),
        np.full(shape, math.cos(angle)),
    )

    with pytest.raises(ValueError, match="extends outside"):
        compute_local_incidence(
            dem_with_spike,
            *los,
            heights,
            x_r,
            y_r,
            dem_source="nisar_cop30",
            progress=False,
        )

    masked = compute_local_incidence(
        dem_with_spike,
        *los,
        heights,
        x_r,
        y_r,
        dem_source="nisar_cop30",
        out_of_bounds="nan",
        progress=False,
    )
    assert np.isnan(masked.values[0, 0])
    assert np.isfinite(masked.values[2:, 2:]).all()


def test_interpolate_radar_grid_to_dem_3d_and_2d_eager_and_dask():
    da = pytest.importorskip("dask.array")
    pytest.importorskip("scipy")

    dem = _curved_dem(6, 8).assign_attrs(height_reference="orthometric")
    corr = xr.DataArray(
        np.full(dem.shape, 25.0),
        dims=("y", "x"),
        coords=dem.coords,
        attrs={"units": "m"},
    )
    heights = np.array([2000.0, 3500.0])
    y_r = np.array([4299990.0, 4300120.0])
    x_r = np.array([499990.0, 500140.0])
    hh, yy, xx = np.meshgrid(heights, y_r, x_r, indexing="ij")
    linear_3d = (
        0.001 * (hh - 2000.0) + 0.002 * (yy - 4300000.0) + 0.003 * (xx - 500000.0)
    )
    screen_3d = xr.DataArray(
        linear_3d,
        dims=("radar_height", "radar_y", "radar_x"),
        coords={"radar_height": heights, "radar_y": y_r, "radar_x": x_r},
        name="hydro_tropo",
        attrs={"units": "rad"},
    )

    eager = interpolate_radar_grid_to_dem(
        screen_3d,
        dem,
        vertical_correction_m=corr,
        dem_source="cop30",
        require_vertical_datum_match=True,
    )
    chunked = interpolate_radar_grid_to_dem(
        screen_3d,
        dem,
        vertical_correction_m=corr,
        dem_source="cop30",
        require_vertical_datum_match=True,
        geometry_chunks=(3, 4),
    )
    assert isinstance(chunked.data, da.Array)
    assert eager.attrs["vertical_datum_status"] == (
        "corrected_with_supplied_geoid_undulation"
    )

    dxx, dyy = np.meshgrid(dem.coords["x"].values, dem.coords["y"].values)
    expected = (
        0.001 * (dem.values + 25.0 - 2000.0)
        + 0.002 * (dyy - 4300000.0)
        + 0.003 * (dxx - 500000.0)
    )
    np.testing.assert_allclose(eager.values, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(chunked.compute().values, expected, rtol=1e-5, atol=1e-5)

    # Misaligned vertical_correction_m without epsg_code must raise, not broadcast.
    bad_corr = xr.DataArray(
        np.full(dem.shape, 25.0),
        dims=("y", "x"),
        coords={"y": dem.coords["y"].values + 100.0, "x": dem.coords["x"].values},
        attrs={"units": "m"},
    )
    with pytest.raises(ValueError, match="y coordinates must match"):
        interpolate_radar_grid_to_dem(screen_3d, dem, vertical_correction_m=bad_corr)

    # Ellipsoidal DEM must reject vertical_correction_m to avoid double geoid shift,
    # even when dem_source is omitted and only vertical_datum="WGS84 ellipsoid" is set.
    with pytest.raises(ValueError, match="already declared WGS84 ellipsoidal"):
        interpolate_radar_grid_to_dem(
            screen_3d,
            _curved_dem(6, 8),
            vertical_correction_m=corr,
            dem_source="nisar_cop30",
        )
    ellip_by_datum = _curved_dem(6, 8).assign_attrs(vertical_datum="WGS84 ellipsoid")
    ellip_by_datum.attrs.pop("height_reference")
    with pytest.raises(ValueError, match="already declared WGS84 ellipsoidal"):
        interpolate_radar_grid_to_dem(
            screen_3d, ellip_by_datum, vertical_correction_m=corr
        )

    # Conflicting spatial_ref on vertical_correction_m or dem must raise CRS mismatch.
    bad_crs_corr = corr.assign_coords(
        spatial_ref=xr.DataArray(0, attrs={"epsg_code": 32611})
    )
    with pytest.raises(ValueError, match="CRS mismatch"):
        interpolate_radar_grid_to_dem(
            screen_3d, dem, vertical_correction_m=bad_crs_corr
        )

    bad_crs_dem = dem.assign_coords(
        spatial_ref=xr.DataArray(0, attrs={"epsg_code": 32611})
    )
    bad_crs_dem.attrs.pop("epsg_code")
    with pytest.raises(ValueError, match="conflicts with the target epsg_code"):
        interpolate_radar_grid_to_dem(screen_3d, bad_crs_dem, epsg_code=32613)

    # 2-D radar grid
    screen_2d = xr.DataArray(
        linear_3d[0],
        dims=("radar_y", "radar_x"),
        coords={"radar_y": y_r, "radar_x": x_r},
        name="wet_tropo",
        attrs={"units": "rad"},
    )
    out_2d = interpolate_radar_grid_to_dem(screen_2d, dem)
    expected_2d = 0.002 * (dyy - 4300000.0) + 0.003 * (dxx - 500000.0)
    np.testing.assert_allclose(out_2d.values, expected_2d, rtol=1e-5, atol=1e-5)


def test_apply_phase_corrections_validates_aligned_dem_crs_and_vertical_datum():
    pytest.importorskip("scipy")
    dem = _curved_dem(4, 4)
    sr_pair = xr.DataArray(0, name="spatial_ref", attrs={"epsg_code": 32613})
    phase = xr.DataArray(
        np.full((4, 4), 2.5, dtype=np.float32),
        dims=("y", "x"),
        coords=dem.coords,
        attrs={
            "units": "rad",
            "phase_difference_definition": "reference_minus_secondary",
        },
    )
    hydro = xr.DataArray(
        np.full((2, 2, 2), 0.2, dtype=np.float32),
        dims=("radar_height", "radar_y", "radar_x"),
        coords={
            "radar_height": np.array([2000.0, 3500.0]),
            "radar_y": np.array([4299990.0, 4300120.0]),
            "radar_x": np.array([499990.0, 500140.0]),
        },
        attrs={"units": "rad"},
    )
    pair = xr.Dataset(
        {"phase": phase, "hydro_tropo": hydro},
        coords={"spatial_ref": sr_pair},
        attrs={"phase_difference_definition": "reference_minus_secondary"},
    )

    # Same-grid DEM with conflicting EPSG must fail even when y/x values match.
    dem_wrong_epsg = dem.assign_attrs(epsg_code=32611)
    with pytest.raises(ValueError, match="conflicts with pair spatial_ref epsg_code"):
        apply_phase_corrections(
            pair,
            layers=("hydro_tropo",),
            operations={"hydro_tropo": "subtract"},
            dem=dem_wrong_epsg,
        )

    # Same-grid orthometric DEM conflicting with dem_source='nisar_cop30' must fail.
    dem_ortho = dem.assign_attrs(
        vertical_datum="EGM2008", height_reference="orthometric"
    )
    with pytest.raises(ValueError, match="conflicts with dem_source"):
        apply_phase_corrections(
            pair,
            layers=("hydro_tropo",),
            operations={"hydro_tropo": "subtract"},
            dem=dem_ortho,
            dem_source="nisar_cop30",
        )

    # Same-grid orthometric DEM under dem_source='cop30' enforces strict datum matching.
    with pytest.raises(ValueError, match="vertical_correction_m"):
        apply_phase_corrections(
            pair,
            layers=("hydro_tropo",),
            operations={"hydro_tropo": "subtract"},
            dem=dem_ortho,
            dem_source="cop30",
            require_vertical_datum_match=True,
        )

    # Supplying geoid undulation satisfies strict datum matching.
    geoid = xr.DataArray(
        np.full((4, 4), 15.0), dims=("y", "x"), coords=dem.coords, attrs={"units": "m"}
    )
    corrected = apply_phase_corrections(
        pair,
        layers=("hydro_tropo",),
        operations={"hydro_tropo": "subtract"},
        dem=dem_ortho,
        dem_source="cop30",
        vertical_correction_m=geoid,
        require_vertical_datum_match=True,
    )
    np.testing.assert_allclose(corrected.phase_corrected.values, 2.3, atol=1e-5)

    # Unknown dem_source fails immediately.
    with pytest.raises(ValueError, match="dem_source must be one of"):
        apply_phase_corrections(
            pair,
            layers=("hydro_tropo",),
            operations={"hydro_tropo": "subtract"},
            dem=dem,
            dem_source="unknown_dem",  # type: ignore[arg-type]
        )


def test_apply_phase_corrections_is_explicit_auditable_and_preserves_raw_and_close():
    pytest.importorskip("scipy")
    dem = _curved_dem(4, 4)
    sr = xr.DataArray(0, name="spatial_ref", attrs={"epsg_code": 32613})
    phase = xr.DataArray(
        np.full((4, 4), 2.5, dtype=np.float32),
        dims=("y", "x"),
        coords=dem.coords,
        attrs={
            "units": "rad",
            "phase_difference_definition": "reference_minus_secondary",
        },
    )
    iono = xr.DataArray(
        np.full((4, 4), 0.3, dtype=np.float32),
        dims=("y", "x"),
        coords=dem.coords,
        attrs={"units": "rad", "source_variable": "ionospherePhaseScreen"},
    )
    hydro = xr.DataArray(
        np.full((2, 2, 2), 0.2, dtype=np.float32),
        dims=("radar_height", "radar_y", "radar_x"),
        coords={
            "radar_height": np.array([2000.0, 3500.0]),
            "radar_y": np.array([4299990.0, 4300120.0]),
            "radar_x": np.array([499990.0, 500140.0]),
        },
        attrs={"units": "rad", "source_variable": "hydrostaticTroposphericPhaseScreen"},
    )
    pair = xr.Dataset(
        {"phase": phase, "ionosphere": iono, "hydro_tropo": hydro},
        coords={"spatial_ref": sr},
        attrs={"phase_difference_definition": "reference_minus_secondary"},
    )
    closed = []
    pair.set_close(lambda: closed.append("ok"))

    corrected = apply_phase_corrections(
        pair,
        layers=("ionosphere", "hydro_tropo"),
        operations={"ionosphere": "subtract", "hydro_tropo": "add"},
        dem=dem,
        store_interpolated_layers=True,
    )
    # 2.5 - 0.3 + 0.2 = 2.4
    np.testing.assert_allclose(corrected.phase_corrected.values, 2.4, atol=1e-5)
    np.testing.assert_allclose(corrected.phase.values, 2.5, atol=1e-6)  # raw untouched
    assert "hydro_tropo_on_phase_grid" in corrected
    assert corrected.attrs["correction_layers_applied"] is True
    history = json.loads(corrected.attrs["correction_history"])
    assert [h["layer"] for h in history] == ["ionosphere", "hydro_tropo"]
    assert [h["operation"] for h in history] == ["subtract", "add"]
    corrected.close()
    assert closed == []

    # Fail-loud guards (pair remains usable while open)
    with pytest.raises(ValueError, match="operations must explicitly specify"):
        apply_phase_corrections(pair, layers=("ionosphere",), operations={})
    with pytest.raises(ValueError, match="requires a prepared DEM"):
        apply_phase_corrections(
            pair, layers=("hydro_tropo",), operations={"hydro_tropo": "subtract"}
        )
    with pytest.raises(TypeError, match="non-empty sequence"):
        apply_phase_corrections(
            pair, layers="ionosphere", operations={"ionosphere": "subtract"}
        )

    # Conflicting phase_difference_definition on correction layer is rejected.
    bad_def_pair = pair.assign(
        ionosphere=pair.ionosphere.assign_attrs(
            phase_difference_definition="secondary_minus_reference"
        )
    )
    with pytest.raises(ValueError, match="reference_minus_secondary"):
        apply_phase_corrections(
            bad_def_pair,
            layers=("ionosphere",),
            operations={"ionosphere": "subtract"},
        )

    # +/-Inf in phase or correction layer is rejected (eager and lazy Dask).
    inf_iono = pair.assign(
        ionosphere=pair.ionosphere.copy(data=np.full((4, 4), np.inf, dtype=np.float32))
    )
    with pytest.raises(ValueError, match="finite or NaN"):
        apply_phase_corrections(
            inf_iono,
            layers=("ionosphere",),
            operations={"ionosphere": "subtract"},
        )
    inf_phase = pair.assign(
        phase=pair.phase.copy(data=np.full((4, 4), -np.inf, dtype=np.float32))
    )
    with pytest.raises(ValueError, match="finite or NaN"):
        apply_phase_corrections(
            inf_phase,
            layers=("ionosphere",),
            operations={"ionosphere": "subtract"},
        )
    da = pytest.importorskip("dask.array")
    lazy_inf = pair.assign(
        ionosphere=pair.ionosphere.copy(
            data=da.from_array(np.full((4, 4), np.inf, dtype=np.float32), chunks=(2, 2))
        )
    )
    lazy_out = apply_phase_corrections(
        lazy_inf, layers=("ionosphere",), operations={"ionosphere": "subtract"}
    )
    assert hasattr(lazy_out.phase_corrected.data, "chunks")
    with pytest.raises(ValueError, match="finite or NaN"):
        lazy_out.phase_corrected.compute()
    lazy_out.close()

    pair.close()
    assert closed == ["ok"]


def test_extract_station_contributors_end_to_end_with_forward_phase_and_lonlat():
    pyproj = pytest.importorskip("pyproj")
    y = np.array([4300040.0, 4300030.0, 4300020.0, 4300010.0, 4300000.0])
    x = np.array([500000.0, 500010.0, 500020.0, 500030.0, 500040.0])
    true_offset = 0.8
    inc_rad = math.radians(35.0)
    lam = 0.2384
    # Modeled phase at each station (s1 has 5 cm dSWE, s_out none); it carries
    # its own units and sign convention, as extract_station_contributors requires
    station_expected_phase = compute_leinss_phase(
        xr.DataArray(
            [0.05, 0.0],
            dims=("station",),
            attrs={
                "units": "m",
                "dswe_difference_definition": "secondary_minus_reference",
            },
        ),
        xr.DataArray(
            [inc_rad, inc_rad],
            dims=("station",),
            attrs={"units": "rad", "incidence_angle_reference": "local"},
        ),
        wavelength_m=lam,
    )
    expected_phi = float(station_expected_phase[0])
    pair = xr.Dataset(
        {
            "phase": xr.DataArray(
                np.full((5, 5), expected_phi + true_offset, dtype=np.float32),
                dims=("y", "x"),
                coords={"y": y, "x": x},
                attrs={
                    "units": "rad",
                    "phase_difference_definition": "reference_minus_secondary",
                },
            ),
            "coherence": xr.DataArray(
                np.full((5, 5), 0.75, dtype=np.float32),
                dims=("y", "x"),
                coords={"y": y, "x": x},
            ),
            "incidence_angle": xr.DataArray(
                np.full((5, 5), inc_rad, dtype=np.float32),
                dims=("y", "x"),
                coords={"y": y, "x": x},
                attrs={"units": "rad", "incidence_angle_reference": "local"},
            ),
        },
        coords={"spatial_ref": xr.DataArray(0, attrs={"epsg_code": 32613})},
        attrs={"phase_difference_definition": "reference_minus_secondary"},
    )

    to_lonlat = pyproj.Transformer.from_crs("EPSG:32613", "EPSG:4326", always_xy=True)
    lon1, lat1 = to_lonlat.transform(500020.0, 4300020.0)
    lon_out, lat_out = to_lonlat.transform(501000.0, 4301000.0)

    stations = [
        {"station_id": "s1", "lon": lon1, "lat": lat1},
        {"station_id": "s_out", "lon": lon_out, "lat": lat_out},
    ]
    contrib = extract_station_contributors(
        pair, stations, window_size=3, expected_phase=station_expected_phase
    )
    assert contrib.exclusion_reason.values.tolist() == ["eligible", "outside_pair_grid"]
    assert int(contrib.window_valid_count.values[0]) == 9

    referenced = reference_phase(
        pair,
        contrib.observed_phase,
        contrib.expected_phase,
        contrib.weights,
        contributor_id=contrib.contributor_id,
        exclusion_reason=contrib.exclusion_reason,
    )
    assert referenced.attrs["phase_reference_offset_rad"] == pytest.approx(
        true_offset, abs=1e-5
    )
    np.testing.assert_allclose(
        referenced.phase_referenced.values, expected_phi, atol=1e-5
    )


@pytest.mark.parametrize(
    "method",
    [MEDIAN_OFFSET_METHOD, MEAN_OFFSET_METHOD, COHERENCE_WEIGHTED_METHOD],
)
def test_reference_to_snow_free_mask_recovers_offset_and_checks_min_pixels(method):
    coords = {"y": [20.0, 10.0], "x": [100.0, 110.0, 120.0]}
    phase = xr.DataArray(
        [[1.5, 1.5, 5.0], [1.5, 6.0, 7.0]],
        dims=("y", "x"),
        coords=coords,
        attrs={
            "units": "rad",
            "phase_difference_definition": "reference_minus_secondary",
        },
    )
    coh = xr.DataArray(np.full((2, 3), 0.8), dims=("y", "x"), coords=coords)
    pair = xr.Dataset(
        {"phase": phase, "coherence": coh},
        attrs={"phase_difference_definition": "reference_minus_secondary"},
    )
    snow_free = xr.DataArray(
        [[True, True, False], [True, False, False]],
        dims=("y", "x"),
        coords=coords,
    )

    res = reference_to_snow_free_mask(pair, snow_free, method=method, min_pixels=3)
    assert res.attrs["phase_reference_offset_rad"] == pytest.approx(1.5, abs=1e-5)
    assert res.attrs["phase_reference_status"] == "SUPPORTED_SNOW_FREE_MASK"
    np.testing.assert_allclose(res.phase_referenced.values[0, 0], 0.0, atol=1e-5)

    insufficient = reference_to_snow_free_mask(
        pair, snow_free, method=method, min_pixels=10
    )
    assert bool(insufficient.reference_estimate_supported) is False
    assert (
        insufficient.attrs["phase_reference_status"]
        == "UNSUPPORTED_INSUFFICIENT_SNOW_FREE_PIXELS"
    )
    assert np.isnan(insufficient.phase_referenced.values).all()


def test_planar_and_elevation_ramp_estimation_and_lazy_application():
    da = pytest.importorskip("dask.array")
    dem = _curved_dem(8, 8)
    xx, yy = np.meshgrid(dem.coords["x"].values, dem.coords["y"].values)
    x0 = float(np.mean(dem.coords["x"].values))
    y0 = float(np.mean(dem.coords["y"].values))
    z0 = float(np.mean(dem.values))
    ramp_true = 1.25 + 0.015 * (xx - x0) - 0.010 * (yy - y0) + 0.002 * (dem.values - z0)
    signal_true = 0.0
    pair = xr.Dataset(
        {
            "phase": xr.DataArray(
                da.from_array(
                    (ramp_true + signal_true).astype(np.float32), chunks=(4, 4)
                ),
                dims=("y", "x"),
                coords=dem.coords,
                attrs={
                    "units": "rad",
                    "phase_difference_definition": "reference_minus_secondary",
                },
            )
        },
        attrs={"phase_difference_definition": "reference_minus_secondary"},
    )
    est = estimate_reference_ramp(pair, terms=("constant", "x", "y", "z"), dem=dem)
    assert est.attrs["ramp_status"] == "SUPPORTED"
    assert est["ramp_coefficient"].sel(ramp_term="constant").item() == pytest.approx(
        1.25, abs=1e-4
    )
    assert est["ramp_coefficient"].sel(ramp_term="x").item() == pytest.approx(
        0.015, abs=1e-5
    )
    assert est["ramp_coefficient"].sel(ramp_term="y").item() == pytest.approx(
        -0.010, abs=1e-5
    )
    assert est["ramp_coefficient"].sel(ramp_term="z").item() == pytest.approx(
        0.002, abs=1e-4
    )
    assert est["ramp_residual_rms"].item() < 1e-4

    deramped = apply_reference_ramp(pair, est, dem=dem)
    assert isinstance(deramped.phase_referenced.data, da.Array)
    np.testing.assert_allclose(
        deramped.phase_referenced.compute().values, 0.0, atol=1e-4
    )


_PHASE_ATTRS = {
    "units": "rad",
    "phase_difference_definition": "reference_minus_secondary",
}
_GRID = {"y": [20.0, 10.0], "x": [100.0, 110.0, 120.0]}


def _grid(values, attrs=None) -> xr.DataArray:
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims=("y", "x"),
        coords=_GRID,
        attrs=attrs or {},
    )


def _snow_free(value: bool = True) -> xr.DataArray:
    return xr.DataArray(np.full((2, 3), value), dims=("y", "x"), coords=_GRID)


def test_snow_free_mask_references_the_requested_phase_variable():
    # A pair holding only a corrected phase: no 'phase' variable at all
    corrected = _grid(np.full((2, 3), 3.0), {**_PHASE_ATTRS, "source": "corrected"})
    only_corrected = xr.Dataset({"phase_corrected": corrected}, attrs=_PHASE_ATTRS)
    res = reference_to_snow_free_mask(
        only_corrected, _snow_free(), phase_variable="phase_corrected"
    )
    np.testing.assert_allclose(res.phase_referenced.values, 0.0)
    assert "phase" not in res

    # With both variables, the unsupported path must still use the requested one
    both = only_corrected.assign(phase=_grid(np.full((2, 3), 9.0), _PHASE_ATTRS))
    res = reference_to_snow_free_mask(
        both, _snow_free(False), phase_variable="phase_corrected"
    )
    assert res.attrs["phase_reference_status"] == (
        "UNSUPPORTED_INSUFFICIENT_SNOW_FREE_PIXELS"
    )
    assert res.phase_referenced.attrs["source"] == "corrected"
    np.testing.assert_allclose(res.phase.values, 9.0)


def _station_pair(incidence_attrs) -> xr.Dataset:
    return xr.Dataset(
        {
            "phase": _grid(np.full((2, 3), 1.0), _PHASE_ATTRS),
            "incidence_angle": _grid(np.full((2, 3), 0.6), incidence_attrs),
        },
        attrs=_PHASE_ATTRS,
    )


def test_station_expected_phase_must_declare_its_sign_convention():
    pair = _station_pair({"units": "rad", "incidence_angle_reference": "local"})
    station = [{"x": 110.0, "y": 10.0}]
    with pytest.raises(TypeError, match="station records cannot carry expected_phase"):
        extract_station_contributors(
            pair, [{"x": 110.0, "y": 10.0, "expected_phase": 0.5}]
        )
    with pytest.raises(TypeError, match=r"must be an xarray\.DataArray"):
        extract_station_contributors(pair, station, expected_phase=[0.5])
    with pytest.raises(ValueError, match="phase_difference_definition is missing"):
        extract_station_contributors(
            pair, station, expected_phase=xr.DataArray([0.5], attrs={"units": "rad"})
        )
    with pytest.raises(ValueError, match="must declare radians"):
        extract_station_contributors(
            pair,
            station,
            expected_phase=xr.DataArray([0.5], attrs={**_PHASE_ATTRS, "units": "deg"}),
        )
    declared = extract_station_contributors(
        pair, station, expected_phase=xr.DataArray([0.5], attrs=_PHASE_ATTRS)
    )
    assert float(declared.expected_phase[0]) == pytest.approx(0.5)


def test_station_incidence_reference_is_copied_not_guessed():
    station = [{"x": 110.0, "y": 10.0}]
    undeclared = extract_station_contributors(_station_pair({"units": "rad"}), station)
    assert "incidence_angle_reference" not in undeclared.incidence_angle.attrs
    declared = extract_station_contributors(
        _station_pair({"units": "rad", "incidence_angle_reference": "ellipsoid"}),
        station,
    )
    assert declared.incidence_angle.attrs["incidence_angle_reference"] == "ellipsoid"


def test_reference_inputs_must_sit_on_the_phase_grid():
    pair = xr.Dataset(
        {"phase": _grid(np.ones((2, 3)), _PHASE_ATTRS)}, attrs=_PHASE_ATTRS
    )
    shifted = _grid(np.ones((2, 3))).assign_coords(y=[120.0, 110.0])
    with pytest.raises(ValueError, match="y coordinates differ"):
        reference_to_snow_free_mask(
            pair, _snow_free(), method=COHERENCE_WEIGHTED_METHOD, weights=shifted
        )
    with pytest.raises(ValueError, match="y coordinates differ"):
        estimate_reference_ramp(pair, terms=("constant",), weights=shifted)
    with pytest.raises(ValueError, match="match the phase grid size"):
        estimate_reference_ramp(
            pair, terms=("constant",), weights=_grid(np.ones((2, 3))).isel(y=[0])
        )
    # Coordinate-free inputs of the right size are still accepted
    coordless = xr.DataArray(np.ones((2, 3)), dims=("y", "x"))
    est = estimate_reference_ramp(pair, terms=("constant",), weights=coordless)
    assert est.attrs["ramp_status"] == "SUPPORTED"


def test_reference_masks_must_be_boolean():
    pair = _station_pair({"units": "rad", "incidence_angle_reference": "local"})
    nan_mask = _grid(np.full((2, 3), np.nan))
    with pytest.raises(TypeError, match="mask must contain boolean values"):
        estimate_reference_ramp(pair, terms=("constant",), mask=nan_mask)
    with pytest.raises(TypeError, match="support_mask must contain boolean values"):
        extract_station_contributors(
            pair, [{"x": 110.0, "y": 10.0}], support_mask=nan_mask
        )


def test_station_window_uses_consistent_incidence_mask_conncomp_and_validates_1d_expected():
    coords = {"y": [30.0, 20.0, 10.0], "x": [100.0, 110.0, 120.0]}
    phase_vals = np.full((3, 3), 2.0, dtype=np.float32)
    phase_vals[0, 0] = 100.0  # outlier pixel where incidence is NaN!
    inc_vals = np.full((3, 3), 0.6, dtype=np.float32)
    inc_vals[0, 0] = np.nan
    cc_vals = np.array(
        [[2, 0, 0], [0, 0, 1], [-1, 0, 0]],
        dtype=np.int32,
    )
    pair = xr.Dataset(
        {
            "phase": xr.DataArray(
                phase_vals, dims=("y", "x"), coords=coords, attrs=_PHASE_ATTRS
            ),
            "coherence": xr.DataArray(
                np.full((3, 3), 0.8, dtype=np.float32), dims=("y", "x"), coords=coords
            ),
            "incidence_angle": xr.DataArray(
                inc_vals,
                dims=("y", "x"),
                coords=coords,
                attrs={"units": "rad", "incidence_angle_reference": "local"},
            ),
            "connected_component": xr.DataArray(
                cc_vals, dims=("y", "x"), coords=coords
            ),
        },
        attrs=_PHASE_ATTRS,
    )
    stations = [{"station_id": "s1", "x": 110.0, "y": 20.0}]
    contrib = extract_station_contributors(
        pair, stations, window_size=3, aggregation="mean"
    )
    # Outlier at (0, 0) has NaN incidence and must be excluded from ALL window stats
    assert int(contrib.window_valid_count.values[0]) == 8
    assert float(contrib.observed_phase.values[0]) == pytest.approx(2.0, abs=1e-6)
    assert float(contrib.incidence_angle.values[0]) == pytest.approx(0.6, abs=1e-6)
    # Modal non-fill component over the 8 valid pixels is 0 (unconnected, mixed with 1)
    assert int(contrib.connected_component.values[0]) == 0
    assert bool(contrib.connected_component_unconnected.values[0]) is True
    assert bool(contrib.connected_component_mixed.values[0]) is True
    assert contrib.exclusion_reason.values.tolist() == ["eligible"]
    assert contrib.attrs["reference_includes_unconnected_component"] is True

    # 2-D expected_phase rejected; mismatched station coordinate labels rejected; duplicate IDs rejected
    with pytest.raises(ValueError, match="1-D"):
        extract_station_contributors(
            pair,
            stations,
            expected_phase=xr.DataArray([[0.5]], dims=("y", "x"), attrs=_PHASE_ATTRS),
        )
    with pytest.raises(ValueError, match="coordinate labels"):
        extract_station_contributors(
            pair,
            stations,
            expected_phase=xr.DataArray(
                [0.5],
                dims=("station",),
                coords={"station": ["wrong"]},
                attrs=_PHASE_ATTRS,
            ),
        )
    with pytest.raises(ValueError, match="duplicate IDs"):
        extract_station_contributors(
            pair,
            [
                {"station_id": "dup", "x": 110.0, "y": 20.0},
                {"station_id": "dup", "x": 120.0, "y": 20.0},
            ],
        )


def test_snow_free_mask_rejects_weights_for_unweighted_methods_and_records_conncomp():
    pair = xr.Dataset(
        {
            "phase": _grid(np.full((2, 3), 2.5), _PHASE_ATTRS),
            "connected_component": xr.DataArray(
                np.array([[0, 1, 1], [1, 2, -1]], dtype=np.int32),
                dims=("y", "x"),
                coords=_GRID,
            ),
        },
        attrs=_PHASE_ATTRS,
    )
    wts = _grid(np.full((2, 3), 0.7))
    for method in (MEAN_OFFSET_METHOD, MEDIAN_OFFSET_METHOD):
        with pytest.raises(ValueError, match="weights are only used with"):
            reference_to_snow_free_mask(pair, _snow_free(), method=method, weights=wts)
    res = reference_to_snow_free_mask(
        pair,
        _snow_free(),
        method=MEDIAN_OFFSET_METHOD,
        output_variable="phase_sf",
    )
    assert "phase_sf" in res
    assert res.attrs["reference_component_ids"] == "[0, 1, 2]"
    assert res.attrs["reference_includes_unconnected_component"] is True
    assert res.attrs["reference_spans_multiple_components"] is True


def test_ramp_centers_on_weighted_valid_centroid_computes_weighted_rms_and_checks_units():
    y = np.array([100.0, 80.0, 60.0, 40.0])
    x = np.array([0.0, 10.0, 20.0, 30.0])
    xx, yy = np.meshgrid(x, y)
    mask = xr.DataArray(
        np.array(
            [
                [True, True, False, False],
                [True, True, False, False],
                [False, False, False, False],
                [False, False, False, False],
            ]
        ),
        dims=("y", "x"),
        coords={"y": y, "x": x},
    )
    # Put 99x more weight on pixel (0, 0) than (1, 1) to verify weighted centroid & RMS
    w_vals = np.ones((4, 4), dtype=np.float64)
    w_vals[0, 0] = 99.0
    weights = xr.DataArray(w_vals, dims=("y", "x"), coords={"y": y, "x": x})
    # Constant residual with 1.0 rad perturbation at low-weight pixel (1, 1)
    phase_vals = np.full((4, 4), 2.0, dtype=np.float64)
    phase_vals[1, 1] = 3.0
    pair = xr.Dataset(
        {
            "phase": xr.DataArray(
                phase_vals, dims=("y", "x"), coords={"y": y, "x": x}, attrs=_PHASE_ATTRS
            )
        },
        attrs=_PHASE_ATTRS,
    )
    est = estimate_reference_ramp(pair, mask=mask, terms=("constant",), weights=weights)
    w_sub = w_vals[mask.values]
    x_sub = xx[mask.values]
    y_sub = yy[mask.values]
    expected_x0 = float(np.sum(w_sub * x_sub) / np.sum(w_sub))
    expected_y0 = float(np.sum(w_sub * y_sub) / np.sum(w_sub))
    expected_c0 = float(np.sum(w_sub * phase_vals[mask.values]) / np.sum(w_sub))
    expected_wrms = float(
        np.sqrt(
            np.sum(w_sub * (phase_vals[mask.values] - expected_c0) ** 2) / np.sum(w_sub)
        )
    )
    assert est.attrs["ramp_origin_x"] == pytest.approx(expected_x0)
    assert est.attrs["ramp_origin_y"] == pytest.approx(expected_y0)
    assert est.attrs["ramp_weighted"] is True
    assert est["ramp_coefficient"].sel(ramp_term="constant").item() == pytest.approx(
        expected_c0
    )
    assert est["ramp_residual_rms"].item() == pytest.approx(expected_wrms, rel=1e-5)

    # Non-metre DEM units rejected for 'z' ramp term
    bad_dem = xr.DataArray(
        np.full((4, 4), 1000.0),
        dims=("y", "x"),
        coords={"y": y, "x": x},
        attrs={"units": "ft"},
    )
    with pytest.raises(ValueError, match="units of metres"):
        estimate_reference_ramp(pair, terms=("constant", "z"), dem=bad_dem)


def test_reference_builder_metadata_and_export_hygiene(monkeypatch):
    import typing

    import snowin.phase_reference.phase as ref_phase
    import snowin.phase_reference.spatial as ref_spatial
    import snowin.snow as snow_mod
    from snowin.phase_reference import estimate_reference_offset
    from snowin.snow import compute_guneriussen_dswe, compute_guneriussen_phase

    # Public typing exports & PEP 484 float compatibility for py.typed consumers
    assert "DensityPermittivityModel" in snow_mod.__all__
    for fn in (compute_guneriussen_dswe, compute_guneriussen_phase):
        hints = typing.get_type_hints(fn)
        assert hints["snow_density_kg_m3"] == (xr.DataArray | float)

    # Internal builders remain excluded from snowin.phase_reference.phase.__all__
    assert "offset_estimate" not in ref_phase.__all__
    assert "aggregate_offset" not in ref_phase.__all__
    with pytest.raises(ValueError, match="unsupported reference aggregation method"):
        ref_phase.aggregate_offset(np.array([0.1]), np.array([1.0]), "unknown")

    # Boolean reference_eligible carries no radian units, and insufficient
    # snow-free pixels preserve the actual eligible pixel count
    obs = xr.DataArray([0.4, 0.6], dims=("station",), attrs=_PHASE_ATTRS)
    exp = xr.DataArray([0.1, 0.2], dims=("station",), attrs=_PHASE_ATTRS)
    est = estimate_reference_offset(
        obs, exp, xr.DataArray([1.0, 1.0], dims=("station",))
    )
    assert "units" not in est.reference_eligible.attrs

    pair = xr.Dataset(
        {"phase": _grid(np.ones((2, 3)), _PHASE_ATTRS)}, attrs=_PHASE_ATTRS
    )
    two_pixels = xr.DataArray(
        [[True, True, False], [False, False, False]], dims=("y", "x"), coords=_GRID
    )
    insuff = reference_to_snow_free_mask(pair, two_pixels, min_pixels=5)
    assert insuff.reference_total_weight.attrs["units"] == "1"
    assert int(insuff.reference_eligible_count.item()) == 2
    assert insuff.attrs["phase_reference_eligible_count"] == 2
    assert insuff.attrs["snow_free_pixel_count"] == 2

    # Missing pyproj/rasterio cites SnowIn's 'geometry' extra
    monkeypatch.setattr(
        ref_spatial,
        "import_module",
        lambda _name: (_ for _ in ()).throw(ImportError("missing")),
    )
    with pytest.raises(ImportError, match="'geometry' extra"):
        ref_spatial._transform_lonlat_to_pair_xy(
            np.array([-106.0]), np.array([39.0]), 32613
        )
