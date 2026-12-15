"""Tests for Step 2 core APIs: support hardening, NISAR WRS mask/attach_incidence, forward phase."""

from __future__ import annotations

import math

import numpy as np
import pytest
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st

import snowin
from snowin import (
    build_support_dataset,
    compose_support_mask,
    compute_guneriussen_dswe,
    compute_guneriussen_phase,
    compute_leinss_dswe,
    compute_leinss_phase,
    compute_oveisgharan_2026_dswe,
    compute_oveisgharan_2026_phase,
    compute_oveisgharan_dswe,
    compute_oveisgharan_phase,
    summarize_support,
)
from snowin.io import attach_incidence, decode_gunw_wrs_mask, open_gunw


def test_support_guards_reject_bare_strings_mismatched_dims_and_noncanonical():
    a = xr.DataArray(
        [[True, False]], dims=("y", "x"), coords={"y": [1.0], "x": [1.0, 2.0]}
    )
    b = xr.DataArray(
        [[True, True]], dims=("y", "x"), coords={"y": [1.0], "x": [1.0, 2.0]}
    )
    support = build_support_dataset(
        product_valid=a,
        geometry_valid=b,
        require_canonical_categories=True,
    )

    with pytest.raises(TypeError, match="sequence of support category names"):
        compose_support_mask(support, "product_valid")
    with pytest.raises(TypeError, match="sequence of support category names"):
        summarize_support(support, categories="product_valid")

    with pytest.raises(ValueError, match="SUPPORT_CATEGORIES"):
        build_support_dataset(
            custom_flag=a,
            require_canonical_categories=True,
        )

    mismatched_ds = xr.Dataset(
        {
            "product_valid": a,
            "radar_flag": xr.DataArray([[True, True]], dims=("radar_y", "radar_x")),
        }
    )
    with pytest.raises(ValueError, match="dimensions/sizes do not match"):
        compose_support_mask(mismatched_ds, ["product_valid", "radar_flag"])


def test_summarize_support_batches_dask_and_matches_eager():
    da = pytest.importorskip("dask.array")
    a = xr.DataArray(
        np.array([[1.0, 0.0], [np.nan, 1.0]], dtype=np.float32),
        dims=("y", "x"),
        coords={"y": [2.0, 1.0], "x": [1.0, 2.0]},
    )
    b = xr.DataArray(
        np.array([[True, True], [True, False]]),
        dims=("y", "x"),
        coords={"y": [2.0, 1.0], "x": [1.0, 2.0]},
    )
    eager_ds = build_support_dataset(product_valid=a, geometry_valid=b)
    lazy_ds = build_support_dataset(
        product_valid=a.chunk({"y": 1, "x": 1}),
        geometry_valid=b.chunk({"y": 1, "x": 1}),
    )
    eager_summary = summarize_support(eager_ds)
    lazy_summary = summarize_support(lazy_ds)
    xr.testing.assert_identical(lazy_summary, eager_summary)
    assert isinstance(lazy_ds.product_valid.data, da.Array)


def test_decode_gunw_wrs_mask_handles_int_float_upper_byte_and_dask():
    da = pytest.importorskip("dask.array")
    raw = xr.DataArray(
        np.array(
            [
                [11, 111, 255],
                [10, 1, 267],
                [0, 100, 121],
            ],
            dtype=np.uint16,
        ),
        dims=("y", "x"),
        coords={"y": [30.0, 20.0, 10.0], "x": [1.0, 2.0, 3.0]},
        name="mask",
    )
    pv, wm = decode_gunw_wrs_mask(raw)
    np.testing.assert_array_equal(
        pv.values,
        [
            [True, True, False],
            [False, False, True],
            [False, False, True],
        ],
    )
    np.testing.assert_array_equal(
        wm.values,
        [
            [False, True, False],
            [False, False, False],
            [False, True, True],
        ],
    )

    # Float NaN-masked variant (as returned by xarray mask_and_scale)
    float_raw = raw.astype(np.float32).where(raw != 255)
    pv_f, wm_f = decode_gunw_wrs_mask(float_raw)
    xr.testing.assert_equal(pv_f, pv)
    xr.testing.assert_equal(wm_f, wm)

    # Dask lazy variant
    lazy_raw = raw.chunk({"y": 2, "x": 2})
    pv_d, wm_d = decode_gunw_wrs_mask(lazy_raw)
    assert isinstance(pv_d.data, da.Array)
    assert isinstance(wm_d.data, da.Array)
    xr.testing.assert_equal(pv_d.compute(), pv)
    xr.testing.assert_equal(wm_d.compute(), wm)

    # Upper-byte flags (e.g., bit 24 ionosphere flag or RSLC anomaly bits) on a
    # low-byte fill pixel (255) must STILL decode as fill (not valid or water).
    upper_fill = xr.DataArray(
        np.array(
            [[(1 << 24) | 255, (1 << 8) | 255, (1 << 24) | 11, (1 << 24) | 111]],
            dtype=np.uint32,
        ),
        dims=("y", "x"),
        name="mask",
    )
    pv_u, wm_u = decode_gunw_wrs_mask(upper_fill)
    np.testing.assert_array_equal(pv_u.values, [[False, False, True, True]])
    np.testing.assert_array_equal(wm_u.values, [[False, False, False, True]])
    pv_ud, wm_ud = decode_gunw_wrs_mask(upper_fill.chunk({"x": 2}))
    xr.testing.assert_equal(pv_ud.compute(), pv_u)
    xr.testing.assert_equal(wm_ud.compute(), wm_u)

    # Negative ints fail loudly on BOTH eager and Dask (lazily on compute)
    bad = xr.DataArray(np.array([[-1, 11]], dtype=np.int16), dims=("y", "x"))
    with pytest.raises(ValueError, match="non-negative"):
        decode_gunw_wrs_mask(bad)
    pv_bad_d, _ = decode_gunw_wrs_mask(bad.chunk({"x": 1}))
    assert isinstance(pv_bad_d.data, da.Array)
    with pytest.raises(ValueError, match="non-negative"):
        pv_bad_d.compute()

    # Invalid fill_value rejected
    with pytest.raises(TypeError, match="integer in \\[0, 255\\]"):
        decode_gunw_wrs_mask(raw, fill_value=True)
    with pytest.raises(ValueError, match="integer in \\[0, 255\\]"):
        decode_gunw_wrs_mask(raw, fill_value=300)


def test_open_gunw_ingests_wrs_mask_cross_pol_and_ident_metadata(tmp_path):
    h5netcdf = pytest.importorskip("h5netcdf")
    h5py = pytest.importorskip("h5py")
    from tests.test_nisar_adapter import _write_synthetic_gunw

    path = tmp_path / "gunw_hv_mask.h5"
    _write_synthetic_gunw(h5netcdf, path, polarization="HV")

    # Add WRS mask on unwrappedInterferogram and identification metadata
    with h5py.File(path, "r+") as root:
        unw = root["science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram"]
        y_scale = unw["HV/yCoordinates"]
        x_scale = unw["HV/xCoordinates"]
        mask_ds = unw.create_dataset(
            "mask", data=np.array([[11, 111], [255, 10]], dtype=np.uint8)
        )
        mask_ds.dims[0].label = "y"
        mask_ds.dims[0].attach_scale(y_scale)
        mask_ds.dims[1].label = "x"
        mask_ds.dims[1].attach_scale(x_scale)

        ident = root["science/LSAR/identification"]
        ident.create_dataset("trackNumber", data=np.int32(120))
        ident.create_dataset("frameNumber", data=np.int32(42))
        ident.create_dataset(
            "orbitPassDirection",
            data="Ascending",
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
        ident.create_dataset(
            "lookDirection", data="Left", dtype=h5py.string_dtype(encoding="utf-8")
        )

    with open_gunw(path, polarization="HV", chunks=None, progress=False) as pair:
        assert pair.attrs["polarization"] == "HV"
        assert pair.attrs["track"] == 120
        assert pair.attrs["frame"] == 42
        assert pair.attrs["orbit_pass_direction"] == "Ascending"
        assert pair.attrs["look_direction"] == "Left"
        assert "product_valid" in pair
        assert "water_mask" in pair
        np.testing.assert_array_equal(
            pair.product_valid.values, [[True, True], [False, False]]
        )
        np.testing.assert_array_equal(
            pair.water_mask.values, [[False, True], [False, False]]
        )


def test_attach_incidence_validates_and_preserves_close_callback():
    coords = {
        "y": [20.0, 10.0],
        "x": [100.0, 110.0],
        "spatial_ref": xr.DataArray(0, attrs={"epsg_code": 32613}),
    }
    pair = xr.Dataset(
        {
            "phase": xr.DataArray(
                [[1.0, 2.0], [3.0, 4.0]],
                dims=("y", "x"),
                coords={"y": coords["y"], "x": coords["x"]},
                attrs={
                    "units": "rad",
                    "phase_difference_definition": "reference_minus_secondary",
                },
            )
        },
        coords={"spatial_ref": coords["spatial_ref"]},
        attrs={
            "snowin_data_state": "phase_normalized_product",
            "phase_difference_definition": "reference_minus_secondary",
        },
    )
    closed = []
    pair.set_close(lambda: closed.append("closed"))

    inc = xr.DataArray(
        [[math.radians(35.0), np.nan], [math.radians(40.0), math.radians(45.0)]],
        dims=("y", "x"),
        coords=coords,
        attrs={"units": "rad", "incidence_angle_reference": "local"},
    )
    ready = attach_incidence(pair, inc)
    assert "incidence_angle" not in pair  # non-mutating
    assert ready.attrs["snowin_data_state"] == "retrieval_ready_pair"
    assert ready.attrs["incidence_angle_status"] == "attached"
    assert ready.attrs["incidence_angle_reference"] == "local"
    np.testing.assert_array_equal(
        ready.geometry_valid.values, [[True, False], [True, True]]
    )
    ready.close()
    assert closed == []
    pair.close()
    assert closed == ["closed"]

    bad_crs_inc = inc.assign_coords(
        spatial_ref=xr.DataArray(0, attrs={"epsg_code": 32611})
    )
    with pytest.raises(ValueError, match="CRS mismatch"):
        attach_incidence(pair, bad_crs_inc)


def _dswe_and_inc(dswe_val: float, inc_rad: float):
    dswe = xr.DataArray(
        dswe_val,
        attrs={
            "units": "m",
            "dswe_difference_definition": "secondary_minus_reference",
        },
    )
    inc = xr.DataArray(
        inc_rad,
        attrs={"units": "rad", "incidence_angle_reference": "local"},
    )
    return dswe, inc


def test_forward_phase_models_exported_and_match_analytical_equations():
    assert snowin.compute_leinss_phase is compute_leinss_phase
    assert snowin.compute_guneriussen_phase is compute_guneriussen_phase
    assert snowin.compute_oveisgharan_phase is compute_oveisgharan_phase
    assert snowin.compute_oveisgharan_2026_dswe is compute_oveisgharan_2026_dswe
    assert snowin.compute_oveisgharan_2026_phase is compute_oveisgharan_2026_phase

    dswe_val = 0.08
    theta = math.radians(38.0)
    lam = 0.2384
    dswe, inc = _dswe_and_inc(dswe_val, theta)

    phi_l = compute_leinss_phase(dswe, inc, wavelength_m=lam, alpha=1.0)
    expected_l = dswe_val * 2.0 * math.pi * (1.59 + theta**2.5) / lam
    assert phi_l.item() == pytest.approx(expected_l, rel=1e-6)
    assert phi_l.attrs["units"] == "rad"
    assert phi_l.attrs["phase_difference_definition"] == "reference_minus_secondary"

    phi_g = compute_guneriussen_phase(
        dswe, inc, snow_density_kg_m3=300.0, wavelength_m=lam
    )
    eps = 1.0 + 1.6 * 0.3 + 1.8 * (0.3**3)
    expected_g = (
        -2.0
        * (2.0 * math.pi / lam)
        * (math.cos(theta) - math.sqrt(eps - math.sin(theta) ** 2))
        * (dswe_val * 1000.0 / 300.0)
    )
    assert phi_g.item() == pytest.approx(expected_g, rel=1e-6)

    phi_o = compute_oveisgharan_phase(dswe, inc, wavelength_m=lam)
    a_theta = -0.6784 * theta**2 + 0.2899 * theta - 0.8473
    expected_o = -2.0 * (2.0 * math.pi / lam) * a_theta * dswe_val
    assert phi_o.item() == pytest.approx(expected_o, rel=1e-6)

    phi_o26 = compute_oveisgharan_2026_phase(dswe, inc, wavelength_m=lam)
    a_theta_26 = -0.3385 * theta**2 + 0.0486 * theta - 0.8647
    expected_o26 = -2.0 * (2.0 * math.pi / lam) * a_theta_26 * dswe_val
    assert phi_o26.item() == pytest.approx(expected_o26, rel=1e-6)
    assert phi_o26.attrs["retrieval_method"] == "oveisgharan_2026"
    dswe_o26 = compute_oveisgharan_2026_dswe(phi_o26, inc, wavelength_m=lam)
    assert dswe_o26.item() == pytest.approx(dswe_val, rel=1e-6)
    assert dswe_o26.attrs["retrieval_method"] == "oveisgharan_2026"

    # Validation checks
    bad_dswe = dswe.copy()
    bad_dswe.attrs.pop("dswe_difference_definition")
    with pytest.raises(ValueError, match="dswe_difference_definition"):
        compute_leinss_phase(bad_dswe, inc, wavelength_m=lam)


@settings(max_examples=40, derandomize=True)
@given(
    dswe_val=st.floats(
        min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False
    ),
    theta=st.floats(
        min_value=0.0, max_value=1.4, allow_nan=False, allow_infinity=False
    ),
    wavelength=st.floats(
        min_value=0.03, max_value=0.30, allow_nan=False, allow_infinity=False
    ),
    density=st.floats(
        min_value=50.0, max_value=700.0, allow_nan=False, allow_infinity=False
    ),
)
def test_forward_inverse_roundtrip_all_models(dswe_val, theta, wavelength, density):
    dswe, inc = _dswe_and_inc(dswe_val, theta)

    # Leinss round-trip
    phi_l = compute_leinss_phase(dswe, inc, wavelength_m=wavelength)
    back_l = compute_leinss_dswe(phi_l, inc, wavelength_m=wavelength)
    assert back_l.item() == pytest.approx(dswe_val, rel=1e-5, abs=1e-6)

    # Guneriussen round-trip across all permittivity models
    for model in ("guneriussen2001", "webb2021", "maetzler"):
        phi_g = compute_guneriussen_phase(
            dswe,
            inc,
            snow_density_kg_m3=density,
            wavelength_m=wavelength,
            permittivity_model=model,
        )
        back_g = compute_guneriussen_dswe(
            phi_g,
            inc,
            snow_density_kg_m3=density,
            wavelength_m=wavelength,
            permittivity_model=model,
        )
        assert back_g.item() == pytest.approx(dswe_val, rel=1e-5, abs=1e-6)

    # Oveisgharan 2024 & 2026 round-trips
    phi_o = compute_oveisgharan_phase(dswe, inc, wavelength_m=wavelength)
    back_o = compute_oveisgharan_dswe(phi_o, inc, wavelength_m=wavelength)
    assert back_o.item() == pytest.approx(dswe_val, rel=1e-5, abs=1e-6)

    phi_o26 = compute_oveisgharan_2026_phase(dswe, inc, wavelength_m=wavelength)
    back_o26 = compute_oveisgharan_2026_dswe(phi_o26, inc, wavelength_m=wavelength)
    assert back_o26.item() == pytest.approx(dswe_val, rel=1e-5, abs=1e-6)
