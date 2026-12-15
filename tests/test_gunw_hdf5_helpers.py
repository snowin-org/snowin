import numpy as np
import pytest

from snowin.io._nisar_hdf5 import (
    _read_radar_grid_incidence,
    _read_radar_los,
    decode_hdf5_scalar,
    read_attrs_hdf5,
    read_scalar_hdf5,
)


def test_decode_hdf5_scalar_values():
    assert decode_hdf5_scalar(np.asarray(b"snow")) == "snow"
    assert decode_hdf5_scalar(np.array([b"a", b"b"])) == ["a", "b"]
    assert decode_hdf5_scalar(np.float32(2.5)) == pytest.approx(2.5)


def test_read_radar_los_reports_nisar_extra_when_h5py_missing(monkeypatch, tmp_path):
    import snowin.io._nisar_hdf5 as nisar_hdf5

    monkeypatch.setattr(
        nisar_hdf5,
        "import_module",
        lambda _name: (_ for _ in ()).throw(ImportError("No module named 'h5py'")),
    )
    with pytest.raises(ImportError, match="'nisar' extra"):
        _read_radar_los(tmp_path / "missing.h5")


def test_hdf5_scalar_and_attribute_readers(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "metadata.h5"
    with h5py.File(path, "w") as h5:
        variable = h5.create_dataset("track", data=np.int32(42))
        variable.attrs["label"] = np.bytes_(b"track-number")
        h5.create_dataset("name", data=np.bytes_(b"synthetic-granule"))

    assert read_scalar_hdf5(path, "name") == "synthetic-granule"
    assert read_scalar_hdf5(path, "missing") is None
    assert read_attrs_hdf5(path, "track") == {"label": "track-number"}
    assert read_attrs_hdf5(path, "missing") == {}


def test_read_radar_los_and_incidence_mask_explicit_fill_values_without_dropping_zeros(
    tmp_path,
):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "radar_fill.h5"
    with h5py.File(path, "w") as h5:
        group = h5.create_group("/science/LSAR/GUNW/metadata/radarGrid")
        group.create_dataset("heightAboveEllipsoid", data=np.array([0.0, 100.0]))
        group.create_dataset("xCoordinates", data=np.array([0.0, 1.0]))
        group.create_dataset("yCoordinates", data=np.array([1.0, 0.0]))

        # User-defined HDF5 fillvalue (no _FillValue attr) on losUnitVectorX
        lx = np.full((2, 2, 2), 0.6, dtype=np.float32)
        lx[0, 0, 0] = np.float32(-9999.0)
        group.create_dataset("losUnitVectorX", data=lx, fillvalue=np.float32(-9999.0))

        # No explicit fill value on losUnitVectorY: 0.0 values must be preserved!
        group.create_dataset(
            "losUnitVectorY", data=np.zeros((2, 2, 2), dtype=np.float32)
        )

        # Explicit _FillValue attribute on incidenceAngle (non-dyadic float32 sentinel)
        inc = np.full((2, 2, 2), 35.0, dtype=np.float32)
        inc[0, 1, 1] = np.float32(-3.4e38)
        d_inc = group.create_dataset("incidenceAngle", data=inc)
        d_inc.attrs["_FillValue"] = np.float32(-3.4e38)
        d_inc.attrs["units"] = "degrees"

    # Derived los_z must propagate NaN at the masked pixel instead of raising on (-9999)^2 > 1.
    _, _, _, los_x, los_y, los_z = _read_radar_los(path)
    assert np.isnan(los_x[0, 0, 0])
    assert np.isnan(los_z[0, 0, 0])
    np.testing.assert_allclose(los_x[1, 1, 1], 0.6, atol=1e-6)
    np.testing.assert_allclose(los_y, 0.0, atol=0.0)
    np.testing.assert_allclose(los_z[1, 1, 1], 0.8, atol=1e-6)

    inc_plane, _, _, _ = _read_radar_grid_incidence(path, radar_cube_index=0)
    assert np.isnan(inc_plane[1, 1])
    np.testing.assert_allclose(inc_plane[0, 0], 35.0, atol=1e-6)


def test_read_masked_float_avoids_int_wraparound_and_rejects_inf_los_xy(tmp_path):
    h5py = pytest.importorskip("h5py")
    from snowin.io._nisar_hdf5 import _read_masked_float

    path = tmp_path / "edge_fill.h5"
    with h5py.File(path, "w") as h5:
        d_wrap = h5.create_dataset(
            "int_wrap", data=np.array([0, 31073], dtype=np.int16)
        )
        # -99999 % 65536 == 31073; must not wrap and mask valid 31073 pixels.
        d_wrap.attrs["_FillValue"] = np.int32(-99999)
        d_nan = h5.create_dataset("int_nan", data=np.array([0, 5], dtype=np.int16))
        d_nan.attrs["_FillValue"] = np.float32(np.nan)

        group = h5.create_group("/science/LSAR/GUNW/metadata/radarGrid")
        group.create_dataset("heightAboveEllipsoid", data=np.array([0.0, 100.0]))
        group.create_dataset("xCoordinates", data=np.array([0.0, 1.0]))
        group.create_dataset("yCoordinates", data=np.array([1.0, 0.0]))
        lx = np.full((2, 2, 2), 0.6, dtype=np.float32)
        lx[0, 0, 0] = np.inf
        group.create_dataset("losUnitVectorX", data=lx)
        group.create_dataset(
            "losUnitVectorY", data=np.zeros((2, 2, 2), dtype=np.float32)
        )

    with h5py.File(path, "r") as h5:
        np.testing.assert_allclose(
            _read_masked_float(h5["int_wrap"], h5py), [0.0, 31073.0]
        )
        np.testing.assert_allclose(_read_masked_float(h5["int_nan"], h5py), [0.0, 5.0])

    with pytest.raises(ValueError, match="cannot define a real unit-vector Z"):
        _read_radar_los(path)
