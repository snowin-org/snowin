"""Private shared incidence kernel and Dask execution helpers for geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .._precision import SCIENCE_FLOAT_DTYPE

_WGS84_A_M = 6_378_137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)
_NON_NADIR_HORIZ_SQ_EPS = 1e-12
_MAX_EXACT_JACOBIAN_AXIS = 65
_POLE_EXACT_LAT_DEG = 88.0


def _normalize_geometry_chunks(
    geometry_chunks: int | tuple[int, int], shape: tuple[int, int]
) -> tuple[int, int]:
    """Validate a two-dimensional chunk shape for chunked geometry work."""
    if isinstance(geometry_chunks, bool):
        raise TypeError("geometry_chunks must be an integer or a (y, x) pair")
    if isinstance(geometry_chunks, int):
        chunks = (geometry_chunks, geometry_chunks)
    elif isinstance(geometry_chunks, tuple) and len(geometry_chunks) == 2:
        chunks = geometry_chunks
    else:
        raise TypeError("geometry_chunks must be an integer or a (y, x) pair")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in chunks):
        raise TypeError("geometry_chunks values must be positive integers")
    if any(value <= 0 for value in chunks):
        raise ValueError("geometry_chunks values must be positive integers")
    return tuple(min(value, size) for value, size in zip(chunks, shape))


def _require_scipy_interpolator(
    message: str = (
        "Local-incidence and radar-grid geometry require SnowIn's optional "
        "'geometry' extra (scipy)"
    ),
):
    try:
        from scipy.interpolate import RegularGridInterpolator
    except ImportError as exc:
        raise ImportError(message) from exc
    return RegularGridInterpolator


def _build_los_interpolators(
    sorted_height: np.ndarray,
    sorted_y: np.ndarray,
    sorted_x: np.ndarray,
    arrays: tuple[np.ndarray, ...],
):
    """Build reusable SciPy interpolators inside one Dask graph task."""
    interpolator_cls = _require_scipy_interpolator()

    return tuple(
        interpolator_cls(
            (sorted_height, sorted_y, sorted_x),
            values,
            bounds_error=False,
            fill_value=np.nan,
        )
        for values in arrays
    )


def _compute_enu_jacobian_points(
    x_2d: np.ndarray,
    y_2d: np.ndarray,
    *,
    epsg_code: int,
    step_x: float,
    step_y: float,
) -> tuple[np.ndarray, float]:
    """Evaluate inverse-transpose ENU Jacobian and WGS84 curvature on (y, x).

    Transforms projected-grid coordinates to WGS84 geodetic coordinates via
    ``rasterio.warp.transform`` using a centered 5-point stencil and projects
    ellipsoidal ECEF displacements onto the local geographic East-North basis.
    Returns ``(fields, max_abs_lat_deg)`` where ``fields`` has shape
    ``(6, ny, nx)`` containing ``(inv_e_x, inv_e_y, inv_n_x, inv_n_y, inv_N,
    inv_M)`` so that::

        dz/dE = (inv_e_x * dz/dx + inv_e_y * dz/dy) / (1 + h * inv_N)
        dz/dN = (inv_n_x * dz/dx + inv_n_y * dz/dy) / (1 + h * inv_M)
    """
    from rasterio.crs import CRS
    from rasterio.warp import transform

    shape = x_2d.shape
    x0 = np.asarray(x_2d, dtype=np.float64).ravel()
    y0 = np.asarray(y_2d, dtype=np.float64).ravel()
    n = x0.size

    all_x = np.concatenate((x0, x0 + step_x, x0 - step_x, x0, x0))
    all_y = np.concatenate((y0, y0, y0, y0 + step_y, y0 - step_y))
    lon_deg, lat_deg = transform(
        CRS.from_epsg(int(epsg_code)),
        CRS.from_epsg(4326),
        all_x,
        all_y,
    )
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))

    with np.errstate(invalid="ignore"):
        sin_lat = np.sin(lat)
        cos_lat = np.cos(lat)
        sin_lon = np.sin(lon)
        cos_lon = np.cos(lon)
        denom_sq = 1.0 - _WGS84_E2 * sin_lat**2
        prime_vertical = _WGS84_A_M / np.sqrt(denom_sq)

    ecef_x = prime_vertical * cos_lat * cos_lon
    ecef_y = prime_vertical * cos_lat * sin_lon
    ecef_z = prime_vertical * (1.0 - _WGS84_E2) * sin_lat

    lon0 = lon[:n]
    lat0 = lat[:n]
    slon0 = np.sin(lon0)
    clon0 = np.cos(lon0)
    slat0 = np.sin(lat0)
    clat0 = np.cos(lat0)
    n0 = prime_vertical[:n]
    m0 = _WGS84_A_M * (1.0 - _WGS84_E2) / (denom_sq[:n] ** 1.5)

    # Local geographic ENU East and North unit vectors in ECEF at each center.
    e_x = -slon0
    e_y = clon0
    n_x = -slat0 * clon0
    n_y = -slat0 * slon0
    n_z = clat0

    inv_2dx = 0.5 / step_x
    inv_2dy = 0.5 / step_y
    dxx = (ecef_x[n : 2 * n] - ecef_x[2 * n : 3 * n]) * inv_2dx
    dyx = (ecef_y[n : 2 * n] - ecef_y[2 * n : 3 * n]) * inv_2dx
    dzx = (ecef_z[n : 2 * n] - ecef_z[2 * n : 3 * n]) * inv_2dx

    dxy = (ecef_x[3 * n : 4 * n] - ecef_x[4 * n : 5 * n]) * inv_2dy
    dyy = (ecef_y[3 * n : 4 * n] - ecef_y[4 * n : 5 * n]) * inv_2dy
    dzy = (ecef_z[3 * n : 4 * n] - ecef_z[4 * n : 5 * n]) * inv_2dy

    j_ex = dxx * e_x + dyx * e_y
    j_nx = dxx * n_x + dyx * n_y + dzx * n_z
    j_ey = dxy * e_x + dyy * e_y
    j_ny = dxy * n_x + dyy * n_y + dzy * n_z

    det = j_ex * j_ny - j_ey * j_nx
    valid = (
        np.isfinite(det)
        & (np.abs(det) > 1e-12)
        & np.isfinite(clat0)
        & (np.abs(clat0) > 1e-12)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        inv_e_x = np.where(valid, j_ny / det, np.nan)
        inv_e_y = np.where(valid, -j_nx / det, np.nan)
        inv_n_x = np.where(valid, -j_ey / det, np.nan)
        inv_n_y = np.where(valid, j_ex / det, np.nan)
        inv_n = np.where(valid, 1.0 / n0, np.nan)
        inv_m = np.where(valid, 1.0 / m0, np.nan)

    fields = np.stack(
        (inv_e_x, inv_e_y, inv_n_x, inv_n_y, inv_n, inv_m), axis=0
    ).reshape(6, *shape)
    finite_lat = np.abs(np.rad2deg(lat0[np.isfinite(lat0)]))
    max_abs_lat_deg = float(np.max(finite_lat)) if finite_lat.size else 0.0
    return fields, max_abs_lat_deg


def _bilinear_axis_weights(
    axis_asc: np.ndarray, coords: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return lower/upper indices and linear weights along a sorted 1-D axis."""
    if axis_asc.size == 1:
        idx = np.zeros(coords.size, dtype=int)
        return idx, idx, np.zeros(coords.size, dtype=np.float64)
    right = np.clip(
        np.searchsorted(axis_asc, coords, side="right"), 1, axis_asc.size - 1
    )
    left = right - 1
    denom = axis_asc[right] - axis_asc[left]
    with np.errstate(invalid="ignore", divide="ignore"):
        weight = np.where(denom != 0.0, (coords - axis_asc[left]) / denom, 0.0)
    return left, right, np.clip(weight, 0.0, 1.0)


@dataclass(frozen=True)
class _EnuJacobian:
    """Compact projected-grid -> local geographic ENU gradient operator."""

    y_asc: np.ndarray | None = None
    x_asc: np.ndarray | None = None
    fields: np.ndarray | None = None
    exact_per_block: bool = False
    epsg_code: int | None = None
    step_x: float = 1.0
    step_y: float = 1.0

    def evaluate(self, y_block: np.ndarray, x_block: np.ndarray) -> np.ndarray:
        """Evaluate the 6 ENU operator fields onto a 2-D ``(y_block, x_block)``."""
        if self.exact_per_block:
            assert self.epsg_code is not None
            xx, yy = np.meshgrid(x_block, y_block)
            fields, _ = _compute_enu_jacobian_points(
                xx,
                yy,
                epsg_code=self.epsg_code,
                step_x=self.step_x,
                step_y=self.step_y,
            )
            return fields

        assert self.y_asc is not None
        assert self.x_asc is not None
        assert self.fields is not None
        iy0, iy1, wy = _bilinear_axis_weights(self.y_asc, y_block)
        ix0, ix1, wx = _bilinear_axis_weights(self.x_asc, x_block)
        wy_3d = wy[None, :, None]
        wx_3d = wx[None, None, :]
        w00 = (1.0 - wy_3d) * (1.0 - wx_3d)
        w01 = (1.0 - wy_3d) * wx_3d
        w10 = wy_3d * (1.0 - wx_3d)
        w11 = wy_3d * wx_3d
        f00 = self.fields[:, iy0, :][:, :, ix0]
        f01 = self.fields[:, iy0, :][:, :, ix1]
        f10 = self.fields[:, iy1, :][:, :, ix0]
        f11 = self.fields[:, iy1, :][:, :, ix1]
        # Guard zero weights so 0.0 * NaN at an adjacent singular/polar node
        # cannot poison exact valid table nodes.
        return (
            np.where(w00 == 0.0, 0.0, w00 * f00)
            + np.where(w01 == 0.0, 0.0, w01 * f01)
            + np.where(w10 == 0.0, 0.0, w10 * f10)
            + np.where(w11 == 0.0, 0.0, w11 * f11)
        )


def _build_enu_jacobian(
    x: np.ndarray,
    y: np.ndarray,
    *,
    dx: float,
    dy: float,
    epsg_code: int | None,
) -> _EnuJacobian | None:
    """Build a projected-to-ENU gradient operator for the DEM grid."""
    if epsg_code is None:
        return None
    step_x = min(max(1.0, abs(float(dx))), 100.0)
    step_y = min(max(1.0, abs(float(dy))), 100.0)
    subsampled = x.size > _MAX_EXACT_JACOBIAN_AXIS or y.size > _MAX_EXACT_JACOBIAN_AXIS
    if subsampled:
        ix = np.unique(
            np.linspace(0, x.size - 1, min(x.size, _MAX_EXACT_JACOBIAN_AXIS), dtype=int)
        )
        iy = np.unique(
            np.linspace(0, y.size - 1, min(y.size, _MAX_EXACT_JACOBIAN_AXIS), dtype=int)
        )
        xs = x[ix]
        ys = y[iy]
    else:
        xs = x
        ys = y

    xx, yy = np.meshgrid(xs, ys)
    fields, max_abs_lat_deg = _compute_enu_jacobian_points(
        xx,
        yy,
        epsg_code=int(epsg_code),
        step_x=step_x,
        step_y=step_y,
    )
    if subsampled and max_abs_lat_deg > _POLE_EXACT_LAT_DEG:
        return _EnuJacobian(
            exact_per_block=True,
            epsg_code=int(epsg_code),
            step_x=step_x,
            step_y=step_y,
        )

    y_asc = ys
    x_asc = xs
    if y_asc.size > 1 and y_asc[1] < y_asc[0]:
        y_asc = y_asc[::-1].copy()
        fields = fields[:, ::-1, :]
    if x_asc.size > 1 and x_asc[1] < x_asc[0]:
        x_asc = x_asc[::-1].copy()
        fields = fields[:, :, ::-1]
    return _EnuJacobian(
        y_asc=np.ascontiguousarray(y_asc, dtype=np.float64),
        x_asc=np.ascontiguousarray(x_asc, dtype=np.float64),
        fields=np.ascontiguousarray(fields, dtype=np.float64),
    )


def _block_gradients(
    elevation_block: np.ndarray, *, dy: float, dx: float
) -> np.ndarray:
    """Compute projected-grid DEM gradients ``(dz/dy, dz/dx)`` on one block."""
    dz_dy, dz_dx = np.gradient(elevation_block, dy, dx)
    return np.stack((dz_dy, dz_dx), axis=0)


def _compute_incidence_block(
    elevation: np.ndarray,
    gradients: np.ndarray,
    y_block: np.ndarray,
    x_block: np.ndarray,
    enu_jacobian: _EnuJacobian | None,
    interpolators,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate local incidence, active layover mask, and slope cosine on one block.

    Shared verbatim by both eager and blockwise-Dask execution paths so their
    numerical results remain identical across chunk boundaries.
    """
    grad_y = gradients[0]
    grad_x = gradients[1]
    if enu_jacobian is None:
        dz_de = grad_x
        dz_dn = grad_y
    else:
        jac = enu_jacobian.evaluate(y_block, x_block)
        scale_e = 1.0 + elevation * jac[4]
        scale_n = 1.0 + elevation * jac[5]
        valid_scale = (
            np.isfinite(scale_e)
            & np.isfinite(scale_n)
            & (scale_e > 0.0)
            & (scale_n > 0.0)
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            dz_de = np.where(
                valid_scale, (jac[0] * grad_x + jac[1] * grad_y) / scale_e, np.nan
            )
            dz_dn = np.where(
                valid_scale, (jac[2] * grad_x + jac[3] * grad_y) / scale_n, np.nan
            )

    valid_normal = np.isfinite(elevation) & np.isfinite(dz_de) & np.isfinite(dz_dn)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        mag = np.hypot(np.hypot(dz_de, dz_dn), 1.0)
        inv_mag = np.where(valid_normal, 1.0 / mag, np.nan)
        n_e = -dz_de * inv_mag
        n_n = -dz_dn * inv_mag
        n_u = inv_mag
    slope_cos = n_u.astype(SCIENCE_FLOAT_DTYPE)

    yy, xx = np.meshgrid(y_block, x_block, indexing="ij")
    points = np.column_stack((elevation.ravel(), yy.ravel(), xx.ravel()))
    u_e = interpolators[0](points).reshape(elevation.shape)
    u_n = interpolators[1](points).reshape(elevation.shape)
    u_u = interpolators[2](points).reshape(elevation.shape)

    u_mag = np.sqrt(u_e**2 + u_n**2 + u_u**2)
    valid_los = (
        np.isfinite(u_e)
        & np.isfinite(u_n)
        & np.isfinite(u_u)
        & np.isfinite(u_mag)
        & (u_mag > 0.0)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        u_e = np.where(valid_los, u_e / u_mag, np.nan)
        u_n = np.where(valid_los, u_n / u_mag, np.nan)
        u_u = np.where(valid_los, u_u / u_mag, np.nan)

    valid_vectors = valid_normal & valid_los & (u_u > 0.0)
    u_horiz_sq = u_e**2 + u_n**2
    layover_disc = u_horiz_sq * n_u - u_u * (u_e * n_e + u_n * n_n)
    # Scale-invariant tolerance 1e-12 * u_horiz_sq * n_u catches exact critical
    # layover (beta == theta_el) across float64 gradient rounding without
    # flagging flat, foreshortened, or steep pure cross-range terrain.
    is_layover = (
        valid_vectors
        & (u_horiz_sq > _NON_NADIR_HORIZ_SQ_EPS)
        & (layover_disc <= 1e-12 * u_horiz_sq * n_u)
    )

    with np.errstate(invalid="ignore", divide="ignore"):
        dot = np.clip(u_e * n_e + u_n * n_n + u_u * n_u, -1.0, 1.0)
        valid_angle = valid_vectors & (~is_layover) & (dot > 0.0)
        angle = np.where(valid_angle, np.arccos(dot), np.nan)

    angle_f32 = angle.astype(SCIENCE_FLOAT_DTYPE)
    angle_out = np.where(
        np.isfinite(angle_f32) & (angle_f32 >= 0.0) & (angle_f32 < math.pi / 2.0),
        angle_f32,
        np.nan,
    ).astype(SCIENCE_FLOAT_DTYPE)
    return angle_out, np.asarray(is_layover, dtype=bool), slope_cos


def _select_tuple_item(bundle: tuple[np.ndarray, ...], index: int) -> np.ndarray:
    return bundle[index]


def _dask_incidence_outputs(
    elevation,
    x: np.ndarray,
    y: np.ndarray,
    *,
    dx: float,
    dy: float,
    chunk_shape: tuple[int, int],
    sorted_height: np.ndarray,
    sorted_y: np.ndarray,
    sorted_x: np.ndarray,
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    enu_jacobian: _EnuJacobian | None,
    include_terrain_geometry: bool = False,
):
    """Build blockwise Dask incidence (and optional layover / slope cosine) arrays."""
    _require_scipy_interpolator(
        "Local-incidence geometry requires SnowIn's optional 'geometry' extra (scipy)"
    )
    try:
        import dask.array as da
        from dask import delayed
    except ImportError as exc:
        raise ImportError(
            "geometry_chunks requires optional Dask; install SnowIn with the "
            "'dask' extra or omit geometry_chunks"
        ) from exc

    if isinstance(elevation, da.Array):
        elev_dask = elevation.astype(np.float64).rechunk(chunk_shape)
    else:
        elev_dask = da.from_array(
            np.asarray(elevation, dtype=np.float64), chunks=chunk_shape
        )

    # boundary="none" preserves exact one-sided global boundary gradients while
    # exchanging a 1-cell halo across interior chunk boundaries.
    gradients_dask = elev_dask.map_overlap(
        _block_gradients,
        depth={0: 1, 1: 1},
        boundary="none",
        trim=True,
        new_axis=0,
        chunks=(2, *elev_dask.chunks),
        dtype=np.float64,
        dy=dy,
        dx=dx,
    )

    interpolators = delayed(_build_los_interpolators)(
        sorted_height, sorted_y, sorted_x, arrays
    )
    elev_blocks = elev_dask.to_delayed()
    grad_blocks = gradients_dask.to_delayed()
    row_offsets = np.cumsum((0, *elev_dask.chunks[0]))
    col_offsets = np.cumsum((0, *elev_dask.chunks[1]))

    inc_rows = []
    layover_rows = []
    slope_rows = []
    for row_idx in range(len(elev_dask.chunks[0])):
        row_start = int(row_offsets[row_idx])
        row_end = int(row_offsets[row_idx + 1])
        inc_cols = []
        layover_cols = []
        slope_cols = []
        for col_idx in range(len(elev_dask.chunks[1])):
            col_start = int(col_offsets[col_idx])
            col_end = int(col_offsets[col_idx + 1])
            block_shape = (row_end - row_start, col_end - col_start)
            bundle = delayed(_compute_incidence_block)(
                elev_blocks[row_idx, col_idx],
                grad_blocks[0, row_idx, col_idx],
                y[row_start:row_end],
                x[col_start:col_end],
                enu_jacobian,
                interpolators,
            )
            inc_cols.append(
                da.from_delayed(
                    delayed(_select_tuple_item)(bundle, 0),
                    shape=block_shape,
                    dtype=SCIENCE_FLOAT_DTYPE,
                )
            )
            if include_terrain_geometry:
                layover_cols.append(
                    da.from_delayed(
                        delayed(_select_tuple_item)(bundle, 1),
                        shape=block_shape,
                        dtype=bool,
                    )
                )
                slope_cols.append(
                    da.from_delayed(
                        delayed(_select_tuple_item)(bundle, 2),
                        shape=block_shape,
                        dtype=SCIENCE_FLOAT_DTYPE,
                    )
                )
        inc_rows.append(da.concatenate(inc_cols, axis=1))
        if include_terrain_geometry:
            layover_rows.append(da.concatenate(layover_cols, axis=1))
            slope_rows.append(da.concatenate(slope_cols, axis=1))

    inc_dask = da.concatenate(inc_rows, axis=0)
    if not include_terrain_geometry:
        return inc_dask, None, None
    return (
        inc_dask,
        da.concatenate(layover_rows, axis=0),
        da.concatenate(slope_rows, axis=0),
    )


def _interpolate_scalar_3d_block(
    elevation: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    interpolators,
) -> np.ndarray:
    """Evaluate one 3-D radar-grid scalar chunk onto DEM elevation."""
    yy, xx = np.meshgrid(y, x, indexing="ij")
    points = np.column_stack((elevation.ravel(), yy.ravel(), xx.ravel()))
    values = interpolators[0](points).reshape(elevation.shape)
    return values.astype(SCIENCE_FLOAT_DTYPE)


def _dask_scalar_3d_array(
    elevation,
    x: np.ndarray,
    y: np.ndarray,
    *,
    chunk_shape: tuple[int, int],
    sorted_height: np.ndarray,
    sorted_y: np.ndarray,
    sorted_x: np.ndarray,
    values: np.ndarray,
):
    """Build a chunked Dask array interpolating a 3-D radar grid onto a DEM."""
    _require_scipy_interpolator(
        "Radar-grid interpolation requires SnowIn's optional 'geometry' extra (scipy)"
    )
    try:
        import dask.array as da
        from dask import delayed
    except ImportError as exc:
        raise ImportError(
            "geometry_chunks requires optional Dask; install SnowIn with the "
            "'dask' extra or omit geometry_chunks"
        ) from exc

    if isinstance(elevation, da.Array):
        elev_dask = elevation.astype(np.float64).rechunk(chunk_shape)
    else:
        elev_dask = da.from_array(
            np.asarray(elevation, dtype=np.float64), chunks=chunk_shape
        )

    interpolators = delayed(_build_los_interpolators)(
        sorted_height, sorted_y, sorted_x, (values,)
    )
    elev_blocks = elev_dask.to_delayed()
    row_offsets = np.cumsum((0, *elev_dask.chunks[0]))
    col_offsets = np.cumsum((0, *elev_dask.chunks[1]))

    row_arrays = []
    for row_idx in range(len(elev_dask.chunks[0])):
        row_start = int(row_offsets[row_idx])
        row_end = int(row_offsets[row_idx + 1])
        column_arrays = []
        for col_idx in range(len(elev_dask.chunks[1])):
            col_start = int(col_offsets[col_idx])
            col_end = int(col_offsets[col_idx + 1])
            chunk = delayed(_interpolate_scalar_3d_block)(
                elev_blocks[row_idx, col_idx],
                y[row_start:row_end],
                x[col_start:col_end],
                interpolators,
            )
            column_arrays.append(
                da.from_delayed(
                    chunk,
                    shape=(row_end - row_start, col_end - col_start),
                    dtype=SCIENCE_FLOAT_DTYPE,
                )
            )
        row_arrays.append(da.concatenate(column_arrays, axis=1))
    return da.concatenate(row_arrays, axis=0)
