"""Private Dask execution helpers for opt-in geometry and radar-grid chunking."""

from __future__ import annotations

import math

import numpy as np

from .._precision import SCIENCE_FLOAT_DTYPE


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


def _block_normals(elevation_block: np.ndarray, *, dy: float, dx: float) -> np.ndarray:
    """Compute unit terrain normal components (3, ny, nx) on one overlapped block."""
    dz_dy, dz_dx = np.gradient(elevation_block, dy, dx)
    nx = -dz_dx
    ny = -dz_dy
    nz = np.ones_like(elevation_block)
    magnitude = np.sqrt(nx**2 + ny**2 + nz**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        nx = nx / magnitude
        ny = ny / magnitude
        nz = nz / magnitude
    return np.stack((nx, ny, nz), axis=0)


def _interpolate_incidence_block(
    elevation: np.ndarray,
    normals: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    interpolators,
) -> np.ndarray:
    """Evaluate one incidence chunk for blockwise Dask geometry."""
    yy, xx = np.meshgrid(y, x, indexing="ij")
    points = np.column_stack((elevation.ravel(), yy.ravel(), xx.ravel()))
    interpolated = [interpolator(points) for interpolator in interpolators]
    with np.errstate(invalid="ignore", divide="ignore"):
        dot = np.clip(
            interpolated[0].reshape(elevation.shape) * normals[0]
            + interpolated[1].reshape(elevation.shape) * normals[1]
            + interpolated[2].reshape(elevation.shape) * normals[2],
            -1.0,
            1.0,
        )
        angle = np.where(dot > 0.0, np.arccos(dot), np.nan)
    angle_f32 = angle.astype(SCIENCE_FLOAT_DTYPE)
    return np.where(angle_f32 >= math.pi / 2.0, np.nan, angle_f32).astype(
        SCIENCE_FLOAT_DTYPE
    )


def _dask_incidence_array(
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
):
    """Build a blockwise Dask incidence array with overlapped terrain normals."""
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
    normals_dask = elev_dask.map_overlap(
        _block_normals,
        depth={0: 1, 1: 1},
        boundary="none",
        trim=True,
        new_axis=0,
        chunks=(3, *elev_dask.chunks),
        dtype=np.float64,
        dy=dy,
        dx=dx,
    )

    interpolators = delayed(_build_los_interpolators)(
        sorted_height, sorted_y, sorted_x, arrays
    )
    elev_blocks = elev_dask.to_delayed()
    norm_blocks = normals_dask.to_delayed()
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
            chunk = delayed(_interpolate_incidence_block)(
                elev_blocks[row_idx, col_idx],
                norm_blocks[0, row_idx, col_idx],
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
