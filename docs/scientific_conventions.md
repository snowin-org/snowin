# Scientific conventions

This page states SnowIn's phase and dSWE signs, required units, grid behavior,
and temporal direction. SnowIn raises an error when a required scientific
convention is missing or unsupported.

## Numerical precision

SnowIn uses Float32 (`np.float32`) for floating-point scientific arrays and
numerical science outputs, including phase, correction screens, incidence
rasters, reference contributors and offsets, density arrays, and pairwise and
cumulative dSWE. Scientific boundaries convert caller-supplied Float64 science
arrays to Float32 while preserving dimensions, coordinates, attributes,
missing values, and Dask laziness. Reference estimation still computes its
documented scalar reduction.

This matches common SAR product storage and gives a consistent numerical
contract. Conversion rounds numerical representations; it does not create or
remove physical measurement information. Scientific range validators re-check
domain bounds after casting to `Float32` (catching values that overflow to
`±Inf`, underflow to `0`, or round up to exclusive upper bounds such as `pi/2`
or `917 kg m-3` identically across eager and Dask paths), and the Guneriussen
dry-snow refraction term uses its algebraically equivalent rationalized form to
prevent catastrophic `Float32` cancellation at low snow density and steep
incidence. Coordinates and indexing, CRS and affine transforms, datetimes,
integer labels and masks, boolean support, and metadata identifiers retain their
appropriate native types. Scalar metadata may remain Python scalars. Geospatial
libraries may use higher precision internally for coordinate transformations,
DEM reprojection, and LOS geometry; returned floating science rasters follow
the Float32 contract.

Users requiring a different numerical-precision policy must implement it
explicitly outside the current SnowIn contract, rather than relying on
accidental dtype promotion. This policy does not change schema 0.2, equations,
units, or phase and dSWE conventions.

## Quantities and direction

SnowIn distinguishes pairwise change from an absolute state:

```text
interferometric phase
    -> pairwise dSWE
    -> cumulative dSWE relative to an initial radar epoch
    -> absolute SWE only with an independent initial SWE condition
```

```text
phase = phi_reference - phi_secondary
dSWE = SWE_secondary - SWE_reference
temporal edge = reference -> secondary
```

Phase is in radians and dSWE is in metres. The reference and secondary names
identify the phase roles; a valid pair also has a later secondary acquisition.
Accumulation checks that edges are chronological, contiguous, and finite (or
`NaN`; `±Inf` is rejected). It does not sort edges, fill missing values, or
interpolate between acquisitions. When `include_initial_epoch=True`, the initial
epoch is masked to edge-0 support rather than emitting `0.0 m` over unsupported
pixels. Each pairwise dSWE variable must declare
`dswe_difference_definition="secondary_minus_reference"` before accumulation.
Dataset-level metadata or a schema label cannot replace this declaration.

When the source uses the known opposite definition,
`phi_secondary - phi_reference`, the adapter multiplies phase by -1 exactly once.
Delivered NISAR GUNW phase already uses the canonical definition and is retained
without inversion. Positive snow-related phase gives accumulation and negative
snow-related phase gives loss; measured phase need not be snow alone.
SnowIn raises an error if the source phase definition is missing or
unsupported; it does not infer the sign from phase values.

## Phase-to-dSWE methods

`compute_leinss_dswe()` implements the Leinss et al. (2015) approximation:

```text
dSWE = phase * wavelength_m
       / (2*pi*alpha*(1.59 + incidence_angle_rad**2.5))
```

The phase and incidence angle are in radians, wavelength is in metres, and
`alpha` is dimensionless. The empirical angle term uses radians numerically.
This is a dry-snow change retrieval, not an absolute-SWE model. Local
terrain-surface incidence is preferred; an ellipsoid-referenced angle is
identified in the output metadata.

`compute_guneriussen_dswe()` is a distinct density-dependent formulation and
requires snow density in kg m-3. `compute_oveisgharan_dswe()` and
`compute_oveisgharan_2026_dswe()` are fitted density-independent models using
published quadratic `A(theta)` polynomials (`Oveisgharan et al., 2024` and
`Oveisgharan et al., 2026, Eq. 1`) and `dSWE = phase / (-2*k_i*A(theta))`,
where `k_i = 2*pi/wavelength_m`. Matching forward functions
(`compute_leinss_phase()`, `compute_guneriussen_phase()`,
`compute_oveisgharan_phase()`, and `compute_oveisgharan_2026_phase()`) evaluate
the exact algebraic inverse (`dSWE -> phase`) in the canonical convention.
Scientific sources and implementation notes are in
[scientific sources](scientific_sources.md).

All named methods require explicit positive `wavelength_m`; the generic
science layer has no sensor registry. The NISAR adapter uses authoritative
`centerFrequency` metadata and computes wavelength as `c/f`. No method infers
angle units or phase convention from values.

## Incidence and geometry

Phase and incidence use radians. Every incidence array identifies its
reference as `local` or `ellipsoid`; one is not silently substituted for the
other. Valid retrieval incidence is finite and in `[0, pi/2)`. Local NISAR
incidence (`incidence_source="dem_local"`) transforms projected-grid DEM
gradients (in metre-based projected CRSs) into the local geographic ENU frame of
the GUNW target-to-sensor LOS vectors, accounting for map-projection meridian
convergence and anisotropic scale distortion (including UTM zone edges and Polar
Stereographic projections). Pixels in active radar layover
(`(u_E^2 + u_N^2)*n_U - u_U*(u_E*n_E + u_N*n_N) <= 0` for non-nadir LOS),
shadow, or grazing geometry are masked to `NaN` with `geometry_valid=False`.
Callers may pass `include_terrain_geometry=True` to `add_gunw_incidence()` to
also attach `layover_mask` and `terrain_slope_cos` (`cos β = n_U`); note that
local-incidence retrievals return slope-normal slab ΔSWE (`ΔSWE_⊥`), which
relates to vertical column ΔSWE via `cos β`. Product ellipsoid incidence
(`incidence_source="product_ellipsoid"`) defaults to the `heightAboveEllipsoid`
plane closest to `0 m` when `radar_cube_index` is omitted.

The geometry operation requires a caller-prepared DEM and records source and
vertical datum assumptions. GUNW radar-grid heights use the WGS84 ellipsoid;
orthometric DEMs require a declared vertical correction when strict datum
matching is requested. See [vertical datums](vertical_datums.md).

## Xarray grids and missing data

SnowIn preserves dimensions, coordinate values and order, and CRS metadata.
Retrieval functions, support composition, and temporal accumulation preserve
Dask-backed arrays where promised. They do not align or resample grids. NaN
values and unknown support remain missing; SnowIn does not replace them with
zero or assume that they are valid. Call `.compute()` when you need a lazy
result in memory.

Product, land, connected-component, geometry, reference, pairwise,
temporal-path, evaluation, snow-state, and coherence support are separate named
variables (`SUPPORT_CATEGORIES`). A combined mask is made only when the caller
names the support variables to combine. The NISAR incidence operation records
DEM reprojection, LOS interpolation, or native incidence resampling and returns
incidence on the phase grid. Scientific functions require matching dimensions
and coordinates.

## Reference phase and correction layers

Reference estimation requires an explicit manual offset, caller-supplied
contributors, a snow-free mask, or a linear spatial/elevation ramp. Observed
phase, expected phase, and offset all use the canonical convention. For
contributor residuals `r_i = observed_i - expected_i`, the weighted offset is
`sum(w_i*r_i)/sum(w_i)`, and the referenced phase is `phase - offset`. Weighted
ramps (`estimate_reference_ramp()`) are centered on the weighted valid-pixel
centroid and report weighted RMS residuals. Contributor IDs, weights,
exclusions, eligibility, connected-component provenance (recorded without
silently dropping `cc == 0` pixels), and status remain in the returned xarray
object. Callers can compose `apply_phase_corrections()`, `reference_phase()`,
and `apply_reference_ramp()` via `phase_variable` and `output_variable`. SnowIn
does not choose stations, dates, or expected phase.

The GUNW adapter exposes ionospheric, tropospheric (`hydro_tropo`,
`wet_tropo`), and solid-Earth tide (`solid_earth_tide`) phase screens with
source metadata, but never applies them automatically. All except the tide
screen carry canonical `phase_difference_definition`; the tide screen is
delivered with the opposite sign, so removing the tide requires `'add'`. Callers who apply correction screens (via
`apply_phase_corrections()` or custom xarray algebra) must declare explicit
`'subtract'` or `'add'` operations, radian units, finite values, and DEM-based
alignment for 3-D radar-grid screens.

See the [phase sign audit](scientific_sources.md#phase-sign-audit) for source
evidence and the [migration guide](phase_migration.md) for schema 0.1 inputs.
