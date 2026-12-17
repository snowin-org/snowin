# Changelog

## 0.1.0 (2026-12-17)

Initial tagged release of SnowIn: xarray-native phase-to-dSWE retrieval and
forward dry-snow phase models, explicit atmospheric/ionospheric/solid-Earth-tide
phase-screen corrections, auditable phase referencing and weighted ramps, named
support layers, directed chronological dSWE accumulation, and NISAR L2 GUNW
ingestion with ENU terrain-local incidence geometry. Pair Datasets use layout
schema version `0.2` and canonical `Float32` science arrays.

### Pre-release module cleanup and internal simplification

- Move non-I/O pair Dataset builder and phase-sign normalization from
  `snowin.io.phase_normalization` to `snowin.pair_builder` (preserving the
  `snowin.io` re-export of `normalize_gunw_pair` and its convention constants).
- Rename `snowin.reference` to `snowin.phase_reference` to avoid ambiguity with
  general reference modules and reference-vs-secondary InSAR acquisition roles
  (top-level exports such as `snowin.reference_phase` are unchanged).
- Flatten and slim `snowin.quality.support` into `snowin.support`, dropping the
  single-file `quality/` subpackage, short-circuiting boolean layer validation,
  and streamlining the README example to compose masks directly from `pair`.
- Deduplicate shared alignment, EPSG, unit, spatial-ref, connected-component
  provenance, and Dask blockwise helpers across `_validation.py`, `io/`,
  `corrections/`, `phase_reference/`, `snow/`, and `temporal.py`, and decompose
  monolithic orchestration functions in `io/nisar_product.py` and
  `corrections/atmosphere.py` for scannability.
- Document ISCE3 source verification for the `ionosphere` screen sign
  (`"subtract"`) alongside tropospheric (`"subtract"`) and solid-Earth tide
  (`"add"`) screens in `docs/scientific_sources.md`.

### Float32 conditioning, temporal accumulation guards, and worked notebooks

- Re-check range bounds after casting to canonical `Float32` in
  `validate_value_range` (and scalar `snow_density_kg_m3`), rejecting inputs
  that overflow to `±Inf`, underflow to `0`, or round up to exclusive upper
  bounds (`pi/2`, `917 kg m-3`) consistently across eager and Dask execution.
- Rationalize the Guneriussen dry-snow refraction formula against `Float32`
  catastrophic cancellation at low snow density and steep incidence across all
  three permittivity models (`guneriussen2001`, `webb2021`, `maetzler`), and
  strip prior model-specific provenance attrs when chaining different retrieval
  and forward phase models.
- Reject `±Inf` values in `accumulate_dswe` (eager and lazy Dask), mask
  `include_initial_epoch=True` initial-epoch outputs to edge-0 support instead
  of emitting `0.0 m` / `True` over unsupported pixels, and drop single-edge
  provenance attrs from cumulative dSWE outputs.
- Update Notebooks 01 and 02 to compose named support masks and feed referenced
  phase into `compute_leinss_dswe` and `accumulate_dswe` (demonstrating
  `include_optional_support=True` and `include_terrain_geometry=True` on real
  NISAR GUNW scenes).

### Referencing composition, validation consistency, and ramp conditioning

- Add `phase_variable` and `output_variable` to `apply_reference_offset` and
  `reference_phase` (plus `output_variable` on `reference_to_snow_free_mask`),
  enabling direct composition (`apply_phase_corrections` → `reference_phase` →
  `apply_reference_ramp`) and removing the temporary `work_pair` swap.
- Centralize radian and metre unit checks in `reference/_validate_reference.py`,
  require 1-D `expected_phase` with matching station/contributor coordinate
  labels, reject duplicate station/contributor IDs, normalize `None`/`NaN`/`""`
  caller exclusion reasons to `"eligible"`, and reject `weights` passed to
  unweighted snow-free mask methods (`mean_additive_offset`,
  `median_additive_offset`).
- Apply one consistent valid-pixel mask (including finite incidence) across
  `observed_phase`, `weights`, `incidence_angle`, and `window_valid_count` in
  `extract_station_contributors`, and center `estimate_reference_ramp` on the
  weighted valid-pixel centroid with weighted RMS residual reporting.
- Record `connected_component` provenance (`connected_component`,
  `connected_component_unconnected`, `connected_component_mixed`,
  `reference_component_ids`, `reference_includes_unconnected_component`,
  `reference_spans_multiple_components`) across station, snow-free, and ramp
  referencing without dropping `cc == 0` pixels.

### NISAR screens, connected components, WRS mask, and close lifecycle

- Expose `radarGrid/slantRangeSolidEarthTidesPhase` as `solid_earth_tide` in
  `open_gunw`, stamp canonical `phase_difference_definition` on delivered NISAR
  phase screens (`ionosphere`, `hydro_tropo`, `wet_tropo`), leave
  `solid_earth_tide` unstamped because NISAR delivers it with the opposite sign
  (use `"add"` to remove the tide), verify screen `phase_difference_definition` and reject `±Inf` in
  `apply_phase_corrections`, validate `radarGrid` CRS in `open_gunw`, and
  consolidate `open_gunw` HDF5 metadata reads into a single file open.
- Decode `connectedComponents` `_FillValue` (e.g., `65535`) to `int32` with
  `-1` fill while preserving `0` (unconnected) and `>= 1` labels without
  masking `phase`.
- Add `connected_component_valid` (`connected_component >= 1`; does not test
  same-component continuity with a reference station) and `land_valid`
  (`product_valid & ~water_mask`) to `SUPPORT_CATEGORIES` and expose them
  opt-in via `open_gunw(..., include_optional_support=True)`.
- Fix `decode_gunw_wrs_mask` to compare `fill_value` against the low byte so
  upper-byte flags (e.g., Bit 24 ionosphere flag) on fill pixels remain masked,
  and enforce negative signed-integer validation identically on eager and Dask
  inputs.
- Refcount `preserve_close_callback` (with `weakref.finalize` cleanup) so
  closing one derived `Dataset` never closes a shared lazy HDF5 handle while
  another live `Dataset` still references it.

### ENU terrain geometry, active layover, and radar-grid CRS

- Transform projected-grid DEM gradients into local geographic ENU
  (`losUnitVectorX/Y/Z` frame) via `rasterio.warp.transform`, correcting UTM
  meridian convergence, Polar Stereographic (`EPSG:3413`) rotation/scale, and
  anisotropic map projections, and reject projected CRSs with non-metre linear
  units.
- Mask active radar layover (`(u_E^2 + u_N^2)*n_U - u_U*(u_E*n_E + u_N*n_N) <= 0`
  for non-nadir LOS) to `NaN` (`geometry_valid=False`), validate and renormalize
  interpolated LOS vectors, and unify eager and blockwise-Dask local-incidence
  execution behind a single numerical kernel.
- Rename `compute_gunw_incidence` / `add_gunw_incidence` parameters from
  `dem_vertical_correction_m` to `vertical_correction_m` and
  `incidence_source="cop30_local"` to `"dem_local"`, and add opt-in
  `include_terrain_geometry=True` on `add_gunw_incidence` to expose
  `layover_mask` and `terrain_slope_cos`.
- Default `incidence_source="product_ellipsoid"` to the `heightAboveEllipsoid`
  plane closest to 0 m (instead of index `0` at `-500 m`), verify `radarGrid`
  CRS against the target grid, and stop copying variable-level incidence attrs
  onto `Dataset.attrs`.

### Vertical datums, raster/HDF5 fill values, and geometry validation

- Resolve `compute_local_incidence` height reference from `dem_source` when a
  DEM `DataArray` omits `attrs["height_reference"]`, eliminating contradictory
  `dem_height_reference="ellipsoidal"` / `vertical_datum_status="mismatch_not_corrected"`
  outputs.
- Reject `vertical_correction_m` when paired with an ellipsoidal DEM
  (`nisar_cop30`, `tandem30`, or `height_reference="ellipsoidal"`) instead of
  silently double-applying geoid undulation.
- Reject GeoTIFF DEMs whose compound vertical CRS (e.g., EGM2008, EGM96,
  NAVD88) contradicts `dem_source`.
- Decode GeoTIFF `nodata` and internal raster masks via `source.read(1, masked=True)`
  before `float64` casting, mask normalized bilinear void-edge weights `< 0.5`,
  and convert explicit HDF5 `_FillValue` / user-defined `fillvalue` entries to
  `NaN` in `_read_radar_los` and `_read_radar_grid_incidence`.
- Enforce DEM source/metadata, CRS, grid-alignment, and optional
  `require_vertical_datum_match` validation consistently across
  `apply_phase_corrections` and `interpolate_radar_grid_to_dem`.

### Packaging, typing, and documentation

- Export `DensityPermittivityModel` from `snowin.snow` and annotate scalar
  `snow_density_kg_m3` inputs as PEP 484 `float` so downstream static type
  checkers (`mypy`, `pyright`) accept float/int literals under `py.typed`.
- Ship `CHANGELOG.md`, `CONTRIBUTING.md`, `docs/*.md`, `scripts/wheel_smoke.py`,
  and `notebooks/03_nisar_pytools_search_and_snowin.ipynb` in source
  distributions (`MANIFEST.in`) so the test suite passes from an unpacked
  `sdist`, and guard `release.yml` against non-tag PyPI workflow dispatches.
- Fix the Hoppinen et al. (2024) DOI link (`10.5194/tc-18-575-2024`) in
  `docs/scientific_sources.md`, update documentation for `oveisgharan_2026`,
  forward phase models, and `apply_phase_corrections`, and add a curated
  109-study InSAR seasonal snow bibliography (`docs/insar_swe_literature.md`
  and `docs/insar_swe_literature.csv`, 1999–2027) backed by an automated weekly
  Zotero group sync (`scripts/sync_zotero_literature.py`).

### Phase referencing input checks

- `extract_station_contributors` accepts expected phase only as an
  `xarray.DataArray` declaring `units='rad'` and
  `phase_difference_definition` (such as `compute_*_phase` output). Plain
  numbers, as a sequence argument or an `expected_phase` key in station
  records, are rejected because they carry no sign convention.
- `extract_station_contributors` copies `incidence_angle_reference` only when
  the source incidence declares it, instead of defaulting to `local`.
- `reference_to_snow_free_mask` now references the requested `phase_variable`
  in every case, including pairs without a `phase` variable and the
  insufficient-pixel path.
- Weights, masks, DEMs and expected-phase grids passed to the snow-free,
  station and ramp functions must match the phase grid size and any x/y
  coordinates they carry. Ramp and station support masks must be boolean.

### DEM default

- `compute_local_incidence` now defaults to `dem_source="nisar_cop30"`
  (NISAR-modified Copernicus DEM, WGS84 ellipsoidal), matching the NISAR
  entry points. Orthometric COP30 input must now be declared with
  `dem_source="cop30"`. The private `_open_cop30_dem` helper is removed.

### Release preparation

- Harmonize software citation and package metadata, document commit-pinned
  installation and contribution licensing, and clarify sample data provenance
  and redistribution requirements.
- Document the first archival release procedure and make PyPI publication
  an explicit maintainer action, independent of GitHub/Zenodo archiving.

### Scientific contract (schema 0.2)

Canonical phase is `phi_reference - phi_secondary`, preserving delivered
NISAR GUNW values with identity provenance. dSWE remains
`SWE_secondary - SWE_reference` along chronological reference-to-secondary
edges. The dry-snow phase-to-dSWE equations retain their published coefficients.
Schema `0.2` and explicit `dswe_difference_definition` metadata distinguish
`v0.1.0` outputs from pre-release schema `0.1` normalized products. Legacy
schema `0.1` phase requires an explicit adapter conversion or fresh ingestion;
referencing contributors and offsets require canonical phase metadata. See
[migration](docs/phase_migration.md). Remove compensating dSWE negation used
with pre-release schema `0.1` readers; never automatically invert saved dSWE
without auditing its processing provenance.

Floating scientific arrays and kernel outputs use canonical `Float32`,
including `Float64` caller inputs; coordinate precision and schema `0.2` remain
unchanged. See [numerical precision](docs/scientific_conventions.md#numerical-precision).

### Explicit dSWE metadata for accumulation

`accumulate_dswe()` now requires
`dswe_difference_definition="secondary_minus_reference"` on each pairwise dSWE
variable, including schema 0.2 and schema-unlabeled inputs. Missing or invalid
definitions fail; Dataset metadata no longer substitutes for a variable
contract. Retrievals already provide the attribute. Repository fixtures,
examples, documentation, and regression tests now declare and protect it.
