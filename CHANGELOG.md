# Changelog

## 0.1.0 (unreleased)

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
  `docs/scientific_sources.md` and update documentation for `oveisgharan_2026`,
  forward phase models, and `apply_phase_corrections`.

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

Initial release: xarray-based phase-to-dSWE methods, explicit reference and
support operations, directed temporal accumulation, and optional NISAR GUNW
phase conversion and local-incidence geometry. Pair Datasets use layout
version `0.2`.

Floating scientific arrays and kernel outputs now use canonical Float32,
including Float64 caller inputs; coordinate precision and schema 0.2 remain
unchanged. See [numerical precision](docs/scientific_conventions.md#numerical-precision).

### Breaking scientific contract: delivered NISAR phase

Canonical phase is now `phi_reference - phi_secondary`, preserving delivered
NISAR GUNW values with identity provenance. dSWE remains
`SWE_secondary - SWE_reference` along chronological reference-to-secondary
edges. The three positive phase-to-dSWE equations implemented at the time of this change retain their coefficients.
Schema 0.2 and explicit dSWE metadata distinguish this revision from old
normalized products. Legacy phase requires an explicit adapter conversion or
fresh ingestion; referencing contributors and offsets require canonical phase
metadata. See [migration](docs/phase_migration.md). Remove compensating dSWE
negation used with the old reader. Never automatically invert saved dSWE;
first audit its processing provenance. Public function names and the unreleased
package version 0.1.0 remain unchanged; downstream environments must pin a
reviewed revision.

### Explicit dSWE metadata for accumulation

`accumulate_dswe()` now requires
`dswe_difference_definition="secondary_minus_reference"` on each pairwise dSWE
variable, including schema 0.2 and schema-unlabeled inputs. Missing or invalid
definitions fail; Dataset metadata no longer substitutes for a variable
contract. Retrievals already provide the attribute. Repository fixtures,
examples, documentation, and regression tests now declare and protect it.
