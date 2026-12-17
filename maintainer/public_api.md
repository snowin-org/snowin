# SnowIn public API

Public science functions take and return xarray `DataArray` and `Dataset`
objects. NISAR-specific file handling stays in `snowin.io`.

## Public exports

The root package exports the stable generic functions and version:

```python
from snowin import (
    __version__,
    accumulate_dswe,
    apply_phase_corrections,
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
    extract_station_contributors,
    reference_phase,
    reference_to_snow_free_mask,
    summarize_support,
)
```

The complete supported module exports are:

- `snowin.snow`: `DensityPermittivityModel`, `compute_leinss_dswe`,
  `compute_guneriussen_dswe`, `compute_oveisgharan_dswe`,
  `compute_oveisgharan_2026_dswe`, `compute_leinss_phase`,
  `compute_guneriussen_phase`, `compute_oveisgharan_phase`,
  `compute_oveisgharan_2026_phase`.
- `snowin.io`: `DEMSource`, `NISAR_GUNW_PHASE_TRANSFORM`,
  `NISAR_GUNW_SOURCE_PHASE_DEFINITION`, `open_gunw`, `normalize_gunw_pair`,
  `read_gunw_wavelength_m`, `compute_gunw_incidence`, `add_gunw_incidence`,
  `attach_incidence`, `decode_gunw_wrs_mask`, `compute_local_incidence`,
  `interpolate_radar_grid_to_dem`.
- `snowin.pair_builder`: `NISAR_GUNW_PHASE_TRANSFORM`,
  `NISAR_GUNW_SOURCE_PHASE_DEFINITION`, `normalize_gunw_pair` (re-exported in
  `snowin.io`).
- `snowin.corrections`: `CorrectionOperation`, `apply_phase_corrections`.
- `snowin.phase_reference`: `estimate_reference_offset`, `apply_reference_offset`,
  `reference_phase`, `extract_station_contributors`,
  `reference_to_snow_free_mask`, `estimate_reference_ramp`,
  `apply_reference_ramp`, `REFERENCE_CONTRIBUTOR_DIM`, `REFERENCE_METHODS`,
  `MANUAL_OFFSET_METHOD`, `SINGLE_STATION_METHOD`, `MEAN_OFFSET_METHOD`,
  `MEDIAN_OFFSET_METHOD`, `COHERENCE_WEIGHTED_METHOD`.
- `snowin.support`: `build_support_dataset`, `compose_support_mask`,
  `summarize_support`, `SUPPORT_CATEGORIES`.
- `snowin.temporal`: `accumulate_dswe`.

The constants name source conventions, result dimensions, supported reference
methods, and support categories used in returned metadata and validation.
Private helpers are not part of the supported API. Both root imports such as
`snowin.reference_phase` and submodule imports such as
`snowin.snow.compute_leinss_dswe` are supported.

## NISAR GUNW functions

`open_gunw()` returns a Dataset with phase in the SnowIn convention, wavelength,
acquisition times, delivered phase screens (`ionosphere`, `ionosphere_unc`,
`hydro_tropo`, `wet_tropo`, `solid_earth_tide`), decoded `connected_component`
(`int32`, `-1` fill), and source metadata; pass `include_optional_support=True`
to also attach canonical boolean `land_valid` and `connected_component_valid`
support layers. It does not calculate incidence. `add_gunw_incidence()`
calculates ENU terrain-local incidence (`incidence_source="dem_local"`, default)
from the GUNW and a caller-prepared DEM (or ellipsoid incidence via
`incidence_source="product_ellipsoid"`, defaulting to the height plane closest
to `0 m`), using `vertical_correction_m` for orthometric DEMs and opt-in
`include_terrain_geometry=True` to attach `layover_mask` and
`terrain_slope_cos`. It adds incidence and geometry support to the same Dataset.
See the [data model](../docs/data_model.md) for required variables and
attributes.

`add_gunw_incidence()` updates its target and returns that same Dataset. Derived
Datasets from `apply_phase_corrections()`, `reference_phase()`,
`apply_reference_offset()`, `reference_to_snow_free_mask()`, and
`apply_reference_ramp()` share refcounted `close()` ownership of lazy GUNW file
handles.

## Scientific methods

Each dSWE equation has one explicit public function:

- `compute_leinss_dswe`
- `compute_guneriussen_dswe`
- `compute_oveisgharan_dswe`
- `compute_oveisgharan_2026_dswe`

All require `wavelength_m`; product adapters should obtain it from
authoritative metadata when available. There is no generic model selector,
sensor wavelength registry, or Leinss alias. Reference estimation requires
explicit contributors, a snow-free mask, a ramp, or a manual offset, and
accepts `phase_variable` / `output_variable` so referencing composes cleanly
after `apply_phase_corrections()` or alongside `apply_reference_ramp()`.
Support layers remain separately named (`SUPPORT_CATEGORIES`, including
`land_valid` and `connected_component_valid`) and are combined only when the
caller names them. Temporal accumulation accepts an explicitly ordered,
contiguous chronological path. Each input dSWE variable must explicitly declare
`dswe_difference_definition="secondary_minus_reference"`, including schema 0.2
pairs and edges without a schema label. Dataset-level metadata is insufficient;
missing or unsupported definitions fail before accumulation. All retrieval
methods provide this attribute.

## Caller responsibilities

Product discovery, cloud access, ancillary data, GIS file operations, plots,
generic evaluation metrics, and study-specific validation remain caller-owned.
The GUNW adapter may expose correction layers but does not apply them. Callers
choose reference observations and support variables and explicitly reproject or
resample grids when needed.

## Phase contract compatibility (schema 0.2)

Public function names remain unchanged. Phase requires
`phase_difference_definition="reference_minus_secondary"`; dSWE remains
`SWE_secondary - SWE_reference`, explicitly recorded as
`dswe_difference_definition="secondary_minus_reference"`. NISAR ingestion uses
identity, while explicitly declared opposite numeric phase converts once at
`normalize_gunw_pair`. Observed/expected reference contributors and offsets
require the canonical convention. Schema `0.2` replaced the pre-release schema
`0.1` contract prior to `v0.1.0`; inspect schema and provenance when migrating
pre-`v0.1.0` outputs. See [the migration guide](../docs/phase_migration.md).
Saved dSWE must not be implicitly inverted.
