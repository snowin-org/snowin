# Changelog

## 0.1.0 (unreleased)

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
