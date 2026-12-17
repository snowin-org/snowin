<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/snowin-org/snowin/main/docs/assets/snowin-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/snowin-org/snowin/main/docs/assets/snowin-banner-light.png">
    <img alt="SnowIn: InSAR-based ΔSWE retrievals, built on xarray" src="https://raw.githubusercontent.com/snowin-org/snowin/main/docs/assets/snowin-banner-light.png" width="78%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/snowin-org/snowin/actions/workflows/ci.yml"><img src="https://github.com/snowin-org/snowin/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/snowin/"><img src="https://img.shields.io/pypi/v/snowin.svg" alt="PyPI"></a>
  <a href="https://doi.org/10.5281/zenodo.25317198"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25317198.svg" alt="DOI"></a>
  <a href="#installation"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg" alt="Python 3.12+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <a href="docs/"><strong>Docs</strong></a> ·
  <a href="notebooks/README.md"><strong>Notebooks</strong></a> ·
  <a href="docs/scientific_sources.md"><strong>Scientific Sources</strong></a> ·
  <a href="docs/insar_swe_literature.md"><strong>InSAR SWE Literature</strong></a> ·
  <a href="CHANGELOG.md"><strong>Changelog</strong></a> ·
  <a href="https://github.com/snowin-org/snowin/issues"><strong>Issues</strong></a>
</p>

SnowIn is an open-source Python package for estimating pairwise and cumulative dry-snow water equivalent changes (**ΔSWE**) from repeat-pass InSAR phase. Built natively on [xarray](https://xarray.dev/) `DataArray` and `Dataset` objects, it implements published forward and inverse dry-snow phase models—[Leinss et al. (2015)](https://doi.org/10.1109/JSTARS.2015.2432031), [Guneriussen et al. (2001)](https://doi.org/10.1109/36.957273), [Oveisgharan et al. (2024)](https://doi.org/10.5194/tc-18-559-2024), and [Oveisgharan et al. (2026)](https://tc.copernicus.org/articles/20/4537/2026/)—together with NISAR [GUNW](https://nisar-docs.asf.alaska.edu/gunw/) ingestion, ENU terrain-local incidence geometry with active radar layover masking, auditable tropospheric/ionospheric/solid-Earth-tide phase corrections, phase referencing and weighted ramps with connected-component provenance, named support masks, and strict chronological multi-pair temporal accumulation.

> [!NOTE]
> SnowIn `v0.1.0` is available on [PyPI](https://pypi.org/project/snowin/) and archived on Zenodo ([`10.5281/zenodo.25317198`](https://doi.org/10.5281/zenodo.25317198)), with conda-forge packaging in progress. Pin an explicit version (`snowin==0.1.0`) or full Git commit SHA for reproducible analyses and see [`CHANGELOG.md`](CHANGELOG.md) for release notes.

---

## Why SnowIn

Repeat-pass InSAR snow studies often re-implement phase-to-ΔSWE equations, phase-sign handling, local-incidence geometry, reference calibration, and quality masking in ad-hoc scripts. SnowIn consolidates that scientific layer into a tested, xarray-native API with explicit conventions (`phase = φ_reference - φ_secondary`, `ΔSWE = SWE_secondary - SWE_reference`), preserved coordinates and provenance attributes, and optional Dask support—without silently applying atmospheric corrections, coherence thresholds, or hidden tuning.

## Installation

SnowIn requires **Python 3.12+**. We recommend installing into a dedicated `conda` or `venv` environment.

Install from PyPI:

```bash
# Core package (NumPy + xarray)
python -m pip install snowin

# Full NISAR GUNW, terrain geometry, and Dask support
python -m pip install "snowin[all]"
```

For unreleased development snapshots, replace `<commit-sha>` with the full Git commit SHA used in your analysis:

```bash
python -m pip install "snowin[all] @ git+https://github.com/snowin-org/snowin.git@<commit-sha>"
```

Or from a local checkout:

```bash
python -m pip install -e ".[all]"
```

| Extra | Installs | Use when |
| --- | --- | --- |
| *(base)* | `numpy`, `xarray` | Running dry-snow equations, referencing, support masks, and accumulation on xarray arrays |
| `[nisar]` | `nisar-pytools`, `h5py`, `h5netcdf` | Reading NISAR Level-2 GUNW HDF5 products with `open_gunw()` |
| `[geometry]` | `rasterio`, `scipy` | Computing terrain-local incidence and 3-D DEM phase-screen interpolation |
| `[dask]` | `dask[array]` | Processing large scenes lazily with Dask-backed chunks |
| `[all]` | All of the above | Complete end-to-end NISAR workflows |

For development, test, and notebook dependency groups, see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`notebooks/README.md`](notebooks/README.md).

## Quick start

### 1. Minimal data-free example

SnowIn enforces explicit units (phase and incidence in radians, wavelength in meters, ΔSWE in meters) and the canonical sign convention:

```text
phase = φ_reference - φ_secondary
ΔSWE  = SWE_secondary - SWE_reference
```

Positive referenced dry-snow phase corresponds to snow accumulation; negative corresponds to loss. Measured interferometric phase also contains atmospheric delays, reference offsets, and other non-snow signals.

```python snowin-quickstart
import math
import xarray as xr
from snowin import compute_leinss_dswe

phase = xr.DataArray(
    1.2,
    attrs={
        "units": "rad",
        "phase_difference_definition": "reference_minus_secondary",
    },
)

incidence = xr.DataArray(
    math.radians(35),
    attrs={
        "units": "rad",
        "incidence_angle_reference": "local",
    },
)

dswe = compute_leinss_dswe(
    phase,
    incidence,
    wavelength_m=0.2384,
)

print(f"Pairwise ΔSWE: {dswe.item():.3f} m")
```

### 2. End-to-end NISAR GUNW workflow

```python
from snowin import (
    apply_phase_corrections,
    compose_support_mask,
    compute_leinss_dswe,
    reference_phase,
)
from snowin.io import add_gunw_incidence, open_gunw

# 1. Open NISAR L2 GUNW with standardized phase, coherence, screens, and optional support
with open_gunw("product.h5", chunks=None, include_optional_support=True) as pair:
    # 2. Compute ENU terrain-local incidence (with active layover masked) from the NISAR DEM
    add_gunw_incidence(
        pair,
        "product.h5",
        dem="prepared_nisar_dem.tif",
        dem_source="nisar_cop30",
        require_vertical_datum_match=True,
        include_terrain_geometry=True,
    )

    # 3. Optional: explicitly apply 3-D tropospheric / solid-Earth-tide or 2-D ionospheric screens
    # corrected = apply_phase_corrections(
    #     pair,
    #     layers=("hydro_tropo", "wet_tropo", "solid_earth_tide"),
    #     operations={
    #         "hydro_tropo": "subtract",
    #         "wet_tropo": "subtract",
    #         "solid_earth_tide": "add",  # delivered with the opposite sign
    #     },
    #     dem="prepared_nisar_dem.tif",
    #     dem_source="nisar_cop30",
    #     require_vertical_datum_match=True,
    # )

    # 4. Compose named support layers explicitly (no hidden quality masking)
    pairwise_supported = compose_support_mask(
        pair, ["geometry_valid", "land_valid"], name="pairwise_supported"
    )

    # 5. Calibrate the phase datum (station contributors, snow-free mask, ramp, or manual offset)
    # Pass phase_variable="phase_corrected" if referencing output from apply_phase_corrections().
    referenced = reference_phase(pair, method="manual_offset", offset_rad=0.0)

    # 6. Invert supported, referenced dry-snow phase to pairwise ΔSWE (m)
    delta_swe = compute_leinss_dswe(
        referenced.phase_referenced.where(pairwise_supported),
        referenced.incidence_angle.where(pairwise_supported),
        wavelength_m=referenced.attrs["wavelength_m"],
    )
```

For multi-pair time series, pass a contiguous chronological sequence of pairwise datasets to `accumulate_dswe()`. For a full runnable walkthrough with bundled ASF sample data, see [Notebook 02](notebooks/02_real_nisar_gunw_workflow.ipynb).

## Package API at a glance

| Module | Key functions | Purpose |
| --- | --- | --- |
| `snowin.io` | `open_gunw`, `add_gunw_incidence`, `compute_gunw_incidence`, `compute_local_incidence`, `interpolate_radar_grid_to_dem`, `decode_gunw_wrs_mask`, `normalize_gunw_pair` | NISAR GUNW ingestion (with `solid_earth_tide` and opt-in `land_valid` / `connected_component_valid`), ENU terrain-local incidence & active layover masking, WRS subswath validity |
| `snowin.pair_builder` | `normalize_gunw_pair` | Schema-0.2 pair `Dataset` builder and explicit source-phase sign normalization (re-exported in `snowin.io`) |
| `snowin.corrections` | `apply_phase_corrections` | Explicit, auditable tropospheric (DEM-interpolated), solid-Earth-tide, and ionospheric phase-screen operations |
| `snowin.phase_reference` | `reference_phase`, `extract_station_contributors`, `reference_to_snow_free_mask`, `estimate_reference_offset`, `apply_reference_offset`, `estimate_reference_ramp`, `apply_reference_ramp` | Composable phase-datum calibration via stations, snow-free masks, centroid-centered weighted ramps, or manual offsets with connected-component provenance |
| `snowin.snow` | `compute_*_dswe`, `compute_*_phase` | Inverse (phase → ΔSWE) and forward (ΔSWE → phase) dry-snow models |
| `snowin.support` | `build_support_dataset`, `compose_support_mask`, `summarize_support` | Named support/validity layers without hidden masking |
| `snowin.temporal` | `accumulate_dswe` | Strict chronological ΔSWE accumulation across contiguous InSAR pairs with path-support propagation |

### Dry-snow retrieval methods

All current models estimate **pairwise dry-snow ΔSWE** (not absolute SWE) and provide matching forward phase functions for station referencing and sensitivity testing:

| Method | Inverse (`phase → ΔSWE`) | Forward (`ΔSWE → phase`) | Scientific basis |
| --- | --- | --- | --- |
| **Leinss (2015)** | `compute_leinss_dswe()` | `compute_leinss_phase()` | [Leinss et al. (2015)](https://doi.org/10.1109/JSTARS.2015.2432031) |
| **Guneriussen (2001)** | `compute_guneriussen_dswe()` | `compute_guneriussen_phase()` | [Guneriussen et al. (2001)](https://doi.org/10.1109/36.957273) |
| **Oveisgharan (2024)** | `compute_oveisgharan_dswe()` | `compute_oveisgharan_phase()` | [Oveisgharan et al. (2024)](https://doi.org/10.5194/tc-18-559-2024) |
| **Oveisgharan (2026)** | `compute_oveisgharan_2026_dswe()` | `compute_oveisgharan_2026_phase()` | [Oveisgharan et al. (2026)](https://tc.copernicus.org/articles/20/4537/2026/) |

See [`docs/scientific_sources.md`](docs/scientific_sources.md) for equations, density/permittivity options, and assumptions.

## Ecosystem & acquiring NISAR data

SnowIn intentionally separates **scientific retrieval** from **data discovery and download**, composing cleanly with NASA Earthdata and SAR tools:

- **[`earthaccess`](https://github.com/earthaccess-dev/earthaccess)** — general-purpose NASA Earthdata authentication, search, download, and cloud streaming.
- **[`asf_search`](https://github.com/asfadmin/Discovery-asf_search)** — Alaska Satellite Facility programmatic SAR catalog search and download.
- **[`nisar-pytools`](https://github.com/ZachHoppinen/nisar_pytools)** — NISAR-specific search, download, and product utilities (also used by SnowIn's `[nisar]` extra).
- **[NASA Earthdata Search](https://search.earthdata.nasa.gov/)** — browser discovery for `NISAR_L2_GUNW` and `NISAR_DEM` (requires a free [NASA Earthdata Login](https://urs.earthdata.nasa.gov/)).

> [!IMPORTANT]
> **DEM vertical datum:** For NISAR local incidence and 3-D tropospheric screen interpolation, use the official [Modified Copernicus DEM for NISAR](https://nisar-docs.asf.alaska.edu/nisar-dem/) (`dem_source="nisar_cop30"`), which is vertically referenced to the **WGS84 ellipsoid**. Standard Copernicus GLO-30 (EGM2008 geoid) is not directly interchangeable without a vertical-datum correction—see [`docs/vertical_datums.md`](docs/vertical_datums.md).

## Notebooks & documentation

- **Worked notebooks** (install Jupyter extras with `python -m pip install -e ".[all]" --group notebooks`):
  1. [`01_core_snowin_workflow.ipynb`](notebooks/01_core_snowin_workflow.ipynb) — synthetic xarray workflow covering phase referencing, named support composition, pairwise ΔSWE, and chronological accumulation.
  2. [`02_real_nisar_gunw_workflow.ipynb`](notebooks/02_real_nisar_gunw_workflow.ipynb) — NISAR GUNW ingestion with optional support layers, ellipsoid or ENU terrain-local incidence (`layover_mask`, `terrain_slope_cos`), phase referencing, and pairwise ΔSWE (runs on the bundled ASF crop by default).
  3. [`03_nisar_pytools_search_and_snowin.ipynb`](notebooks/03_nisar_pytools_search_and_snowin.ipynb) — optional GUNW search/download via `nisar-pytools` into SnowIn.
- **Technical reference:**
  [Scientific conventions](docs/scientific_conventions.md) ·
  [Data model](docs/data_model.md) ·
  [Scientific sources & equations](docs/scientific_sources.md) ·
  [InSAR SWE literature (1999–2027)](docs/insar_swe_literature.md) ·
  [DEM vertical datums](docs/vertical_datums.md) ·
  [Phase contract migration (schema 0.2)](docs/phase_migration.md)

## Getting help & contributing

- **Bug reports & questions:** Open a [GitHub Issue](https://github.com/snowin-org/snowin/issues) (please search existing issues first).
- **New sensor adapters:** Use the [sensor adapter request template](https://github.com/snowin-org/snowin/issues/new?template=sensor_adapter.md) to propose support for additional InSAR datasets.
- **Security:** See [`SECURITY.md`](SECURITY.md).
- **Contributing:** Contributions from snow hydrologists, radar scientists, and software engineers—code, documentation, notebooks, tests, or bug reports—are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

## Citation

Use GitHub's **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff)) for software citation metadata. For formal releases, cite the exact version and its Zenodo DOI ([`10.5281/zenodo.25317198`](https://doi.org/10.5281/zenodo.25317198) for `v0.1.0`); for development snapshots, record the full Git commit SHA (`https://github.com/snowin-org/snowin/commit/<commit-sha>`). Also cite the primary publication for your chosen retrieval equation.

```bibtex
@software{tarricone_hoppinen_snowin,
  author  = {Tarricone, Jack and Hoppinen, Zachary},
  title   = {SnowIn: InSAR-based snow water equivalent change retrievals with xarray},
  version = {0.1.0},
  year    = {2026},
  doi     = {10.5281/zenodo.25317198},
  url     = {https://github.com/snowin-org/snowin},
  license = {Apache-2.0}
}
```

## License

SnowIn source code and project-authored documentation are licensed under the [Apache License 2.0](LICENSE). Third-party dependencies and external datasets retain their own applicable terms; see the [bundled sample data provenance](notebooks/data/README.md).
