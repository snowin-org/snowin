# SnowIn

**InSAR-based snow water equivalent (ΔSWE) retrievals, built on xarray.**

SnowIn is an open-source Python package for estimating pairwise and cumulative dry-snow water equivalent changes (**ΔSWE**) from repeat-pass InSAR phase. Built natively on [xarray](https://xarray.dev/) `DataArray` and `Dataset` objects, it implements published forward and inverse dry-snow phase models—[Leinss et al. (2015)](https://doi.org/10.1109/JSTARS.2015.2432031), [Guneriussen et al. (2001)](https://doi.org/10.1109/36.957273), [Oveisgharan et al. (2024)](https://doi.org/10.5194/tc-18-559-2024), and [Oveisgharan et al. (2026)](https://tc.copernicus.org/articles/20/4537/2026/)—together with NISAR [GUNW](https://nisar-docs.asf.alaska.edu/gunw/) ingestion, terrain-local incidence geometry, auditable atmospheric/ionospheric phase corrections, phase referencing, support masks, and multi-pair temporal accumulation.

!!! note "Early development"
    SnowIn (`0.1.0`) is in active early development and is not yet published to PyPI or conda-forge. Pin a specific Git commit for reproducible analyses and review the [repository changelog](https://github.com/snowin-org/snowin/blob/main/CHANGELOG.md) for updates.

## Workflow overview

SnowIn consolidates the scientific layer for repeat-pass InSAR snow analysis into a tested, xarray-native API with explicit conventions (`phase = φ_reference - φ_secondary`, `ΔSWE = SWE_secondary - SWE_reference`), preserved coordinates and provenance attributes, and optional Dask support—without silently applying atmospheric corrections, coherence thresholds, or hidden tuning.

```mermaid
flowchart LR
    A["NISAR GUNW + NISAR_DEM"] --> B["open_gunw()"]
    B --> C["add_gunw_incidence()"]
    C --> D["apply_phase_corrections()<br/>(optional, explicit)"]
    D --> E["reference_phase()<br/>(station / snow-free / manual)"]
    E --> F["compute_*_dswe()"]
    F --> G["accumulate_dswe()"]
```

## Installation

SnowIn requires **Python 3.12+**. Install into a dedicated `conda` or `venv` environment directly from GitHub:

```bash
# Core package (NumPy + xarray)
python -m pip install "snowin @ git+https://github.com/snowin-org/snowin.git"

# Full NISAR GUNW, terrain geometry, and Dask support
python -m pip install "snowin[all] @ git+https://github.com/snowin-org/snowin.git"
```

| Extra | Installs | Use when |
| --- | --- | --- |
| *(base)* | `numpy`, `xarray` | Running dry-snow equations, referencing, support masks, and accumulation on xarray arrays |
| `[nisar]` | `nisar-pytools`, `h5py`, `h5netcdf` | Reading NISAR Level-2 GUNW HDF5 products with `open_gunw()` |
| `[geometry]` | `rasterio`, `scipy` | Computing terrain-local incidence and 3-D DEM phase-screen interpolation |
| `[dask]` | `dask[array]` | Processing large scenes lazily with Dask-backed chunks |
| `[all]` | All of the above | Complete end-to-end NISAR workflows |

## Quick start

### Minimal data-free example

```python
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

### End-to-end NISAR GUNW workflow

```python
from snowin import (
    apply_phase_corrections,
    compute_leinss_dswe,
    reference_phase,
)
from snowin.io import add_gunw_incidence, open_gunw

with open_gunw("product.h5", chunks=None) as pair:
    add_gunw_incidence(
        pair,
        "product.h5",
        dem="prepared_nisar_dem.tif",
        dem_source="nisar_cop30",
    )

    # Optional: explicitly evaluate or apply 3-D tropospheric / 2-D ionospheric screens
    # corrected = apply_phase_corrections(
    #     pair,
    #     layers=("hydro_tropo", "wet_tropo"),
    #     operations={"hydro_tropo": "subtract", "wet_tropo": "subtract"},
    #     dem="prepared_nisar_dem.tif",
    #     dem_source="nisar_cop30",
    # )

    referenced = reference_phase(pair, method="manual_offset", offset_rad=0.0)

    delta_swe = compute_leinss_dswe(
        referenced.phase_referenced,
        referenced.incidence_angle,
        wavelength_m=referenced.attrs["wavelength_m"],
    )
```

## Package API at a glance

| Module | Key functions | Purpose |
| --- | --- | --- |
| `snowin.io` | `open_gunw`, `add_gunw_incidence`, `compute_gunw_incidence`, `interpolate_radar_grid_to_dem`, `decode_gunw_wrs_mask` | NISAR GUNW ingestion, radar/DEM geometry, WRS subswath validity |
| `snowin.corrections` | `apply_phase_corrections` | Explicit, auditable tropospheric (DEM-interpolated) and ionospheric phase-screen operations |
| `snowin.reference` | `reference_phase`, `extract_station_contributors`, `reference_to_snow_free_mask`, `estimate_reference_offset`, `estimate_reference_ramp` | Phase-datum calibration via stations, snow-free masks, ramps, or manual offsets |
| `snowin.snow` | `compute_*_dswe`, `compute_*_phase` | Inverse (phase → ΔSWE) and forward (ΔSWE → phase) dry-snow models |
| `snowin.quality` | `build_support_dataset`, `compose_support_mask`, `summarize_support` | Named support/validity layers without hidden masking |
| `snowin.temporal` | `accumulate_dswe` | Strict chronological ΔSWE accumulation across contiguous InSAR pairs |

### Dry-snow retrieval methods

| Method | Inverse (`phase → ΔSWE`) | Forward (`ΔSWE → phase`) | Scientific basis |
| --- | --- | --- | --- |
| **Leinss (2015)** | `compute_leinss_dswe()` | `compute_leinss_phase()` | [Leinss et al. (2015)](https://doi.org/10.1109/JSTARS.2015.2432031) |
| **Guneriussen (2001)** | `compute_guneriussen_dswe()` | `compute_guneriussen_phase()` | [Guneriussen et al. (2001)](https://doi.org/10.1109/36.957273) |
| **Oveisgharan (2024)** | `compute_oveisgharan_dswe()` | `compute_oveisgharan_phase()` | [Oveisgharan et al. (2024)](https://doi.org/10.5194/tc-18-559-2024) |
| **Oveisgharan (2026)** | `compute_oveisgharan_2026_dswe()` | `compute_oveisgharan_2026_phase()` | [Oveisgharan et al. (2026)](https://tc.copernicus.org/articles/20/4537/2026/) |

!!! warning "DEM vertical datum"
    For NISAR local incidence and 3-D tropospheric screen interpolation, use the official [Modified Copernicus DEM for NISAR](https://nisar-docs.asf.alaska.edu/nisar-dem/) (`dem_source="nisar_cop30"`), referenced to the **WGS84 ellipsoid**. See [DEM vertical datums](vertical_datums.md) before using geoid-referenced DEMs.

## Documentation guides & notebooks

- [Scientific conventions](scientific_conventions.md): phase sign, ΔSWE definition, support, geometry, and temporal direction.
- [Data model](data_model.md): Dataset variables, metadata attributes, and grid alignment contracts.
- [Scientific sources and equations](scientific_sources.md): equations, density/permittivity models, and literature references.
- [DEM vertical datums](vertical_datums.md): ellipsoidal vs. geoid height assumptions for local incidence and screen interpolation.
- [Phase migration (schema 0.2)](phase_migration.md): upgrading workflows to the canonical `reference_minus_secondary` phase convention.
- [Worked notebooks on GitHub](https://github.com/snowin-org/snowin/tree/main/notebooks): synthetic core workflow (`01`), real NISAR GUNW workflow (`02`), and `nisar-pytools` search/download handoff (`03`).

## Ecosystem, support & citation

SnowIn composes with [`earthaccess`](https://github.com/earthaccess-dev/earthaccess), [`asf_search`](https://github.com/asfadmin/Discovery-asf_search), and [`nisar-pytools`](https://github.com/ZachHoppinen/nisar_pytools) for upstream product discovery and download. Report bugs or request new sensor adapters via [GitHub Issues](https://github.com/snowin-org/snowin/issues), and follow [`CITATION.cff`](https://github.com/snowin-org/snowin/blob/main/CITATION.cff) to cite the repository commit alongside the primary retrieval publication.
