# Release procedure (`v0.1.0` and subsequent tags)

This document defines the release checklist for tagging, archiving, and
optionally publishing SnowIn releases from a clean, verified `main` commit.

## Pre-tag verification checklist

1. Start from a clean `main` or release-prep branch and confirm the target
   commit has all automated GitHub Actions checks green.
2. Confirm supported Dataset variables, attributes, schema version (`0.2`), and
   public API documentation (`README.md`, `docs/*.md`, `maintainer/public_api.md`).
3. Run tests, coverage (`>= 85%`), Ruff, package build, wheel smoke checks, and
   all three worked notebooks (synthetic, bundled ASF sample, and real NISAR
   GUNW + NISAR DEM when available):

   ```bash
   pytest -q --cov=snowin --cov-report=term-missing --cov-report=xml
   ruff check .
   ruff format --check .
   python -m build
   python -m twine check dist/*
   git diff --check
   ```

4. Synchronize version, authors, release date, and notes across
   `pyproject.toml`, `snowin.__version__`, `CHANGELOG.md`, `CITATION.cff`, and
   `README.md`. Confirm Python (`>=3.12`), runtime dependency floors, and
   Apache-2.0 license files.
5. Install the built wheel into a clean temporary virtual environment with base
   dependencies and run `scripts/wheel_smoke.py` to confirm imports, Float32
   retrieval accuracy, and clear optional-extra errors.
6. Confirm the repository and built `sdist`/`wheel` contain no credentials,
   private data paths, caches, or untracked build artifacts.

## Tagging, GitHub Release, Zenodo, and PyPI

1. Create and push an annotated version tag at the reviewed `main` commit
   matching `pyproject.toml` (e.g., `git tag -a v0.1.0 -m "SnowIn v0.1.0"` and
   `git push origin v0.1.0`). Pushing a `v*` tag automatically builds and
   uploads distribution artifacts via `.github/workflows/release.yml`.
2. Ensure [Zenodo](https://zenodo.org/) GitHub integration is enabled for
   `snowin-org/snowin` (using `CITATION.cff` as the metadata source), then
   publish the GitHub Release from the tag with matching `CHANGELOG.md` notes.
3. Verify the Zenodo deposit, creators (Jack Tarricone and Zachary Hoppinen),
   Apache-2.0 license, and minted version-specific DOI. Cite that version DOI in
   manuscripts, and add confirmed DOI links to `README.md` / `CITATION.cff` on
   `main` in a follow-up commit without rewriting the release tag.
4. Publish the checked `sdist` and `wheel` to PyPI via an explicit
   **Actions → Release → Run workflow** dispatch on the `v0.1.0` tag with
   `publish_pypi=true` (requires PyPI Trusted Publishing configured for
   `snowin-org/snowin`, workflow `release.yml`, environment `pypi`). Verify
   installation in a clean environment (`pip install snowin`).
5. Submit a `conda-forge` staged-recipes feedstock PR (`noarch: python`, core
   dependencies `numpy`, `xarray`) once the PyPI `sdist` is live.

## Authorship, licensing, and archive hygiene

- **Authors:** Jack Tarricone (`0000-0001-9499-3354`) and Zachary Hoppinen
  (`0000-0003-0916-7774`), synchronized across `pyproject.toml`,
  `CITATION.cff`, and `README.md`.
- **License & sample data:** Source code and project-authored documentation are
  licensed under Apache-2.0 (`LICENSE`). The bundled ASF sample crop in
  `notebooks/data/nisar_sample_gunw_crop.h5` retains its full provenance and
  SHA-256 record in [`notebooks/data/README.md`](../notebooks/data/README.md)
  and is cleared for redistribution as a format-demonstration fixture.
- **Manuscript reproducibility:** Archive study-specific analysis repositories
  separately, pinning the exact released `snowin` version (e.g.,
  `snowin==0.1.0`) or commit SHA, dependency environment, input provenance, and
  figure-generation instructions. Describe pairwise and cumulative dSWE as
  changes relative to a radar epoch, not as absolute SWE.

GitHub/Zenodo archiving does not require PyPI publication. Version tags build
distributions automatically; publishing to PyPI remains an explicit maintainer
workflow dispatch on the version tag with `publish_pypi` enabled.
