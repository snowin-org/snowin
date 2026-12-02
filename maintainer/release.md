# Independent acceptance review and release sequence

SnowIn remains pre-0.1 until Zach and Ross have independently run and reviewed
the current commit. The next step is acceptance review, not release packaging.

## Zach and Ross acceptance review

Each reviewer should independently clone or fetch the current SnowIn commit,
create a fresh environment, install the package with the `nisar`, `geometry`,
and `dask` extras plus development and notebook tools, and run the automated
checks documented in [development](development.md). Each reviewer should then:

1. Run Notebook 01 and confirm it remains synthetic and offline.
2. Run Notebook 02 in bundled-sample mode.
3. Run Notebook 02 with a real NISAR GUNW and matching NISAR-modified
   Copernicus DEM, when suitable data are available.
4. Inspect phase orientation, incidence geometry, DEM vertical-reference
   metadata, and dSWE sign and magnitude.
5. Compare results with an independent trusted implementation or calculation,
   rather than only with output derived from SnowIn.
6. Report unexpected behavior and observations that need resolving.

Do not add private data paths, credentials, or large research products to the
repository. A Colorado acceptance case can be used when it is already
available to the reviewer.

## Deferred release checklist

Only after both reviews are complete and their findings are resolved should a
separate release decision and packaging task begin. That later task should:

1. Start from a clean main or release branch and confirm the reviewed commit.
2. Review the supported Dataset variables, attributes, and public API for the
   release; record the schema version.
3. Run tests, coverage, Ruff, package build, wheel smoke checks, and worked
   notebooks from the release environment. Run documentation-site checks if
   the deferred documentation site has been reinstated.
4. Check the version in pyproject.toml, snowin.__version__, CHANGELOG.md, and
   CITATION.cff. Confirm Python and runtime dependency floors and license data.
5. Build the sdist and wheel with python -m build; inspect their contents and
   run python -m twine check dist/*.
6. Install the wheel in a new temporary environment with base dependencies.
   Check imports, a synthetic dSWE call, and useful optional-extra errors.
7. Create and push an annotated version tag at the reviewed commit.
8. Create the GitHub Release from that tag with the matching changelog notes.
9. Verify the Zenodo archive, metadata, and version-specific DOI as described
   below. Cite the exact archived software version in the manuscript.
10. Optionally publish the checked sdist and wheel to PyPI using the explicit
    Release workflow dispatch on the version tag after configuring Trusted
    Publishing. Verify the published install and documentation links.
11. Begin conda-forge packaging as a separate recipe and review, if desired.

Keep credentials out of this repository. Describe pairwise and cumulative
dSWE as changes relative to a radar epoch, not as absolute SWE.

## Institutional and licensing checks before archiving

- [ ] Confirm IP ownership and release authority with the applicable award
  administrator and technology transfer office (UMD/ESSIC and NASA as
  applicable). Review award and contributor terms, applicability of the UMD
  blanket IP waiver, and NASA invention reporting or software release
  requirements. Record nonpublic approvals internally.
- [ ] Confirm software authorship, contributor authorization, funding
  acknowledgments and required third-party notices. Add NOTICE only where
  appropriate; do not assert unverified ownership.
- [ ] Audit dependency licenses and any vendored material. Confirm
  redistribution rights for the [bundled ASF sample crop](../notebooks/data/README.md).
  If rights cannot be confirmed, replace the fixture or provide a reproducible
  acquisition procedure.
- [ ] Review the complete archive for secrets, unnecessary artifacts and
  data redistribution restrictions.
- [ ] Validate CITATION.cff; synchronize authors, version, and actual release
  date with package metadata and changelog. Do not invent a DOI or release date.

Institutional references: [NASA software release policy](https://nodis3.gsfc.nasa.gov/displayDir.cfm?Internal_ID=N_PR_2210_001E_&page_name=main),
[NASA science information policy](https://science.nasa.gov/researchers/science-information-policy/),
[NASA invention reporting](https://invention.nasa.gov/),
[UMD intellectual property policy](https://policies.umd.edu/research/university-of-maryland-intellectual-property-policy),
and [UMD IP waiver guidance](https://ora.umd.edu/sponsored-research-toolbox/um-resources/intellectual-property-ip-policy-waivers).
These references do not establish authorization for a specific award or contribution.

## Zenodo and manuscript submission

- [ ] Sign in to [Zenodo](https://zenodo.org/), link ORCID, and enable
  snowin-org/snowin in [GitHub integration settings](https://zenodo.org/account/settings/github/).
  Organization authorization may be required.
- [ ] Maintain CITATION.cff as the archive metadata source unless specific
  Zenodo metadata requirements warrant a .zenodo.json override.
- [ ] Publish the authorized GitHub release from the independently reviewed
  commit, with a tag matching the package version (e.g. v0.1.0).
- [ ] Verify the Zenodo deposit, creators, license and version-specific DOI.
  Cite that DOI in the manuscript; use the concept DOI for general project
  references where appropriate. Add confirmed DOI links to README and citation
  metadata on the development branch without rewriting the release tag.
- [ ] Archive manuscript-specific analysis separately, with the exact SnowIn
  version or commit, dependency environment, input provenance, processing
  configuration and figure-generation instructions.

GitHub/Zenodo archiving does not require PyPI publication. Version tags build
distributions automatically; publishing to PyPI requires an explicit workflow
dispatch on the intended tag with publish_pypi enabled and Trusted Publishing
configured. Do not mark external approvals, acceptance reviews or archiving
complete until verified.
