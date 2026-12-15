# DEM vertical datums

NISAR GUNW radar-grid `heightAboveEllipsoid` values use WGS84 ellipsoidal
heights. For NISAR terrain-local incidence, SnowIn recommends the official
[Modified Copernicus DEM for NISAR](https://nisar-docs.asf.alaska.edu/nisar-dem/)
and `dem_source="nisar_cop30"`. It is derived from Copernicus DEM GLO-30 and
modified for NISAR processing, including vertical reference from the EGM2008
geoid to the WGS84 ellipsoid. Ordinary public Copernicus GLO-30 is a different product and
normally has EGM2008 orthometric heights. A file labelled “Copernicus DEM” is
not automatically equivalent to the NISAR-modified product. Horizontal
reprojection does not change a DEM's vertical reference.

SnowIn computes local incidence from the GUNW LOS vectors and a caller-supplied
prepared DEM. It does not discover, download, mosaic, or cache DEM tiles. The
dem_source argument declares the prepared product and its expected vertical
datum:

- nisar_cop30: NISAR-modified Copernicus DEM, ellipsoidal;
- cop30: Copernicus GLO-30, orthometric;
- tandem30: TanDEM-X 30 m, WGS84-G1150 ellipsoidal;
- srtm30: SRTM 30 m, normally EGM96 orthometric.

DEM elevations must be in metres. An xarray `DataArray` must declare metre
units; a raster's declared band units must also be metres. If a raster omits
band units, SnowIn relies on the explicitly selected `dem_source` product
declaration. DEM x/y coordinates must be finite, monotonic, and regularly
spaced so terrain gradients and raster transforms use the stated grid.

Pass the prepared file or same-grid DataArray through `dem` (using the default
`incidence_source="dem_local"`). For example:

```python
add_gunw_incidence(
    pair,
    gunw_path,
    dem="/data/nisar_modified_cop30.tif",
    dem_source="nisar_cop30",
    require_vertical_datum_match=True,
    include_terrain_geometry=True,
)
```

For orthometric input (`dem_source="cop30"` or `"srtm30"`), provide an
appropriate geoid undulation through `vertical_correction_m` (used consistently
across `compute_local_incidence()`, `compute_gunw_incidence()`,
`add_gunw_incidence()`, `interpolate_radar_grid_to_dem()`, and
`apply_phase_corrections()`). SnowIn applies `h = H + N` before LOS or 3-D
radar-grid interpolation and records the correction source in output metadata.
Passing `vertical_correction_m` alongside an ellipsoidal DEM (`nisar_cop30`,
`tandem30`, or `height_reference="ellipsoidal"`) raises a `ValueError` instead
of double-applying a geoid correction. GeoTIFFs whose compound vertical CRS
(e.g., EGM2008, EGM96, NAVD88) contradicts `dem_source` are also rejected. Set
`require_vertical_datum_match=True` to fail rather than proceed with unmatched
vertical datums.

When a raster omits compound vertical CRS metadata, `dem_source` records the
caller's DEM selection and cannot independently verify an unlabeled external
file's vertical datum. Record where the prepared file came from, its coverage,
CRS, resolution, no-data handling, and vertical datum.

References:

- [Copernicus DEM processing documentation](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM.html)
- [NISAR modified Copernicus DEM documentation](https://hyp3-docs.asf.alaska.edu/nisar-docs/nisar-dem/)
- [TanDEM-X DEM product specification](https://tandemx-science.dlr.de/pdfs/TD-GS-PS-0021_DEM-Product-Specification_v3.1.pdf)
