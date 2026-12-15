# Data licenses and attribution

The Apache License 2.0 (see `LICENSE`) covers the **source code** of this
repository only. The notebooks use the third-party datasets below. The
notebooks are distributed **with their outputs** (plots, maps, tables, logs),
which are derived from these datasets, as are the outputs you generate by
rerunning them. Those datasets and derived outputs, including the outputs
embedded in the notebooks, remain under the terms of their providers and are not
covered by the Apache License 2.0. No raw input data is distributed in this
repository.

The organisations in charge of the Copernicus programme by law or by delegation
do not incur any liability for any use of the Copernicus WorldDEM-30, Copernicus
Sentinel data or Copernicus Global Land Service data.

## Datasets

### OPERA RTC-S1 (Sentinel-1 radiometrically terrain corrected backscatter)
- Used in: `flattening` and `relative-geolocation`.
- Provider: NASA/JPL OPERA, distributed by the NASA Alaska Satellite Facility
  (ASF) DAAC.
- Terms: EOSDIS Data Use Policy, free and open
  (https://www.earthdata.nasa.gov/learn/use-data/data-use-policy/). Cite the dataset.
- Citation: NASA/JPL/OPERA (2023). OPERA Radiometric Terrain Corrected SAR
  Backscatter from Sentinel-1 validated product (Version 1) [Data set]. NASA
  Alaska Satellite Facility Distributed Active Archive Center.
  doi:10.5067/SNWG/OPERA_L2_RTC-S1_V1
- Contains modified Copernicus Sentinel data (see Sentinel-1 below).
- Vermont notebook: product ids come from the OPERA Cal/Val table
  `opera_rtc_table.csv` of https://github.com/OPERA-Cal-Val/calval-RTC
  (Apache License 2.0).

### OPERA CSLC-S1 (Sentinel-1 co-registered single look complex)
- Used in: `CSLC_GSLC`.
- Provider: NASA/JPL OPERA, distributed by the NASA Alaska Satellite Facility
  (ASF) DAAC.
- Terms: EOSDIS Data Use Policy, free and open
  (https://www.earthdata.nasa.gov/learn/use-data/data-use-policy/). Cite the dataset.
- Citation: NASA/JPL/OPERA (2023). OPERA Co-registered Single Look Complex from
  Sentinel-1 validated product (Version 1) [Data set]. NASA Alaska Satellite
  Facility Distributed Active Archive Center.
  doi:10.5067/SNWG/OPERA_L2_CSLC-S1_V1
- Contains modified Copernicus Sentinel data (see Sentinel-1 below).

### Sentinel-1 data and precise orbit files (POEORB / state vectors)
- Used in: `flattening` (orbit files) and, through OPERA products,
  `relative-geolocation` and `CSLC_GSLC`.
- Provider: ESA / European Union, Copernicus programme.
- Terms: Legal notice on the use of Copernicus Sentinel Data and Service
  Information (free, full and open access), ESA/PB-EO(2013)30 rev. 1:
  https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice
- Required notice for modified data: "Contains modified Copernicus Sentinel data
  [year]". Years used: 2019 (Borneo notebook), 2020 (Johannesburg notebooks),
  2021 (Vermont notebook), 2020 (CSLC_GSLC notebook).

### Copernicus DEM GLO-30 (retrieved through `dem-stitcher`)
- Used in: `flattening` and `relative-geolocation`.
- Provider: European Union / ESA. Produced from TanDEM-X data by Airbus Defence
  and Space GmbH.
- Terms: Licence for the use of the Copernicus WorldDEM-30:
  https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf
- Required notice (data adapted or modified, as in the notebooks):
  "produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus
  Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European
  Union and ESA; all rights reserved"
- Required disclaimer: "The organisations in charge of the Copernicus programme
  by law or by delegation do not incur any liability for any use of the
  Copernicus WorldDEM-30".
- Anyone who redistributes this repository, DEM-derived outputs or the DEM itself
  must pass on these obligations to subsequent users. The DEM must not be
  redistributed beyond what the licence allows, and some country tiles are
  restricted to authorised user categories.

### Copernicus Global Land Service Land Cover 100 m, collection 3, epoch 2019
- Used in: `flattening`.
- File used: `PROBAV_LC100_global_v3.1.2_2019-nrt_Discrete-Classification-map_EPSG-4326.tif`,
  downloaded from the Copernicus Data Space Ecosystem.
- Provider: Copernicus Global Land Service (VITO NV and partners).
- Terms: free and open under the Copernicus data policy; attribution to the
  Copernicus Global Land Service is required.
- Citation: Buchhorn, M.; Smets, B.; et al. Copernicus Global Land Service: Land
  Cover 100m: collection 3: epoch 2019: Globe [Data set].
- Credit line: "Contains the CGLS Land Cover 100m product courtesy of the
  Copernicus Global Land Service."
- Changes: the raster was reprojected to the OPERA grid and reduced to selected
  classes.

## Obligations for users of this repository
- Downloading the data requires accepting the providers' terms (for example a
  NASA Earthdata login for ASF downloads and acceptance of the Copernicus DEM licence).
- The notebooks already contain outputs derived from the datasets above. If you
  redistribute them, keep these notices with them, including the "modified
  Copernicus Sentinel data", Copernicus WorldDEM-30 and CGLS credit lines.
- If you rerun the notebooks and publish new outputs, keep these notices with
  them.
