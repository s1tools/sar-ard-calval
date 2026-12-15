# SAR ARD Calibration/Validation

This repository contains code and notebooks for the calibration and validation
(Cal/Val) of SAR analysis-ready data (ARD) products.

The code delivered here allows reproducing the test reports of the ESA GenCP project.

## Contents

The `NRB` folder holds the assessments of NRB (normalised radar backscatter) products, using OPERA RTC-S1 (Sentinel-1) products as input:

| Folder                                                               | Purpose                                                                                                                                                |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [`NRB/flattening`](NRB/flattening/README.md) | Foreslope / backslope (flattening) assessment of radiometric terrain correction, with layover, shadow and land cover masks (Borneo and Vermont sites). |
| [`NRB/relative-geolocation`](NRB/relative-geolocation/README.md)           | Relative geolocation / co-registration assessment with KARIOS and autoRIFT (Johannesburg site).                                                        |

The `CSLC_GSLC` folder holds the assessments of CSLC/GSLC (coregistered and geocoded single look complex) products, using OPERA CSLC-S1 (Sentinel-1) products as input:

| Folder                                           | Purpose                                                                                                                                  |
| ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| [`CSLC_GSLC`](CSLC_GSLC/README.md)   | Image coregistration assessment on a redundant graph of pairs, with KARIOS and a graph inversion, with pass/fail tests (Phoenix site), and InSAR phase discontinuities at the burst edges (Las Vegas site). |

Each folder has its own README with setup instructions.

## Data access (NASA Earthdata Login)

The notebooks download OPERA RTC-S1 and CSLC-S1 products from the ASF DAAC with `asf-search`.
These downloads require a free [NASA Earthdata Login](https://urs.earthdata.nasa.gov/)
account. The notebooks do not contain any credentials: put yours in a `~/.netrc`
file:

```
machine urs.earthdata.nasa.gov
    login <your_earthdata_username>
    password <your_earthdata_password>
```

Never commit this file or your credentials to the repository.

## Disclaimer

This is research code. It is provided "as is", without warranty of any kind,
express or implied, and with no guarantee of correctness, fitness for a
particular purpose, or support. Use it at your own risk.

## License

The source code is licensed under the Apache License 2.0 (see [`LICENSE`](LICENSE)).
Parts of the code are adapted from other Apache 2.0 projects (eos-sar, autoRIFT,
calval-RTC, KARIOS); see [`NOTICE`](NOTICE) for the attributions.
The input data, and the outputs derived from them, keep their providers' terms:
see [`DATA_LICENSES.md`](DATA_LICENSES.md). The notebooks are committed **with
their outputs** (plots, maps, tables, logs), as run for the test reports. These
outputs are derived from the third-party datasets, so they are not covered by the
Apache License 2.0 and the attribution notices in `DATA_LICENSES.md` apply to
them. You can rerun the notebooks to reproduce or update the outputs. If you
publish results (reports, slides, figures), include the attribution notices
listed in `DATA_LICENSES.md`.
