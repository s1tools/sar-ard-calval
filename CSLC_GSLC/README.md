# CSLC/GSLC test report code

Code behind the test report [AD3] of the OPERA GSLC (CSLC-S1) products [R1]. It implements:

- the image coregistration on a redundant graph: the first Cal/Val item of Section 4.1 of
  [AD1] and the method of Section 2.1.2 of [AD2];
- the InSAR phase discontinuities at the burst edges (Las Vegas): package
  `phase_discontinuities` and the second Las Vegas driver.

It produces the results of [AD3].

## Applicable documents

- [AD1]: SAR ARD Cal/Val Plan For Coregistered and Geocoded Single Look Complex
  (CSLC/GSLC) Products, Issue 0.3
- [AD2]: SAR ARD Cal/Val ATBD For Coregistered and Geocoded Single Look Complex
  (CSLC/GSLC) Products, Issue 0.3
- [AD3]: SAR ARD Cal/Val test report For Coregistered and Geocoded Single Look Complex
  (CSLC/GSLC) Products, Issue 0.2

## Overview

For each pair of images of the graph, KARIOS [R2] measures the offsets between the two images.
The offsets of every image with respect to a reference image are then estimated by
inverting the graph of the pairs, and the pass/fail tests of [AD1] are applied
on the pairs and on the stack.

The products are downloaded with `asf-search`, which requires NASA Earthdata credentials
in `~/.netrc`:

```
machine urs.earthdata.nasa.gov
    login <your_earthdata_username>
    password <your_earthdata_password>
```

Never commit this file or your credentials.

## Environment

```bash
./install.sh
```

creates (or updates) the conda environment `karios3-test` from `karios-environment.yml`
(KARIOS 3.0.0, pinned from GitHub, and the dependencies of the code) and installs a Jupyter
kernel with the same name. Select that kernel to run the notebook.

## Running

The workflow is the same in the script and in the notebook, which has the same cells:

- `coreg_gslc_karios.py`: a script in the `# %%` cell format. Run it from this folder with
  the python of the environment, or cell by cell in an editor.
- `coreg_gslc_karios.ipynb`: the same cells as a notebook. It is written by hand from the
  script.

The first cells set the parameters (the baseline run of the test report: Phoenix, burst
`T093_197804_IW3`, year 2020, K = 3, L1 estimator, inverse standard deviation weights, block
scope with blocks of 100 pixels) and the steps to run, `STEPS`:

| Step | What it does |
| --- | --- |
| `Step.DOWNLOAD` | downloads the products |
| `Step.PREPROCESS` | prepares the KARIOS inputs: detected, filtered images and nodata masks |
| `Step.KARIOS` | runs KARIOS on each pair (the slowest step, about 15 minutes for 75 pairs) |
| `Step.INVERT` | aggregates the KARIOS results, inverts the graph, applies the pass/fail tests, and writes the tables and the plots (fast) |

The search of the products and the construction of the graph always run. A step skips the
pairs and the images that are already done, unless `FORCE = True` (see below). The cells
"Report" at the end print the tables and show the figures of the report from the outputs of
the run. The pass/fail result of the pairs and of the stack is reported at the end, after
all the outputs are written.

The paths of the data are set at the top of the script (`base_path`). Several graph
parameters can be given at once (`graph_params_list`): the preprocessing and KARIOS then
run on the union of the pairs, and each parameter set has its own inversion outputs.

### Two consecutive bursts (Las Vegas)

`coreg_gslc_karios_las_vegas.py` runs the same pipeline once per burst for two consecutive
bursts of the same swath (`T071_151216_IW1`, `T071_151217_IW1`), on the dates where both are
available (first step of the validation of the InSAR phase discontinuities at the burst
edges). Then `discontinuity_gslc_las_vegas.py` (run after it) checks that it ran, downloads
the static layers of the bursts (CSLC-S1-STATIC, one product per burst), converts the offsets
of the pairs (differences of the inverted offsets of the images) to meters in the azimuth
direction, computes the ambiguity band of the azimuth offset from the Doppler difference of
the two bursts, and estimates the phase discontinuity of each pair. The azimuth offset it
gives (Equation 12) is known modulo 2 ambiguity bands: it is moved to the branch closest to
the KARIOS offsets of the bursts (`ambiguity_cycles` in the outputs), so the pairs whose offset
is out of the band are not excluded. KARIOS must be within one band of the true offset, and
`karios_bursts_agree` flags the pairs where the two bursts disagree by more than a band. The
pass/fail flag stays on the raw phase discontinuity.

### Completion markers

Each step writes its outputs to a temporary file and a marker file when it is complete. The
marker holds a fingerprint of the parameters and of the markers of the inputs, so a step is
redone if its parameters changed or if it was interrupted. Forcing the preprocessing does
not invalidate the KARIOS results: after `FORCE = True` on `Step.PREPROCESS`, force
`Step.KARIOS` too.

## Outputs

```
intermediate_data/<track>/    preprocessed images and masks (per image and per pair)
output/<track>/<pol>/<ref>_<sec>/karios/    KARIOS outputs of a pair (plots, matching points)
output/<track>/summary/inversion_summary_<hash>/    outputs of one set of graph parameters
```

with, in each `inversion_summary_<hash>` folder (the hash identifies the graph parameters,
saved in `graph_params.json`): `stats_per_pair.csv` (mean and standard deviation of the
matching points of each pair and its test), `offsets_per_image.csv` (the offsets `Oi` and
`Ôi` of [AD2], columns `o_x`, `o_y` and `O_x`, `O_y`), `residuals_per_pair.csv`,
`stats_summary.csv` (stack statistics and test), `offset_pairs.png`, `offset_per_image.png`,
and, in the block scope, `offset_maps_<pol>.npz` and `offset_maps/` (one map per image).

The Las Vegas coregistration driver adds, in the same folder, `pair_statistics.csv` (statistics
of the offsets of the pairs: mean, largest absolute mean, standard deviations, number of points,
pair of the largest offset, pass count) and `inversion_statistics.csv` (the row of
`stats_summary.csv` with the number of blocks of the grid and of inverted blocks), and, in
`output/burst_consistency/`, the comparison of the two bursts (`pair_offsets_two_bursts.csv`,
`consistency_statistics.csv` with correlation, slope and differences, `consistency_bursts.png`).

The phase discontinuity driver writes in `output/phase_discontinuities/`, one folder per pair
(`<date1>_<date2>/`: `statistics.csv`, `coherence_statistics.csv`, `karios_azimuth_offsets.csv`,
`karios_comparison.csv`, `source_metadata.csv`, `parameters.json`, `interferograms.png`,
`centered_phase.png`, and the rasters if `save_rasters` is set) and the files of all the pairs:
`summary.csv`, `pair_statistics_counts.csv` and `pair_statistics_distributions.csv` (fraction
of pairs that pass, distributions of the metrics), `azimuth_offsets_per_date.csv` and
`azimuth_offsets_residuals.csv` (inversion of the offsets of the pairs), and the statistics by
satellite used in the test report: `statistics_by_pair_group.csv` (all, passing, failing,
same satellite, different satellites, each combination of satellites of the two dates, with the
fit P = slope K + intercept of the offsets of the phase against KARIOS), `statistics_by_satellite.csv`
(offsets of the dates by satellite) and `satellite_bias_fit.csv` (fit P = a K + bj - bi with
a constant per satellite), plus the summary and scatter figures.

## Notation

The code follows the notation of [AD2]: `o_x`, `o_y` are the offsets `Oi` of each image
with respect to the reference image, averaged over the inverted blocks or pixels, and
`O_x`, `O_y` are the offsets `Ôi = Oi − temporal_median(Oi)` with respect to the median image.
All the offsets and thresholds are in pixels of the product grid, per axis. The thresholds
are in `PassFailParams` (`pair_max_offset_mean` = μmax, `pair_max_offset_std` = σmax,
`Omax`).

## Modules

The modules are in two packages, imported from this folder (the drivers and the tests run
from it): `coregistration` (the pipeline of the pairs on a redundant graph) and
`phase_discontinuities` (the InSAR phase discontinuities at the burst edges).

Package `coregistration`:

| Module | Content |
| --- | --- |
| `params.py` | parameters (preprocessing, KARIOS, graph, pass/fail thresholds) and paths |
| `products.py` | search, download and reading of the products |
| `graph.py` | nodes (images) and edges (pairs) of the redundant graph |
| `grid.py` | common grid of the products, binning of the offsets on blocks |
| `resample.py`, `preprocessing.py` | zoom, detection, filtering and decimation of the images, masks |
| `karios_run.py` | KARIOS on each pair, corrected circular error plot, statistics of the pairs |
| `inversion.py` | L2, L1 (IRLS and linear programming) estimators of the graph inversion |
| `analysis.py` | arc weights, inversion of the stack, per-image test, stack statistics |
| `inversion_run.py`, `plotting.py` | outputs and plots of one inversion |
| `completion.py` | completion markers and atomic writes |

Package `phase_discontinuities`:

| Module | Content |
| --- | --- |
| `metadata.py` | radar geometry and Doppler model of the bursts from the CSLC-S1 metadata, Doppler difference in the azimuth overlap of two consecutive bursts, ground azimuth pixel spacing, ambiguity band |
| `azimuth.py` | offsets of the pairs in the azimuth direction in meters, from the line of sight of the CSLC-S1-STATIC products |
| `overlap.py` | common grid of two bursts and their overlap, without resampling |
| `coherence.py` | coherence of two complex images in a moving window (NaN excluded) |
| `params.py` | parameters and pass/fail thresholds of the phase discontinuity metric |
| `discontinuity.py` | mask of the coherent pixels, phase discontinuity and centered phase (ATBD 2.2, Equations 9 to 11) |
| `burst_edge.py` | `estimate_phase_discontinuity`: the whole method of Table 2.3 from the four products (overlap, interferograms, coherence, phase discontinuity, sigma_c, pass/fail, optional azimuth offset compared with KARIOS), with its figures and csv outputs |
| `burst_products.py` | `BurstProducts`: the products of a burst at the two dates of a pair |
| `inversion.py` | inversion of the azimuth offsets of the pairs of dates (offset of each date with respect to the reference date), with the estimator, weights and reference of the coregistration |
| `pair_outputs.py` | outputs of a pair of dates (folder, files, check that a pair is already done), row of the summary of the pairs read from the files, and statistics over the pairs |
| `source_metadata.py` | `SourceMetadataProvider` (abstract) and `OPERASourceMetadataProvider`: Delta_f_ovl, azimuth time interval and pixel spacing of the source product, for the conversion of the phase discontinuity into an azimuth offset |
| `plotting.py` | figures of the metric |
| `summary_plots.py` | summary figures of all the pairs: phi_disc against sigma_c with the thresholds, azimuth offset of each date (phase discontinuity and KARIOS), matrices of the pairs |
| `satellite_statistics.py` | statistics by satellite for the stacks that mix satellites: metrics by group of pairs, offsets of the dates by satellite, fit of the offsets of the phase against KARIOS with a constant per satellite |

Drivers: `coreg_gslc_karios.py` (Phoenix, baseline of the test report),
`coreg_gslc_karios_las_vegas.py` and `discontinuity_gslc_las_vegas.py` (Las Vegas, two
consecutive bursts; the second one reads the outputs of the first), with the configuration
they share in `las_vegas_config.py`. It holds one configuration per dataset (`S1C-S1D-2026`,
2026, and `S1A-S1B-2020`, 2020, each with its own base folder, period and graph): the drivers use
`ACTIVE` or the one named by the environment variable `LAS_VEGAS_CONFIG`.

## Tests

```bash
python -m pytest -q tests
```

from this folder (the modules are imported from it), with the python of the environment
`karios3-test`. The tests are synthetic and need neither
data nor KARIOS runs.

## References

- [R1]: NASA/JPL/OPERA, “OPERA Co-registered Single Look Complex from Sentinel-1 validated
  product (Version 1).” NASA Alaska Satellite Facility Distributed Active Archive Center, 2023.
  https://doi.org/10.5067/SNWG/OPERA_L2_CSLC-S1_V1.
- [R2]: S. Saunier, P. Canonici, J. Louis, V. Debaecker, and C. Albinet, "KARIOS : A fast &
  efficient open source tool for geometric deformation analysis," Jan. 31, 2024.
  https://doi.org/10.5281/zenodo.10598329.
