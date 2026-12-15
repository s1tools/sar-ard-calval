# Flattening

## Running the notebooks in the correct environment

This repo is managed by [uv](https://docs.astral.sh/uv/). The `pyproject.toml`
is included as well as the `uv.lock` with the exact version of each package used.
`jupyter` is specified as a dev dependency, so you can just do:

```bash
uv run --all-extras jupyter lab
```

And then run the notebooks.

## Note on input files

The notebooks require some input data:

- Some are downloaded by python packages:
  - DEM via `dem-stitcher`
  - OPERA products via `asf-search` (requires NASA Earthdata credentials in `~/.netrc`, see the root README)
- Some need to be downloaded manually and placed in the correct folder/referenced
  in the notebook:
  - State Vectors
  - Land Cover
  - For Vermont, the OPERA RTC database csv.
