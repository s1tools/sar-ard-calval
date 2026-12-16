# Coregistration test report

The notebooks download OPERA products with `asf-search`, which requires NASA Earthdata credentials in `~/.netrc` (see the root README).

## Creating the karios environment

You can see the script `install.sh`:

```bash
./install.sh
```

It installs the karios dependencies. The `karios-environment.yml` file is a copy
of the file in the karios repository, but with the added installation of the
repository from GitHub with a pinned commit. Also, the local dependencies are
installed on top of it.
The script `install.sh` either creates the conda environment `karios-test` or
updates it. It then installs an ipython kernel inside of it with the same name.

In JupyterLab, you need to select the correct kernel (`karios-test`) to run the
notebook.

## Creating the autoRIFT environment

The same approach is adopted for autoRIFT, with `install-autorift.sh` and
`autorift-environment.yml`. The conda env is called `autorift-test`, as is the
kernel that you need to select in JupyterLab.
