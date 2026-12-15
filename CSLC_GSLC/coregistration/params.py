"""Parameters and paths of the GSLC coregistration validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from karios.core.configuration import ProcessingConfiguration

from coregistration.completion import fingerprint
from coregistration.inversion import Estimator, L2Estimator

if TYPE_CHECKING:
    from coregistration.graph import Node


@dataclass(frozen=True)
class GSLCProductInputPath:
    """
    Where to read a product (one polarization): rasterio/GDAL dataset names, so that the
    products are not tied to a file layout (see opera_cslc_product_path for the OPERA CSLC-S1).
    """

    product_id: str
    polarization: str
    """
    The single polarization contained in the product, e.g. VV.
    """
    complex_backscatter_path: str
    """
    Dataset name of the complex backscatter, georeferenced, e.g. for the OPERA CSLC:
    NETCDF:"file.h5"://data/VV (the NETCDF driver exposes the georeferencing metadata,
    the HDF5 driver does not).
    """
    azimuth_carrier_phase_path: str | None = None
    """
    Dataset name of the azimuth carrier phase (radians, same grid as the backscatter), or None.
    """
    flattening_phase_path: str | None = None
    """
    Dataset name of the flattening phase (radians, same grid as the backscatter), or None.
    """

    @property
    def has_phase_layers(self) -> bool:
        """
        True if both phases are available: the complex backscatter is then unflattened and
        deramped, zoomed, detected, filtered and decimated (resample.detect). Otherwise the
        plain amplitude, intensity or dB is taken (resample.detect_plain).
        """
        return (
            self.azimuth_carrier_phase_path is not None
            and self.flattening_phase_path is not None
        )


def opera_cslc_product_path(
    product_id: str, h5_path: Path, polarization: str, use_phase_layers: bool = True
) -> GSLCProductInputPath:
    """
    Paths of an OPERA CSLC-S1 product (.h5 file, one polarization). With
    use_phase_layers=False the paths of the azimuth carrier phase and of the flattening
    phase are None, which disables the zoom, the filter and the decimation: the plain
    amplitude, intensity or dB is taken.
    """
    h5 = f'NETCDF:"{h5_path}"://data/'
    return GSLCProductInputPath(
        product_id,
        polarization,
        complex_backscatter_path=f"{h5}{polarization}",
        azimuth_carrier_phase_path=f"{h5}azimuth_carrier_phase" if use_phase_layers else None,
        flattening_phase_path=f"{h5}flattening_phase" if use_phase_layers else None,
    )


@dataclass(frozen=True)
class IntermediatePaths:
    intermediate_dir: Path

    def __post_init__(self):
        self.intermediate_dir.mkdir(parents=True, exist_ok=True)

    def get_backscatter_path(self, node: Node, pol: str) -> Path:
        assert pol == node.product_path.polarization

        outdir = self.intermediate_dir / "backscatter" / node.product_id
        outdir.mkdir(parents=True, exist_ok=True)

        return outdir / f"{node.short_id}_{pol}.tif"

    def get_mask_path(self, node: Node, pol: str) -> Path:
        assert pol == node.product_path.polarization

        outdir = self.intermediate_dir / "masks" / node.product_id
        outdir.mkdir(parents=True, exist_ok=True)

        return outdir / f"{node.short_id}_{pol}.tif"

    def get_node_done_path(self, node: Node, pol: str) -> Path:
        """Completion marker of the preprocessing of the node (image and mask)."""
        return self.get_backscatter_path(node, pol).with_suffix(".done")

    def get_edge_mask_done_path(self, node1: Node, node2: Node, pol: str) -> Path:
        """Completion marker of the edge mask."""
        return self.get_edge_mask_path(node1, node2, pol).with_suffix(".done")

    def get_edge_mask_path(self, node1: Node, node2: Node, pol: str) -> Path:
        assert pol == node1.product_path.polarization
        assert pol == node2.product_path.polarization

        outdir = self.intermediate_dir / "edge_masks"
        outdir.mkdir(parents=True, exist_ok=True)

        return outdir / f"{node1.short_id}_{node2.short_id}_{pol}.tif"


@dataclass(frozen=True)
class OutputPaths:
    outdir: Path

    def __post_init__(self):
        self.outdir.mkdir(parents=True, exist_ok=True)

    def get_karios_edge_dir(self, node1: Node, node2: Node, pol: str) -> Path:
        assert pol == node1.product_path.polarization
        assert pol == node2.product_path.polarization

        edge_dir = self.outdir / pol / f"{node1.short_id}_{node2.short_id}" / "karios"
        edge_dir.mkdir(parents=True, exist_ok=True)

        return edge_dir

    def get_karios_done_path(self, node1: Node, node2: Node, pol: str) -> Path:
        """Completion marker of the KARIOS run of the pair."""
        return self.get_karios_edge_dir(node1, node2, pol) / "done"

    def get_karios_points_csv(self, node1: Node, node2: Node, pol: str) -> Path:
        """
        KARIOS matching points of the pair (reference node1, monitored node2). The name
        is the one written by KARIOS: monitored image first, then reference image.
        """
        name = f"KLT_matcher_{node2.short_id}_{pol}_{node1.short_id}_{pol}.csv"
        return self.get_karios_edge_dir(node1, node2, pol) / name

    @property
    def summary_dir(self):
        summary_dir = self.outdir / "summary"
        summary_dir.mkdir(exist_ok=True)
        return summary_dir

    def get_inversion_paths(self, graph_params: RedundantGraphParams) -> InversionPaths:
        """
        Outputs of the inversion with graph_params: the folder summary/inversion_summary_{hash},
        where hash identifies graph_params (see graph_params_hash).
        """
        return InversionPaths(
            self.summary_dir / f"inversion_summary_{graph_params_hash(graph_params)}"
        )


@dataclass(frozen=True)
class InversionPaths:
    """
    Outputs of the inversion of the graph of the pair offsets with one set of
    RedundantGraphParams (see OutputPaths.get_inversion_paths): the pair statistics (they
    depend on the edges of the graph), the offsets of the images, the offset maps, the
    plots and the parameters.
    """

    inversion_dir: Path

    def __post_init__(self):
        self.inversion_dir.mkdir(parents=True, exist_ok=True)

    @property
    def graph_params_json(self):
        return self.inversion_dir / "graph_params.json"

    @property
    def stats_per_pair_csv(self):
        return self.inversion_dir / "stats_per_pair.csv"

    @property
    def residuals_per_pair_csv(self):
        return self.inversion_dir / "residuals_per_pair.csv"

    @property
    def stats_summary_csv(self):
        return self.inversion_dir / "stats_summary.csv"

    @property
    def offsets_per_image_csv(self):
        return self.inversion_dir / "offsets_per_image.csv"

    @property
    def offset_maps_dir(self):
        d = self.inversion_dir / "offset_maps"
        d.mkdir(exist_ok=True)
        return d

    def get_offset_maps_npz(self, pol: str):
        return self.inversion_dir / f"offset_maps_{pol}.npz"

    def get_offset_pixels_npz(self, pol: str):
        return self.inversion_dir / f"offset_pixels_{pol}.npz"

    @property
    def offset_pairs_plot(self):
        return self.inversion_dir / "offset_pairs.png"

    @property
    def offset_per_image_plot(self):
        return self.inversion_dir / "offset_per_image.png"


@dataclass(frozen=True)
class ImagePreprocessingParams:
    scale: Literal["amplitude", "intensity", "dB"] = "amplitude"
    """
    Scale of the image derived from the complex backscatter:
    amplitude is |x|, intensity is |x|^2, dB is 10 log10(|x|^2) = 20 log10(|x|).
    """
    percentile: float = 1
    as_uint8: bool = True
    zoom: int = 2
    """
    Integer zoom factor of the complex backscatter (Fourier zoom, after removing the
    azimuth carrier phase and the flattening phase) before the detection, see
    resample.detect. 2 avoids most of the aliasing of the modulus.
    """
    sigma: float = 0.75
    """
    Standard deviation, in pixels of the zoomed image, of the Gaussian anti-aliasing filter
    applied before the decimation back to the original grid (resample.decimate).
    """
    decimate: bool = True
    """
    True: filter and decimate back to the original grid (the preprocessed image has the
    shape of the grid). False: keep the detected image on the zoomed grid, without filter
    (sigma is ignored): the preprocessed images are zoom times larger in each direction,
    with pixels zoom times smaller. KARIOS then runs on these images (its parameters in
    pixels, such as matching_winsize, are in zoomed pixels), and the matching points are
    converted back to the pixels of the grid by dividing x0, y0, dx and dy by zoom (see
    image_zoom, karios_run.read_arc_points). Only for the products with the phase layers.
    """


@dataclass(frozen=True)
class PassFailParams:
    """
    Thresholds of the pass/fail tests. They are in pixels of the product grid, in x and in y
    (CalVal plan 4.1 and ATBD 2.1): for non-square pixels (e.g. 5 m in x, 10 m in y for
    OPERA CSLC-S1) the x and y thresholds are in pixels of each axis.
    """

    pair_max_offset_mean: float = 0.1
    """
    max |offset mean| for a pair of images, in pixels.
    """
    pair_max_offset_std: float = 0.2
    """
    max offset std for a pair of images, in pixels.
    """
    Omax: float = 0.1
    """
    max offset of each image of the stack, in pixels, relative to the median offset
    of the stack (ATBD 2.1.2): |Ôi| < Omax in x and y, with Ôi = Oi - temporal_median(Oi), for all images.
    """


@dataclass(frozen=True)
class RedundantGraphParams:
    """
    Parameters of the time series on a redundant graph (ATBD section 2.1.2).
    """

    K: int = 2
    """
    Number of following temporal neighbors connected to each image
    (image i is paired with i+1, ..., i+K). K=1 is a chain (no redundancy),
    K >= 2 gives a redundant graph. Must satisfy 1 <= K < N.
    """
    reference_index: int = 0
    """
    Index (in the date-sorted list of nodes) of the reference image, whose offset
    is set to 0. Default: the first image.
    """
    estimator: Estimator = L2Estimator()
    """
    Estimator used to invert the system A o + eps = t (loss function): L2Estimator
    (sum of squared residuals), or L1LinprogEstimator (sum of absolute residuals, exact
    solution by linear programming, preferred L1 estimator) or L1IRLSEstimator (sum of
    absolute residuals, approximate solution by IRLS, with its own parameters).
    """
    weighting: Literal["Uniform", "Inverse_Variance", "Inverse_Std"] = "Inverse_Variance"
    """
    Weights w_ij of the arcs in the loss: all equal (Uniform), or the inverse of the
    variance (Inverse_Variance, w = n / sigma^2) or of the standard deviation
    (Inverse_Std, w = sqrt(n) / sigma) of the arc offset estimates, with sigma the std
    of the matching points of the pair and n the number of points the arc estimate is
    the mean of. The residuals are standardized by their scale (ATBD 2.1.2): use
    Inverse_Variance with the L2 norm (L2Estimator) and Inverse_Std with the L1 norm
    (L1LinprogEstimator, L1IRLSEstimator).
    Combined with the estimator this gives the unweighted or weighted L2 or L1.
    """
    inversion_scope: Literal["global", "block", "pixel"] = "global"
    """
    Whether the inversion is made on the whole image (global, from the mean offset of
    each pair), on blocks, or on each pixel of the offset field.

    The pixel scope needs the offset fields of the pairs at the same locations, as with
    a dense matcher on a fixed grid (autoRIFT). It is not well suited to KARIOS, whose
    key points are detected in the reference image of each pair: only the pairs with
    the same reference image share their locations (about 97 % of the points), the other
    ones share about 5 % of them. On 4 products with K=2, only 961 of the 28252 pixels
    with a matching point (3.4 %) had a connected graph. Use the block scope with KARIOS.
    """
    block_size: int | None = None
    """
    Block size in pixels, only used (and then required) if inversion_scope == "block".
    """

    def __post_init__(self):
        assert self.K >= 1, "K must be >= 1"
        assert self.reference_index >= 0, "reference_index must be >= 0"
        if self.inversion_scope == "block":
            assert self.block_size, "block_size is required for inversion_scope='block'"


def graph_params_hash(graph_params: RedundantGraphParams) -> str:
    """Short hash of the graph parameters (stable across runs), used to name the outputs."""
    return fingerprint(graph_params)[:10]


def default_karios_processing_configuration() -> ProcessingConfiguration:
    return ProcessingConfiguration.from_dict(
        {
            "processing_configuration": {
                "shift_image_processing": {"bias_correction_min_threshold": 2},
                "klt_matching": {
                    "minDistance": 10,
                    "blocksize": 10,
                    "maxCorners": 10000,
                    "qualityLevel": 0.3,
                    "matching_winsize": 64,
                    "outliers_filtering": True,
                    "xStart": 0,
                    "tile_size": 2000000,
                    "laplacian_kernel_size": 7,
                    "laplacian_invert_polarity": False,
                    "maxLevel": 1,
                },
                "accuracy_analysis": {"confidence_threshold": 0.8},
            },
            "plot_configuration": {
                "overview": {
                    "fig_size": 12,
                    "shift_colormap": "bone_r",
                    "shift_auto_axes_limit": False,
                    "shift_axes_limit": 0.3,
                    "theta_colormap": "twilight_shifted",
                },
                "shift": {
                    "fig_size": 12,
                    "scatter_colormap": "Spectral",
                    "scatter_auto_limit": False,
                    "scatter_min_limit": -0.3,
                    "scatter_max_limit": 0.3,
                    "histo_mean_bin_size": 20,
                },
                "dem": {"fig_size": 12, "show_fliers": False, "histo_mean_bin_size": 100},
                "ce": {"fig_size": 9, "ce_scatter_colormap": "jet"},
            },
        }
    )


def default_karios_runtime_kwargs() -> dict:
    return dict(
        gen_kp_mask=False,
        gen_delta_raster=False,  # also dumps the Laplacian rasters (KLT gen_laplacian)
        generate_kp_chips=False,
        enable_large_shift_detection=False,
        no_values=None,
        pixel_size=None,
        title_prefix=None,
        laplacian_power=0,
    )


@dataclass(frozen=True)
class KariosParams:
    """
    Configuration of KARIOS (the image registration run on each pair).
    """

    processing_configuration: ProcessingConfiguration = field(
        default_factory=default_karios_processing_configuration
    )
    """
    KARIOS algorithm and plot configuration.
    """
    runtime_kwargs: dict = field(default_factory=default_karios_runtime_kwargs)
    """
    Keyword arguments of the KARIOS RuntimeConfiguration, except output_directory
    (which is set for each pair).
    """

    @property
    def confidence_threshold(self) -> float:
        """
        Only the matching points with a score above this threshold are used in the
        KARIOS statistics, and in the inversion.
        """
        return (
            self.processing_configuration.accuracy_analysis_configuration.confidence_threshold
        )


@dataclass(frozen=True)
class InputParams:
    img_preprocessing_params: ImagePreprocessingParams = ImagePreprocessingParams()

    graph_params_list: tuple[RedundantGraphParams, ...] = (RedundantGraphParams(),)
    """
    One inversion of the graph is made with each of these parameters, each in its own
    folder (see OutputPaths.get_inversion_paths). The pairs needed by all the graphs
    are preprocessed and matched by KARIOS.
    """

    pass_fail_params: PassFailParams = PassFailParams()

    karios_params: KariosParams = KariosParams()
