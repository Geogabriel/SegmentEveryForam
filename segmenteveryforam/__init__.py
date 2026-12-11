"""
segmenteveryforam: A Python package for automated foraminifera segmentation
and image-based analysis using U-Net and SAM.

This package provides tools for:
- Semantic segmentation of foraminifera using U-Net
- Instance segmentation using the Segment Anything Model (SAM)
- Interactive editing of foraminiferal segmentations
- Extraction of individual foraminifera images for analysis
"""

# Core segmentation functionality
from .segmenteveryforam import *

# Interactive editing tools
from .interactions import (
    ForamPlot,
    GrainPlot,
    Grain,
    load_image,
    polygons_to_grains,
    save_grains,
    save_summary,
    save_histogram,
    save_mask,
    get_summary,
)

# U-Net loading that gives the same results on every Keras backend
from .keras_compat import (
    load_unet,
    make_backend_consistent,
    SamePaddingConv2DTranspose,
)

# Foraminifera extraction utilities
from .grain_utils import (
    extract_grain_image,
    extract_all_grains,
    make_square,
    extract_vgg16_features,
    cluster_grains,
    create_grain_panel_cluster,
    create_grain_panel,
    create_clustered_grain_montage,
    ClusterMontageSelector,
    ClusterMontageLabeler,
    plot_classified_grains,
    extract_color_features,
)

# Foraminifera morphometrics analysis
from .morphometrics import (
    get_foram_morphometrics,
    summarize_foram_morphometrics,
)

# Output management
from .outputs import (
    save_foram_morphometrics,
)

# Output management
from .outputs import (
    save_foram_morphometrics,
    save_foram_summary,
)

# Plotting
from .plotting import (
    plot_morphometric_histogram,
    plot_morphometric_boxplot,
    plot_morphometric_profile,
)

__version__ = "0.5.0"

from .figures import plot_labelled_specimens, plot_segmentation_steps, plot_size_distribution  # noqa: E402
from .scale_bar import find_scale_bars, snap_to_scale_bar  # noqa: E402
from .provenance import (  # noqa: E402  (needs __version__)
    describe_file,
    make_processing_log,
    review_counts,
    save_processing_log,
    software_versions,
)
