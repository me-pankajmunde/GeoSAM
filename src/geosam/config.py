"""
Configuration module for GeoSAM pipeline.

This module handles all configuration settings including API keys,
model paths, and processing parameters.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


@dataclass
class ImageryConfig:
    """Configuration for satellite imagery fetching."""

    # Google Maps Static API settings
    google_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_MAPS_API_KEY", ""))

    # Image dimensions (Google Maps Static API max is 640x640 for free tier)
    image_size: Tuple[int, int] = (640, 640)

    # Zoom level (15-20 recommended for agriculture fields)
    # 15: ~1km view, 17: ~250m view, 19: ~60m view, 20: ~30m view
    zoom_level: int = 18

    # Map type: satellite, hybrid (satellite + labels)
    map_type: str = "satellite"

    # Scale factor (1 or 2 for higher resolution)
    scale: int = 2

    # Meters per pixel at equator for zoom level (approximate)
    @property
    def meters_per_pixel(self) -> float:
        """Calculate approximate meters per pixel at equator for current zoom."""
        # At zoom 0, the whole world is 256 pixels wide (40,075 km)
        # Each zoom level doubles the resolution
        return 40075016.686 / (256 * (2 ** self.zoom_level) * self.scale)


@dataclass
class SAMConfig:
    """Configuration for SAM model."""

    # Model checkpoint path (optional). If empty, SAM3 will download from Hugging Face.
    model_checkpoint: Optional[str] = field(
        default_factory=lambda: os.getenv("SAM_CHECKPOINT") or None
    )

    # Model configuration name (kept for compatibility; SAM3 ignores this)
    model_config: str = "sam3"

    # Load checkpoint from Hugging Face if model_checkpoint is not provided
    load_from_hf: bool = True

    # Hugging Face repo id for SAM3
    hf_repo_id: str = "facebook/sam3"

    # Hugging Face access token (for gated/private model access)
    hf_token: Optional[str] = field(
        default_factory=lambda: os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
    )

    # Confidence threshold for SAM3 mask filtering
    confidence_threshold: float = 0.5

    # Box size (pixels) used to convert point prompts into small box prompts
    point_prompt_box_size_px: int = 32

    # Optional text prompt for SAM3 (used for auto segmentation)
    text_prompt: Optional[str] = None

    # Device for inference
    device: str = field(default_factory=lambda: "cuda" if _cuda_available() else "cpu")

    # Use automatic mask generation vs point-based
    use_automatic_mask_generator: bool = False

    # Point prompt settings
    # Number of points to sample around the center for better segmentation
    num_sample_points: int = 1

    # Automatic mask generator settings
    points_per_side: int = 32
    pred_iou_thresh: float = 0.88
    stability_score_thresh: float = 0.95
    min_mask_region_area: int = 100


@dataclass
class BoundaryConfig:
    """Configuration for boundary extraction."""

    # Minimum area in square meters for a valid field
    min_area_sqm: float = 500.0

    # Maximum area in square meters for a valid field
    max_area_sqm: float = 1000000.0  # 100 hectares

    # Simplification tolerance in meters (Douglas-Peucker algorithm)
    simplify_tolerance: float = 2.0

    # Buffer distance for smoothing (in meters)
    buffer_distance: float = 1.0

    # Minimum number of vertices for a valid polygon
    min_vertices: int = 4

    # CRS for output (WGS84)
    output_crs: str = "EPSG:4326"


@dataclass
class Config:
    """Main configuration class combining all settings."""

    imagery: ImageryConfig = field(default_factory=ImageryConfig)
    sam: SAMConfig = field(default_factory=SAMConfig)
    boundary: BoundaryConfig = field(default_factory=BoundaryConfig)

    # Output directory
    output_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent / "output"
    )

    # Debug mode
    debug: bool = False

    # Save intermediate results (images, masks)
    save_intermediates: bool = True

    def __post_init__(self):
        """Ensure output directory exists."""
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "Config":
        """Create configuration from environment variables."""
        config = cls()

        # Override with environment variables if present
        if api_key := os.getenv("GOOGLE_MAPS_API_KEY"):
            config.imagery.google_api_key = api_key

        if checkpoint := os.getenv("SAM_CHECKPOINT"):
            config.sam.model_checkpoint = checkpoint

        if output_dir := os.getenv("GEOSAM_OUTPUT_DIR"):
            config.output_dir = Path(output_dir)
            config.output_dir.mkdir(parents=True, exist_ok=True)

        if zoom := os.getenv("GEOSAM_ZOOM_LEVEL"):
            config.imagery.zoom_level = int(zoom)

        if hf_token := os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN"):
            config.sam.hf_token = hf_token

        if hf_repo := os.getenv("SAM_HF_REPO"):
            config.sam.hf_repo_id = hf_repo

        return config


def _cuda_available() -> bool:
    """Check if CUDA is available."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False
