"""
Main pipeline module for GeoSAM.

This module orchestrates the complete workflow:
1. Fetch satellite imagery from Google Maps
2. Run SAM segmentation
3. Extract and process field boundaries
4. Generate geotagged output (GeoJSON)
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
from PIL import Image

from .config import Config
from .imagery_fetcher import TileImageryFetcher, MockImageryFetcher
from .sam_segmenter import SAMSegmenter, MockSAMSegmenter, SegmentationResult
from .boundary_extractor import BoundaryExtractor, save_geojson
from .geo_utils import CoordinateTransformer

logger = logging.getLogger(__name__)


class GeoSAMPipeline:
    """
    Main pipeline for agriculture field boundary detection.

    This class orchestrates the complete workflow from a single lat/lon
    coordinate to a geotagged field boundary in GeoJSON format.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        use_mock: bool = False
    ):
        """
        Initialize the GeoSAM pipeline.

        Args:
            config: Configuration instance. Uses defaults if not provided.
            use_mock: If True, use mock components for testing without APIs/models
        """
        self.config = config or Config.from_env()
        self.use_mock = use_mock

        # Initialize components
        if use_mock:
            self._imagery_fetcher = MockImageryFetcher(
                self.config.imagery,
                cache_dir=self.config.output_dir / "cache"
            )
            self._segmenter = MockSAMSegmenter(self.config.sam)
        else:
            self._imagery_fetcher = TileImageryFetcher(
                self.config.imagery,
                cache_dir=self.config.output_dir / "cache"
            )
            self._segmenter = SAMSegmenter(self.config.sam)

        # Track processing state
        self._current_image: Optional[np.ndarray] = None
        self._current_transformer: Optional[CoordinateTransformer] = None
        self._current_masks: Optional[List[SegmentationResult]] = None

    def run(
        self,
        latitude: float,
        longitude: float,
        output_path: Optional[str] = None,
        zoom: Optional[int] = None,
        select_mask_index: int = 0
    ) -> Dict[str, Any]:
        """
        Run the complete pipeline for a single coordinate.

        Args:
            latitude: Latitude of the field location
            longitude: Longitude of the field location
            output_path: Optional path for GeoJSON output. Auto-generated if not provided.
            zoom: Optional zoom level override
            select_mask_index: Which mask to use if multiple are generated (0 = best)

        Returns:
            Dictionary containing:
                - geojson: The generated GeoJSON FeatureCollection
                - output_path: Path where GeoJSON was saved
                - metadata: Processing metadata
        """
        logger.info(f"Starting GeoSAM pipeline for coordinates: ({latitude}, {longitude})")

        start_time = datetime.utcnow()

        # Step 1: Fetch satellite imagery
        logger.info("Step 1/4: Fetching satellite imagery...")
        image, transformer = self._fetch_imagery(latitude, longitude, zoom)
        self._current_image = image
        self._current_transformer = transformer

        # Get center pixel coordinates (where user clicked)
        h, w = image.shape[:2]
        center_x, center_y = w // 2, h // 2

        # Step 2: Run segmentation with the clicked point
        # The segmenter now handles mask selection based on the clicked point
        logger.info("Step 2/4: Running SAM segmentation...")
        segmentation_results = self._run_segmentation(image, point=(center_x, center_y))
        self._current_masks = segmentation_results

        if not segmentation_results:
            logger.warning("No segmentation masks generated")
            return self._create_empty_result(latitude, longitude, start_time)

        # Use the first result (already selected by the segmenter based on clicked point)
        selected_result = segmentation_results[0]
        logger.info(
            f"Selected mask with score {selected_result.score:.3f}, "
            f"area {selected_result.area_pixels} pixels"
        )

        # Step 3: Extract boundaries
        logger.info("Step 3/4: Extracting field boundaries...")
        extractor = BoundaryExtractor(self.config.boundary, transformer)
        polygons = extractor.extract_boundaries(selected_result)

        if not polygons:
            logger.warning("No valid boundaries extracted from mask")
            return self._create_empty_result(latitude, longitude, start_time)

        # Step 4: Generate GeoJSON
        logger.info("Step 4/4: Generating GeoJSON output...")
        metadata = self._create_metadata(
            latitude, longitude, zoom or self.config.imagery.zoom_level,
            start_time, selected_result
        )
        geojson_data = extractor.create_geojson_collection(polygons, metadata)

        # Save output
        if output_path is None:
            output_path = self._generate_output_path(latitude, longitude)

        save_geojson(geojson_data, output_path)

        # Save intermediate results if configured
        if self.config.save_intermediates:
            self._save_intermediates(
                latitude, longitude, image,
                selected_result.mask, output_path
            )

        end_time = datetime.utcnow()
        duration = (end_time - start_time).total_seconds()

        logger.info(f"Pipeline completed in {duration:.2f} seconds")
        logger.info(f"Generated {len(polygons)} field boundary(ies)")
        logger.info(f"Output saved to: {output_path}")

        return {
            "geojson": geojson_data,
            "output_path": output_path,
            "metadata": metadata,
            "num_boundaries": len(polygons),
            "processing_time_seconds": duration
        }

    def _fetch_imagery(
        self,
        latitude: float,
        longitude: float,
        zoom: Optional[int] = None
    ) -> Tuple[np.ndarray, CoordinateTransformer]:
        """Fetch satellite imagery for the given coordinates."""
        return self._imagery_fetcher.fetch(
            latitude=latitude,
            longitude=longitude,
            zoom=zoom
        )

    def _run_segmentation(
        self,
        image: np.ndarray,
        point: Optional[Tuple[int, int]] = None
    ) -> List[SegmentationResult]:
        """Run SAM segmentation on the image.
        
        Args:
            image: RGB image as numpy array
            point: Optional (x, y) pixel coordinates to guide segmentation
        """
        return self._segmenter.segment_at_center(image, point=point)

    def _create_metadata(
        self,
        latitude: float,
        longitude: float,
        zoom: int,
        start_time: datetime,
        segmentation_result: SegmentationResult
    ) -> Dict[str, Any]:
        """Create metadata dictionary for the output."""
        return {
            "input_coordinates": {
                "latitude": latitude,
                "longitude": longitude
            },
            "imagery_settings": {
                "zoom_level": zoom,
                "image_size": self.config.imagery.image_size,
                "map_type": self.config.imagery.map_type,
                "scale": self.config.imagery.scale
            },
            "segmentation": {
                "model": self.config.sam.model_config,
                "confidence_score": segmentation_result.score,
                "mask_area_pixels": segmentation_result.area_pixels
            },
            "processing": {
                "timestamp": start_time.isoformat() + "Z",
                "version": "0.1.0"
            },
            "crs": self.config.boundary.output_crs
        }

    def _create_empty_result(
        self,
        latitude: float,
        longitude: float,
        start_time: datetime
    ) -> Dict[str, Any]:
        """Create result dictionary when no boundaries were found."""
        return {
            "geojson": {
                "type": "FeatureCollection",
                "features": [],
                "metadata": {
                    "input_coordinates": {
                        "latitude": latitude,
                        "longitude": longitude
                    },
                    "error": "No field boundaries detected"
                }
            },
            "output_path": None,
            "metadata": {"error": "No field boundaries detected"},
            "num_boundaries": 0,
            "processing_time_seconds": (datetime.utcnow() - start_time).total_seconds()
        }

    def _generate_output_path(self, latitude: float, longitude: float) -> str:
        """Generate output file path based on coordinates and timestamp."""
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename = f"field_boundary_{latitude:.6f}_{longitude:.6f}_{timestamp}.geojson"
        return str(self.config.output_dir / filename)

    def _save_intermediates(
        self,
        latitude: float,
        longitude: float,
        image: np.ndarray,
        mask: np.ndarray,
        output_path: str
    ) -> None:
        """Save intermediate results (imagery, mask visualization)."""
        base_path = Path(output_path).with_suffix("")

        # Save satellite image
        image_path = f"{base_path}_satellite.png"
        Image.fromarray(image).save(image_path)
        logger.debug(f"Saved satellite image to {image_path}")

        # Save mask
        mask_path = f"{base_path}_mask.png"
        mask_image = (mask * 255).astype(np.uint8)
        Image.fromarray(mask_image).save(mask_path)
        logger.debug(f"Saved mask to {mask_path}")

        # Save overlay visualization
        overlay_path = f"{base_path}_overlay.png"
        overlay = self._create_overlay(image, mask)
        Image.fromarray(overlay).save(overlay_path)
        logger.debug(f"Saved overlay to {overlay_path}")

    def _create_overlay(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        alpha: float = 0.5,
        color: Tuple[int, int, int] = (0, 255, 0)
    ) -> np.ndarray:
        """Create an overlay visualization of the mask on the image."""
        overlay = image.copy()

        # Create colored mask
        colored_mask = np.zeros_like(image)
        colored_mask[mask > 0] = color

        # Blend
        mask_3d = np.stack([mask] * 3, axis=-1)
        overlay = np.where(
            mask_3d > 0,
            (overlay * (1 - alpha) + colored_mask * alpha).astype(np.uint8),
            overlay
        )

        return overlay

    # Convenience methods for interactive use

    def get_current_image(self) -> Optional[np.ndarray]:
        """Get the current satellite image."""
        return self._current_image

    def get_current_masks(self) -> Optional[List[SegmentationResult]]:
        """Get the current segmentation masks."""
        return self._current_masks

    def get_current_transformer(self) -> Optional[CoordinateTransformer]:
        """Get the current coordinate transformer."""
        return self._current_transformer

    def visualize(
        self,
        show_mask: bool = True,
        mask_index: int = 0
    ) -> Optional[np.ndarray]:
        """
        Create a visualization of the current state.

        Args:
            show_mask: Whether to overlay the mask
            mask_index: Which mask to visualize

        Returns:
            Visualization image as numpy array, or None if no image loaded
        """
        if self._current_image is None:
            return None

        image = self._current_image.copy()

        if show_mask and self._current_masks:
            mask_index = min(mask_index, len(self._current_masks) - 1)
            mask = self._current_masks[mask_index].mask
            image = self._create_overlay(image, mask)

        return image


def run_pipeline(
    latitude: float,
    longitude: float,
    api_key: Optional[str] = None,
    output_path: Optional[str] = None,
    zoom: int = 18,
    use_mock: bool = False
) -> Dict[str, Any]:
    """
    Convenience function to run the GeoSAM pipeline.

    Args:
        latitude: Latitude of the field location
        longitude: Longitude of the field location
        api_key: Google Maps API key (can also be set via GOOGLE_MAPS_API_KEY env var)
        output_path: Optional path for GeoJSON output
        zoom: Zoom level (15-20, default 18)
        use_mock: If True, use mock components for testing

    Returns:
        Dictionary with results including GeoJSON data and output path

    Example:
        >>> result = run_pipeline(
        ...     latitude=40.7128,
        ...     longitude=-74.0060,
        ...     api_key="your-api-key"
        ... )
        >>> print(result["output_path"])
    """
    config = Config.from_env()

    if api_key:
        config.imagery.google_api_key = api_key

    config.imagery.zoom_level = zoom

    pipeline = GeoSAMPipeline(config=config, use_mock=use_mock)
    return pipeline.run(
        latitude=latitude,
        longitude=longitude,
        output_path=output_path,
        zoom=zoom
    )
