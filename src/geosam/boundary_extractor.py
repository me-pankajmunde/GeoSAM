"""
Boundary extraction module for converting segmentation masks to vector boundaries.

This module handles:
- Extracting polygon boundaries from binary masks
- Simplifying and smoothing polygons
- Converting to geographic coordinates
- Generating GeoJSON output
"""

import logging
from typing import List, Optional, Tuple, Dict, Any
from datetime import datetime

import numpy as np
import cv2
from shapely.geometry import Polygon, MultiPolygon, shape
from shapely.validation import make_valid
import geojson

from .config import BoundaryConfig
from .geo_utils import (
    CoordinateTransformer,
    simplify_polygon,
    smooth_polygon,
    calculate_area_hectares,
    polygon_to_geojson
)
from .sam_segmenter import SegmentationResult

logger = logging.getLogger(__name__)


class BoundaryExtractor:
    """
    Extracts and processes field boundaries from segmentation masks.
    """

    def __init__(self, config: BoundaryConfig, transformer: CoordinateTransformer):
        """
        Initialize the boundary extractor.

        Args:
            config: BoundaryConfig instance
            transformer: CoordinateTransformer for pixel-to-geo conversion
        """
        self.config = config
        self.transformer = transformer

    def extract_contours(
        self,
        mask: np.ndarray,
        min_area_pixels: int = 100
    ) -> List[np.ndarray]:
        """
        Extract contours from a binary mask.

        Args:
            mask: Binary mask (H, W) with values 0 or 1
            min_area_pixels: Minimum contour area in pixels

        Returns:
            List of contours, each as numpy array of (x, y) points
        """
        # Ensure mask is uint8
        mask_uint8 = (mask * 255).astype(np.uint8)

        # Apply morphological operations to clean up the mask
        kernel = np.ones((3, 3), np.uint8)
        mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel)
        mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_OPEN, kernel)

        # Find contours
        contours, hierarchy = cv2.findContours(
            mask_uint8,
            cv2.RETR_EXTERNAL,  # Only external contours
            cv2.CHAIN_APPROX_SIMPLE  # Compress contours
        )

        # Filter by area
        filtered_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= min_area_pixels:
                # Squeeze to remove extra dimension
                filtered_contours.append(contour.squeeze())

        logger.debug(f"Extracted {len(filtered_contours)} contours (filtered from {len(contours)})")

        return filtered_contours

    def contour_to_polygon(
        self,
        contour: np.ndarray,
        simplify: bool = True,
        smooth: bool = True
    ) -> Optional[Polygon]:
        """
        Convert a pixel contour to a geographic polygon.

        Args:
            contour: Numpy array of (x, y) pixel coordinates
            simplify: Whether to apply Douglas-Peucker simplification
            smooth: Whether to apply smoothing

        Returns:
            Shapely Polygon in geographic coordinates, or None if invalid
        """
        if len(contour) < self.config.min_vertices:
            logger.debug(f"Contour has only {len(contour)} vertices, skipping")
            return None

        # Convert pixel coordinates to geographic coordinates
        geo_coords = self.transformer.polygon_pixels_to_geo(
            [(float(pt[0]), float(pt[1])) for pt in contour]
        )

        # Create polygon
        try:
            polygon = Polygon(geo_coords)

            # Validate and fix if necessary
            if not polygon.is_valid:
                polygon = make_valid(polygon)

                # make_valid might return a GeometryCollection or MultiPolygon
                if isinstance(polygon, MultiPolygon):
                    polygon = max(polygon.geoms, key=lambda p: p.area)
                elif hasattr(polygon, 'geoms'):
                    # GeometryCollection - extract the largest polygon
                    polygons = [g for g in polygon.geoms if isinstance(g, Polygon)]
                    if polygons:
                        polygon = max(polygons, key=lambda p: p.area)
                    else:
                        return None

            if not isinstance(polygon, Polygon):
                return None

            # Calculate simplification tolerance in degrees
            # Use the transformer's resolution to convert meters to approximate degrees
            meters_per_degree = 111320  # At equator, roughly
            simplify_tolerance_deg = self.config.simplify_tolerance / meters_per_degree
            buffer_distance_deg = self.config.buffer_distance / meters_per_degree

            # Apply simplification
            if simplify and simplify_tolerance_deg > 0:
                polygon = simplify_polygon(polygon, simplify_tolerance_deg)

            # Apply smoothing
            if smooth and buffer_distance_deg > 0:
                polygon = smooth_polygon(polygon, buffer_distance_deg)

            # Final validation
            if polygon.is_empty or not polygon.is_valid:
                return None

            return polygon

        except Exception as e:
            logger.warning(f"Error creating polygon: {e}")
            return None

    def filter_by_area(
        self,
        polygons: List[Polygon]
    ) -> List[Polygon]:
        """
        Filter polygons by area constraints.

        Args:
            polygons: List of Shapely Polygons

        Returns:
            Filtered list of polygons within area bounds
        """
        filtered = []

        for polygon in polygons:
            area_hectares = calculate_area_hectares(polygon)
            area_sqm = area_hectares * 10000

            if self.config.min_area_sqm <= area_sqm <= self.config.max_area_sqm:
                filtered.append(polygon)
            else:
                logger.debug(
                    f"Polygon filtered: area {area_sqm:.2f} sqm "
                    f"(bounds: {self.config.min_area_sqm}-{self.config.max_area_sqm})"
                )

        logger.info(f"Filtered {len(polygons)} polygons to {len(filtered)} by area")
        return filtered

    def extract_boundaries(
        self,
        segmentation_result: SegmentationResult
    ) -> List[Polygon]:
        """
        Extract field boundaries from a segmentation result.

        Args:
            segmentation_result: SegmentationResult from SAM

        Returns:
            List of Shapely Polygons representing field boundaries
        """
        # Calculate minimum area in pixels
        min_area_pixels = int(
            self.config.min_area_sqm / (self.transformer.resolution ** 2)
        )

        # Extract contours
        contours = self.extract_contours(
            segmentation_result.mask,
            min_area_pixels=min_area_pixels
        )

        # Convert to polygons
        polygons = []
        for contour in contours:
            polygon = self.contour_to_polygon(contour)
            if polygon is not None:
                polygons.append(polygon)

        # Filter by area
        polygons = self.filter_by_area(polygons)

        return polygons

    def create_geojson_feature(
        self,
        polygon: Polygon,
        properties: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Create a GeoJSON feature from a polygon.

        Args:
            polygon: Shapely Polygon
            properties: Optional additional properties

        Returns:
            GeoJSON Feature dictionary
        """
        area_hectares = calculate_area_hectares(polygon)

        feature_properties = {
            "area_hectares": round(area_hectares, 4),
            "area_sqm": round(area_hectares * 10000, 2),
            "perimeter_m": round(self._calculate_perimeter_meters(polygon), 2),
            "num_vertices": len(polygon.exterior.coords),
            "created_at": datetime.utcnow().isoformat() + "Z",
        }

        if properties:
            feature_properties.update(properties)

        return polygon_to_geojson(polygon, feature_properties)

    def _calculate_perimeter_meters(self, polygon: Polygon) -> float:
        """Calculate polygon perimeter in meters."""
        from pyproj import CRS, Transformer
        from shapely.ops import transform as shapely_transform

        centroid = polygon.centroid
        lon, lat = centroid.x, centroid.y

        # Use UTM for accurate distance calculation
        utm_zone = int((lon + 180) / 6) + 1
        utm_crs = CRS(f"+proj=utm +zone={utm_zone} +{'south' if lat < 0 else 'north'} +datum=WGS84")

        transformer = Transformer.from_crs(CRS("EPSG:4326"), utm_crs, always_xy=True)
        utm_polygon = shapely_transform(transformer.transform, polygon)

        return utm_polygon.length

    def create_geojson_collection(
        self,
        polygons: List[Polygon],
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Create a GeoJSON FeatureCollection from multiple polygons.

        Args:
            polygons: List of Shapely Polygons
            metadata: Optional metadata to include

        Returns:
            GeoJSON FeatureCollection dictionary
        """
        features = []
        for i, polygon in enumerate(polygons):
            feature = self.create_geojson_feature(
                polygon,
                properties={"field_id": i + 1}
            )
            features.append(feature)

        collection = {
            "type": "FeatureCollection",
            "features": features,
        }

        if metadata:
            collection["metadata"] = metadata

        return collection


def save_geojson(
    geojson_data: Dict[str, Any],
    output_path: str,
    indent: int = 2
) -> None:
    """
    Save GeoJSON data to a file.

    Args:
        geojson_data: GeoJSON dictionary
        output_path: Output file path
        indent: JSON indentation level
    """
    import json

    with open(output_path, "w") as f:
        json.dump(geojson_data, f, indent=indent)

    logger.info(f"Saved GeoJSON to {output_path}")


def mask_to_geojson(
    mask: np.ndarray,
    transformer: CoordinateTransformer,
    config: BoundaryConfig,
    metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Convenience function to convert a mask directly to GeoJSON.

    Args:
        mask: Binary segmentation mask
        transformer: CoordinateTransformer instance
        config: BoundaryConfig instance
        metadata: Optional metadata

    Returns:
        GeoJSON FeatureCollection
    """
    extractor = BoundaryExtractor(config, transformer)

    # Create a dummy SegmentationResult
    result = SegmentationResult(
        mask=mask,
        score=1.0,
        area_pixels=int(mask.sum()),
        bbox=(0, 0, mask.shape[1], mask.shape[0])
    )

    polygons = extractor.extract_boundaries(result)
    return extractor.create_geojson_collection(polygons, metadata)
