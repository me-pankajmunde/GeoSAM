"""
Geospatial utilities for coordinate transformations and geo-operations.

This module provides utilities for:
- Converting between pixel coordinates and geographic coordinates
- Calculating geo-bounds from center point and zoom level
- Projecting coordinates between different CRS
"""

import math
from dataclasses import dataclass
from typing import Tuple, List, Optional

import numpy as np
from pyproj import Transformer, CRS
from shapely.geometry import Polygon, MultiPolygon, mapping
from shapely.ops import transform as shapely_transform


@dataclass
class GeoBounds:
    """Geographic bounding box."""

    north: float  # Max latitude
    south: float  # Min latitude
    east: float  # Max longitude
    west: float  # Min longitude

    @property
    def center(self) -> Tuple[float, float]:
        """Return center point (lat, lon)."""
        return (
            (self.north + self.south) / 2,
            (self.east + self.west) / 2
        )

    @property
    def width_deg(self) -> float:
        """Width in degrees longitude."""
        return self.east - self.west

    @property
    def height_deg(self) -> float:
        """Height in degrees latitude."""
        return self.north - self.south

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "north": self.north,
            "south": self.south,
            "east": self.east,
            "west": self.west,
        }


class CoordinateTransformer:
    """
    Handles coordinate transformations between pixel and geographic coordinates.

    Uses Web Mercator projection for pixel calculations (same as Google Maps).
    """

    # Earth's radius in meters
    EARTH_RADIUS = 6378137.0

    # Tile size in pixels at zoom 0
    TILE_SIZE = 256

    def __init__(
        self,
        center_lat: float,
        center_lon: float,
        zoom_level: int,
        image_width: int,
        image_height: int,
        scale: int = 1
    ):
        """
        Initialize the coordinate transformer.

        Args:
            center_lat: Center latitude of the image
            center_lon: Center longitude of the image
            zoom_level: Google Maps zoom level
            image_width: Image width in pixels
            image_height: Image height in pixels
            scale: Scale factor (1 or 2)
        """
        self.center_lat = center_lat
        self.center_lon = center_lon
        self.zoom_level = zoom_level
        self.image_width = image_width * scale
        self.image_height = image_height * scale
        self.scale = scale

        # Calculate the resolution (meters per pixel) at this latitude
        self.resolution = self._calculate_resolution()

        # Calculate the geographic bounds of the image
        self.bounds = self._calculate_bounds()

        # Initialize pyproj transformers for accurate projections
        self.wgs84 = CRS("EPSG:4326")
        self.web_mercator = CRS("EPSG:3857")
        self.to_mercator = Transformer.from_crs(
            self.wgs84, self.web_mercator, always_xy=True
        )
        self.to_wgs84 = Transformer.from_crs(
            self.web_mercator, self.wgs84, always_xy=True
        )

    def _calculate_resolution(self) -> float:
        """Calculate meters per pixel at the center latitude."""
        # Ground resolution = (cos(latitude * pi/180) * 2 * pi * R) / (256 * 2^zoom * scale)
        lat_rad = math.radians(self.center_lat)
        return (
            math.cos(lat_rad) * 2 * math.pi * self.EARTH_RADIUS
        ) / (self.TILE_SIZE * (2 ** self.zoom_level) * self.scale)

    def _calculate_bounds(self) -> GeoBounds:
        """Calculate the geographic bounds of the image."""
        # Calculate the center in Web Mercator
        center_x, center_y = self._latlon_to_mercator(
            self.center_lat, self.center_lon
        )

        # Calculate half dimensions in meters
        half_width_m = (self.image_width / 2) * self.resolution
        half_height_m = (self.image_height / 2) * self.resolution

        # Calculate corner coordinates in Mercator
        min_x = center_x - half_width_m
        max_x = center_x + half_width_m
        min_y = center_y - half_height_m
        max_y = center_y + half_height_m

        # Convert back to lat/lon
        south, west = self._mercator_to_latlon(min_x, min_y)
        north, east = self._mercator_to_latlon(max_x, max_y)

        return GeoBounds(north=north, south=south, east=east, west=west)

    def _latlon_to_mercator(self, lat: float, lon: float) -> Tuple[float, float]:
        """Convert lat/lon to Web Mercator coordinates."""
        x = lon * math.pi / 180 * self.EARTH_RADIUS
        y = math.log(math.tan(math.pi / 4 + lat * math.pi / 360)) * self.EARTH_RADIUS
        return x, y

    def _mercator_to_latlon(self, x: float, y: float) -> Tuple[float, float]:
        """Convert Web Mercator coordinates to lat/lon."""
        lon = x / self.EARTH_RADIUS * 180 / math.pi
        lat = (2 * math.atan(math.exp(y / self.EARTH_RADIUS)) - math.pi / 2) * 180 / math.pi
        return lat, lon

    def pixel_to_latlon(self, pixel_x: float, pixel_y: float) -> Tuple[float, float]:
        """
        Convert pixel coordinates to lat/lon.

        Args:
            pixel_x: X coordinate in pixels (0 = left)
            pixel_y: Y coordinate in pixels (0 = top)

        Returns:
            Tuple of (latitude, longitude)
        """
        # Calculate offset from center in pixels
        offset_x = pixel_x - self.image_width / 2
        offset_y = self.image_height / 2 - pixel_y  # Y is inverted

        # Convert to meters
        offset_x_m = offset_x * self.resolution
        offset_y_m = offset_y * self.resolution

        # Get center in Mercator
        center_x, center_y = self._latlon_to_mercator(
            self.center_lat, self.center_lon
        )

        # Calculate new position
        new_x = center_x + offset_x_m
        new_y = center_y + offset_y_m

        # Convert back to lat/lon
        lat, lon = self._mercator_to_latlon(new_x, new_y)

        return lat, lon

    def latlon_to_pixel(self, lat: float, lon: float) -> Tuple[float, float]:
        """
        Convert lat/lon to pixel coordinates.

        Args:
            lat: Latitude
            lon: Longitude

        Returns:
            Tuple of (pixel_x, pixel_y)
        """
        # Get positions in Mercator
        center_x, center_y = self._latlon_to_mercator(
            self.center_lat, self.center_lon
        )
        point_x, point_y = self._latlon_to_mercator(lat, lon)

        # Calculate offset in meters
        offset_x_m = point_x - center_x
        offset_y_m = point_y - center_y

        # Convert to pixels
        offset_x = offset_x_m / self.resolution
        offset_y = offset_y_m / self.resolution

        # Calculate pixel coordinates
        pixel_x = self.image_width / 2 + offset_x
        pixel_y = self.image_height / 2 - offset_y  # Y is inverted

        return pixel_x, pixel_y

    def polygon_pixels_to_geo(
        self,
        pixel_coords: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        """
        Convert a polygon from pixel coordinates to geographic coordinates.

        Args:
            pixel_coords: List of (x, y) pixel coordinates

        Returns:
            List of (longitude, latitude) coordinates (GeoJSON order)
        """
        geo_coords = []
        for px, py in pixel_coords:
            lat, lon = self.pixel_to_latlon(px, py)
            geo_coords.append((lon, lat))  # GeoJSON uses (lon, lat) order
        return geo_coords

    def get_area_sqm(self, pixel_area: float) -> float:
        """
        Convert pixel area to square meters.

        Args:
            pixel_area: Area in square pixels

        Returns:
            Area in square meters
        """
        return pixel_area * (self.resolution ** 2)


def simplify_polygon(
    polygon: Polygon,
    tolerance: float,
    preserve_topology: bool = True
) -> Polygon:
    """
    Simplify a polygon using Douglas-Peucker algorithm.

    Args:
        polygon: Shapely Polygon
        tolerance: Simplification tolerance in degrees
        preserve_topology: Whether to preserve topology

    Returns:
        Simplified Polygon
    """
    return polygon.simplify(tolerance, preserve_topology=preserve_topology)


def smooth_polygon(polygon: Polygon, buffer_distance: float) -> Polygon:
    """
    Smooth a polygon by applying a small buffer and then negative buffer.

    Args:
        polygon: Shapely Polygon
        buffer_distance: Buffer distance in degrees

    Returns:
        Smoothed Polygon
    """
    # Buffer out and then back in to smooth jagged edges
    buffered = polygon.buffer(buffer_distance)
    smoothed = buffered.buffer(-buffer_distance)

    if isinstance(smoothed, MultiPolygon):
        # Return the largest polygon if buffering created multiple
        smoothed = max(smoothed.geoms, key=lambda p: p.area)

    return smoothed


def calculate_area_hectares(polygon: Polygon) -> float:
    """
    Calculate the area of a polygon in hectares.

    Uses a UTM projection for accurate area calculation.

    Args:
        polygon: Shapely Polygon in WGS84 coordinates

    Returns:
        Area in hectares
    """
    # Get centroid to determine UTM zone
    centroid = polygon.centroid
    lon, lat = centroid.x, centroid.y

    # Determine UTM zone
    utm_zone = int((lon + 180) / 6) + 1
    utm_crs = CRS(f"+proj=utm +zone={utm_zone} +{'south' if lat < 0 else 'north'} +datum=WGS84")

    # Transform polygon to UTM
    transformer = Transformer.from_crs(CRS("EPSG:4326"), utm_crs, always_xy=True)
    utm_polygon = shapely_transform(transformer.transform, polygon)

    # Calculate area in square meters, convert to hectares
    return utm_polygon.area / 10000


def polygon_to_geojson(
    polygon: Polygon,
    properties: Optional[dict] = None
) -> dict:
    """
    Convert a Shapely polygon to GeoJSON feature.

    Args:
        polygon: Shapely Polygon
        properties: Optional properties dictionary

    Returns:
        GeoJSON Feature dictionary
    """
    return {
        "type": "Feature",
        "geometry": mapping(polygon),
        "properties": properties or {}
    }
