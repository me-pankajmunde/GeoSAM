"""
Satellite imagery fetcher module.

This module handles fetching satellite imagery from various sources,
with primary support for Google Maps tile imagery.
"""

import io
import math
import hashlib
import logging
from pathlib import Path
from typing import Tuple, Optional
from urllib.parse import urlencode

import numpy as np
import requests
from PIL import Image

from .config import ImageryConfig
from .geo_utils import CoordinateTransformer, GeoBounds

logger = logging.getLogger(__name__)


class ImageryFetchError(Exception):
    """Exception raised when imagery fetching fails."""

    pass


class SatelliteImageryFetcher:
    """
    Fetches satellite imagery from Google Maps Static API.

    Also supports caching to avoid redundant API calls.
    """

    GOOGLE_STATIC_MAPS_URL = "https://maps.googleapis.com/maps/api/staticmap"

    def __init__(self, config: ImageryConfig, cache_dir: Optional[Path] = None):
        """
        Initialize the imagery fetcher.

        Args:
            config: ImageryConfig instance
            cache_dir: Optional directory for caching downloaded images
        """
        self.config = config
        self.cache_dir = cache_dir

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Validate API key
        if not self.config.google_api_key:
            logger.warning(
                "Google Maps API key not provided. "
                "Set GOOGLE_MAPS_API_KEY environment variable or pass in config."
            )

    def _get_cache_path(self, lat: float, lon: float, zoom: int) -> Optional[Path]:
        """Generate cache file path for given coordinates."""
        if not self.cache_dir:
            return None

        # Create hash of parameters for cache key
        params_str = f"{lat:.6f}_{lon:.6f}_{zoom}_{self.config.image_size}_{self.config.scale}"
        cache_key = hashlib.md5(params_str.encode()).hexdigest()
        return self.cache_dir / f"{cache_key}.png"

    def _load_from_cache(self, lat: float, lon: float, zoom: int) -> Optional[np.ndarray]:
        """Load image from cache if available."""
        cache_path = self._get_cache_path(lat, lon, zoom)
        if cache_path and cache_path.exists():
            logger.info(f"Loading image from cache: {cache_path}")
            image = Image.open(cache_path)
            return np.array(image)
        return None

    def _save_to_cache(self, image: np.ndarray, lat: float, lon: float, zoom: int):
        """Save image to cache."""
        cache_path = self._get_cache_path(lat, lon, zoom)
        if cache_path:
            Image.fromarray(image).save(cache_path)
            logger.info(f"Saved image to cache: {cache_path}")

    def fetch(
        self,
        latitude: float,
        longitude: float,
        zoom: Optional[int] = None,
        use_cache: bool = True
    ) -> Tuple[np.ndarray, CoordinateTransformer]:
        """
        Fetch satellite imagery for the given coordinates.

        Args:
            latitude: Center latitude
            longitude: Center longitude
            zoom: Optional zoom level override
            use_cache: Whether to use cached images

        Returns:
            Tuple of (image as numpy array, CoordinateTransformer for geo-conversion)

        Raises:
            ImageryFetchError: If fetching fails
        """
        zoom = zoom or self.config.zoom_level

        # Check cache first
        if use_cache:
            cached_image = self._load_from_cache(latitude, longitude, zoom)
            if cached_image is not None:
                transformer = CoordinateTransformer(
                    center_lat=latitude,
                    center_lon=longitude,
                    zoom_level=zoom,
                    image_width=self.config.image_size[0],
                    image_height=self.config.image_size[1],
                    scale=self.config.scale
                )
                return cached_image, transformer

        # Build request URL
        params = {
            "center": f"{latitude},{longitude}",
            "zoom": zoom,
            "size": f"{self.config.image_size[0]}x{self.config.image_size[1]}",
            "maptype": self.config.map_type,
            "scale": self.config.scale,
            "key": self.config.google_api_key,
        }

        url = f"{self.GOOGLE_STATIC_MAPS_URL}?{urlencode(params)}"

        logger.info(f"Fetching satellite imagery from Google Maps API")
        logger.debug(f"URL (without key): {url.split('&key=')[0]}")

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()

            # Check if we got an actual image
            content_type = response.headers.get("content-type", "")
            if "image" not in content_type:
                error_msg = response.text[:500] if response.text else "Unknown error"
                raise ImageryFetchError(
                    f"Google Maps API returned non-image response: {error_msg}"
                )

            # Convert to numpy array
            image = Image.open(io.BytesIO(response.content))

            # Convert to RGB if necessary (remove alpha channel)
            if image.mode == "RGBA":
                # Create white background
                background = Image.new("RGB", image.size, (255, 255, 255))
                background.paste(image, mask=image.split()[3])
                image = background
            elif image.mode != "RGB":
                image = image.convert("RGB")

            image_array = np.array(image)

            # Save to cache
            if use_cache:
                self._save_to_cache(image_array, latitude, longitude, zoom)

            # Create coordinate transformer
            transformer = CoordinateTransformer(
                center_lat=latitude,
                center_lon=longitude,
                zoom_level=zoom,
                image_width=self.config.image_size[0],
                image_height=self.config.image_size[1],
                scale=self.config.scale
            )

            logger.info(
                f"Successfully fetched {image_array.shape[1]}x{image_array.shape[0]} image "
                f"covering {transformer.bounds.width_deg:.6f}° x {transformer.bounds.height_deg:.6f}°"
            )

            return image_array, transformer

        except requests.exceptions.RequestException as e:
            raise ImageryFetchError(f"Failed to fetch imagery: {str(e)}") from e

    def fetch_tile_grid(
        self,
        latitude: float,
        longitude: float,
        grid_size: Tuple[int, int] = (3, 3),
        zoom: Optional[int] = None
    ) -> Tuple[np.ndarray, CoordinateTransformer]:
        """
        Fetch a grid of tiles and stitch them together for larger coverage.

        Args:
            latitude: Center latitude
            longitude: Center longitude
            grid_size: (rows, cols) of tiles to fetch
            zoom: Optional zoom level override

        Returns:
            Tuple of (stitched image, CoordinateTransformer for the combined image)
        """
        zoom = zoom or self.config.zoom_level
        rows, cols = grid_size

        # Calculate the coverage of a single tile
        single_transformer = CoordinateTransformer(
            center_lat=latitude,
            center_lon=longitude,
            zoom_level=zoom,
            image_width=self.config.image_size[0],
            image_height=self.config.image_size[1],
            scale=self.config.scale
        )

        # Calculate tile offsets
        tile_width_deg = single_transformer.bounds.width_deg
        tile_height_deg = single_transformer.bounds.height_deg

        tiles = []
        for row in range(rows):
            row_tiles = []
            for col in range(cols):
                # Calculate center of this tile
                lat_offset = (rows // 2 - row) * tile_height_deg
                lon_offset = (col - cols // 2) * tile_width_deg

                tile_lat = latitude + lat_offset
                tile_lon = longitude + lon_offset

                # Fetch tile
                tile_image, _ = self.fetch(tile_lat, tile_lon, zoom)
                row_tiles.append(tile_image)

            tiles.append(row_tiles)

        # Stitch tiles together
        stitched_rows = []
        for row_tiles in tiles:
            stitched_row = np.concatenate(row_tiles, axis=1)
            stitched_rows.append(stitched_row)

        stitched_image = np.concatenate(stitched_rows, axis=0)

        # Create transformer for the full stitched image
        full_transformer = CoordinateTransformer(
            center_lat=latitude,
            center_lon=longitude,
            zoom_level=zoom,
            image_width=self.config.image_size[0] * cols,
            image_height=self.config.image_size[1] * rows,
            scale=self.config.scale
        )

        return stitched_image, full_transformer


class TileImageryFetcher(SatelliteImageryFetcher):
    """
    Fetches a single Google Maps satellite tile by XYZ tile coordinates.

    This uses the Google Maps tile endpoint and returns a single 256x256
    tile centered on the provided lat/lon at the requested zoom level.
    """

    GOOGLE_TILE_URL = "https://mt.google.com/vt/lyrs=s&x={x}&y={y}&z={z}"

    def _get_cache_path(self, lat: float, lon: float, zoom: int) -> Optional[Path]:
        """Generate cache file path for given coordinates (tile fetcher)."""
        if not self.cache_dir:
            return None

        params_str = f"tile_{lat:.6f}_{lon:.6f}_{zoom}"
        cache_key = hashlib.md5(params_str.encode()).hexdigest()
        return self.cache_dir / f"{cache_key}.png"

    @staticmethod
    def _latlon_to_tile(lat: float, lon: float, zoom: int) -> Tuple[int, int]:
        """Convert latitude and longitude to XYZ tile numbers."""
        lat_rad = math.radians(lat)
        n = 2 ** zoom
        x_tile = int((lon + 180.0) / 360.0 * n)
        y_tile = int(
            (1.0 - math.log(math.tan(lat_rad) + 1 / math.cos(lat_rad)) / math.pi)
            / 2.0 * n
        )
        return x_tile, y_tile

    @staticmethod
    def _tile_to_latlon(x_tile: int, y_tile: int, zoom: int) -> Tuple[float, float]:
        """Convert XYZ tile numbers to the center latitude and longitude of the tile."""
        n = 2 ** zoom
        # Get center of tile (add 0.5 to get center instead of corner)
        lon = (x_tile + 0.5) / n * 360.0 - 180.0
        lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * (y_tile + 0.5) / n)))
        lat = math.degrees(lat_rad)
        return lat, lon

    @staticmethod
    def _get_pixel_offset_in_tile(
        lat: float, lon: float, 
        tile_x: int, tile_y: int, 
        zoom: int, 
        tile_size: int = 256
    ) -> Tuple[float, float]:
        """
        Calculate the pixel offset of a lat/lon within a tile.
        
        Returns:
            Tuple of (pixel_x, pixel_y) offset from top-left of tile
        """
        n = 2 ** zoom
        
        # Get fractional tile coordinates
        x_frac = (lon + 180.0) / 360.0 * n
        lat_rad = math.radians(lat)
        y_frac = (1.0 - math.log(math.tan(lat_rad) + 1 / math.cos(lat_rad)) / math.pi) / 2.0 * n
        
        # Get pixel offset within tile
        pixel_x = (x_frac - tile_x) * tile_size
        pixel_y = (y_frac - tile_y) * tile_size
        
        return pixel_x, pixel_y

    def fetch(
        self,
        latitude: float,
        longitude: float,
        zoom: Optional[int] = None,
        use_cache: bool = True
    ) -> Tuple[np.ndarray, CoordinateTransformer]:
        """
        Fetch Google Maps satellite tiles centered on the given coordinates.

        Fetches a 3x3 grid of tiles to ensure the clicked point is at the center
        of the resulting image, not offset to wherever the tile boundary falls.

        Args:
            latitude: Center latitude
            longitude: Center longitude
            zoom: Optional zoom level override
            use_cache: Whether to use cached images

        Returns:
            Tuple of (image as numpy array, CoordinateTransformer for geo-conversion)
        """
        zoom = zoom or self.config.zoom_level
        tile_size = 256

        if use_cache:
            cached_image = self._load_from_cache(latitude, longitude, zoom)
            if cached_image is not None:
                transformer = CoordinateTransformer(
                    center_lat=latitude,
                    center_lon=longitude,
                    zoom_level=zoom,
                    image_width=cached_image.shape[1],
                    image_height=cached_image.shape[0],
                    scale=1
                )
                return cached_image, transformer

        # Get the tile containing the clicked point
        center_tile_x, center_tile_y = self._latlon_to_tile(latitude, longitude, zoom)
        
        # Calculate where in the center tile our point falls
        click_pixel_x, click_pixel_y = self._get_pixel_offset_in_tile(
            latitude, longitude, center_tile_x, center_tile_y, zoom, tile_size
        )
        
        logger.info(f"Fetching tiles centered on ({latitude}, {longitude})")
        logger.debug(f"Center tile: z={zoom}, x={center_tile_x}, y={center_tile_y}")
        logger.debug(f"Click position in center tile: ({click_pixel_x:.1f}, {click_pixel_y:.1f})")

        try:
            # Fetch a 3x3 grid of tiles centered on the tile containing our point
            tiles = []
            for dy in range(-1, 2):  # -1, 0, 1
                row_tiles = []
                for dx in range(-1, 2):  # -1, 0, 1
                    tile_x = center_tile_x + dx
                    tile_y = center_tile_y + dy
                    url = self.GOOGLE_TILE_URL.format(x=tile_x, y=tile_y, z=zoom)
                    
                    response = requests.get(url, timeout=30)
                    response.raise_for_status()

                    image = Image.open(io.BytesIO(response.content))
                    if image.mode == "RGBA":
                        background = Image.new("RGB", image.size, (255, 255, 255))
                        background.paste(image, mask=image.split()[3])
                        image = background
                    elif image.mode != "RGB":
                        image = image.convert("RGB")

                    row_tiles.append(np.array(image))
                tiles.append(row_tiles)

            # Stitch the 3x3 grid together
            stitched_rows = [np.concatenate(row, axis=1) for row in tiles]
            full_image = np.concatenate(stitched_rows, axis=0)
            
            # The clicked point is now at position:
            # x = tile_size + click_pixel_x (because we have one tile to the left)
            # y = tile_size + click_pixel_y (because we have one tile above)
            click_in_full_x = tile_size + click_pixel_x
            click_in_full_y = tile_size + click_pixel_y
            
            # Crop to get a centered image around the clicked point
            # Use a crop size that fits within the 3x3 grid
            crop_size = tile_size * 2  # 512x512 output
            half_crop = crop_size // 2
            
            # Calculate crop bounds, ensuring clicked point is at center
            left = int(click_in_full_x - half_crop)
            top = int(click_in_full_y - half_crop)
            right = left + crop_size
            bottom = top + crop_size
            
            # Ensure bounds are within the stitched image
            left = max(0, min(left, full_image.shape[1] - crop_size))
            top = max(0, min(top, full_image.shape[0] - crop_size))
            right = left + crop_size
            bottom = top + crop_size
            
            image_array = full_image[top:bottom, left:right]
            
            logger.debug(f"Cropped {crop_size}x{crop_size} image centered on clicked point")

            if use_cache:
                self._save_to_cache(image_array, latitude, longitude, zoom)

            # Create transformer with the INPUT coordinates as center
            # This is correct because we cropped the image to center on the clicked point
            transformer = CoordinateTransformer(
                center_lat=latitude,
                center_lon=longitude,
                zoom_level=zoom,
                image_width=image_array.shape[1],
                image_height=image_array.shape[0],
                scale=1
            )

            logger.info(
                f"Successfully fetched {image_array.shape[1]}x{image_array.shape[0]} image "
                f"covering {transformer.bounds.width_deg:.6f}° x {transformer.bounds.height_deg:.6f}°"
            )

            return image_array, transformer

        except requests.exceptions.RequestException as e:
            raise ImageryFetchError(f"Failed to fetch tile imagery: {str(e)}") from e


class MockImageryFetcher(SatelliteImageryFetcher):
    """
    Mock imagery fetcher for testing without API calls.

    Generates synthetic satellite-like images.
    """

    def fetch(
        self,
        latitude: float,
        longitude: float,
        zoom: Optional[int] = None,
        use_cache: bool = True
    ) -> Tuple[np.ndarray, CoordinateTransformer]:
        """Generate a synthetic satellite image for testing."""
        zoom = zoom or self.config.zoom_level

        # Generate a synthetic agricultural field pattern
        width = self.config.image_size[0] * self.config.scale
        height = self.config.image_size[1] * self.config.scale

        # Create base image with green/brown agricultural colors
        np.random.seed(int((latitude + longitude) * 1000) % 2**31)

        image = np.zeros((height, width, 3), dtype=np.uint8)

        # Background (soil/fallow)
        image[:, :] = [139, 119, 101]  # Brown

        # Add some random field patches
        for _ in range(np.random.randint(3, 8)):
            # Random field rectangle
            x1 = np.random.randint(0, width - 100)
            y1 = np.random.randint(0, height - 100)
            x2 = x1 + np.random.randint(100, min(300, width - x1))
            y2 = y1 + np.random.randint(100, min(300, height - y1))

            # Random green shade for crop
            green_shade = np.random.randint(80, 180)
            image[y1:y2, x1:x2] = [
                np.random.randint(30, 80),
                green_shade,
                np.random.randint(20, 60)
            ]

        # Add some texture/noise
        noise = np.random.randint(-20, 20, image.shape, dtype=np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        transformer = CoordinateTransformer(
            center_lat=latitude,
            center_lon=longitude,
            zoom_level=zoom,
            image_width=self.config.image_size[0],
            image_height=self.config.image_size[1],
            scale=self.config.scale
        )

        logger.info(f"Generated mock satellite image {width}x{height}")

        return image, transformer
