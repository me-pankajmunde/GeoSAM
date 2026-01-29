#!/usr/bin/env python3
"""
Jupyter notebook-style example for GeoSAM.

This script is designed to be run interactively or converted to a Jupyter notebook.
Each section can be run independently.
"""

# %% [markdown]
# # GeoSAM - Agriculture Field Boundary Detection
#
# This notebook demonstrates how to use GeoSAM to detect agriculture field
# boundaries from satellite imagery using a single lat/lon coordinate.

# %% Setup
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np

# Import GeoSAM components
from geosam import GeoSAMPipeline, Config
from geosam.imagery_fetcher import SatelliteImageryFetcher, MockImageryFetcher
from geosam.sam_segmenter import SAMSegmenter, MockSAMSegmenter
from geosam.boundary_extractor import BoundaryExtractor
from geosam.geo_utils import CoordinateTransformer

print("GeoSAM imported successfully!")

# %% Configuration
# Create configuration
config = Config.from_env()

# Display current settings
print("Current Configuration:")
print(f"  Image size: {config.imagery.image_size}")
print(f"  Zoom level: {config.imagery.zoom_level}")
print(f"  SAM model: {config.sam.model_config}")
print(f"  Min field area: {config.boundary.min_area_sqm} sqm")
print(f"  Output directory: {config.output_dir}")

# %% Define Location
# Set your target coordinates here
LATITUDE = 28.6139  # Example: Near Delhi, India
LONGITUDE = 77.2090
ZOOM_LEVEL = 18

print(f"Target location: ({LATITUDE}, {LONGITUDE})")
print(f"Zoom level: {ZOOM_LEVEL}")

# %% Fetch Satellite Imagery
# Using mock fetcher for demonstration (replace with real fetcher for production)
fetcher = MockImageryFetcher(config.imagery)

image, transformer = fetcher.fetch(
    latitude=LATITUDE,
    longitude=LONGITUDE,
    zoom=ZOOM_LEVEL
)

print(f"Image shape: {image.shape}")
print(f"Image bounds: {transformer.bounds.to_dict()}")
print(f"Resolution: {transformer.resolution:.2f} meters/pixel")

# To display the image (requires matplotlib):
# import matplotlib.pyplot as plt
# plt.figure(figsize=(10, 10))
# plt.imshow(image)
# plt.title(f"Satellite Image at ({LATITUDE}, {LONGITUDE})")
# plt.axis('off')
# plt.show()

# %% Run Segmentation
# Using mock segmenter for demonstration
segmenter = MockSAMSegmenter(config.sam)

# Segment at the center of the image (where our coordinate is)
results = segmenter.segment_at_center(image)

print(f"Number of masks generated: {len(results)}")
for i, result in enumerate(results):
    print(f"  Mask {i + 1}: score={result.score:.3f}, area={result.area_pixels} pixels")

# Get the best mask
best_mask = results[0]

# To visualize the mask:
# plt.figure(figsize=(10, 10))
# plt.imshow(best_mask.mask, cmap='gray')
# plt.title(f"Segmentation Mask (score: {best_mask.score:.3f})")
# plt.axis('off')
# plt.show()

# %% Extract Boundaries
# Create boundary extractor
extractor = BoundaryExtractor(config.boundary, transformer)

# Extract polygon boundaries from the mask
polygons = extractor.extract_boundaries(best_mask)

print(f"Number of polygons extracted: {len(polygons)}")

for i, polygon in enumerate(polygons):
    from geosam.geo_utils import calculate_area_hectares
    area = calculate_area_hectares(polygon)
    print(f"  Polygon {i + 1}: {area:.2f} hectares, {len(polygon.exterior.coords)} vertices")

# %% Generate GeoJSON
# Create GeoJSON output
metadata = {
    "input_coordinates": {
        "latitude": LATITUDE,
        "longitude": LONGITUDE
    },
    "zoom_level": ZOOM_LEVEL,
    "source": "GeoSAM demonstration"
}

geojson = extractor.create_geojson_collection(polygons, metadata)

print("GeoJSON structure:")
print(f"  Type: {geojson['type']}")
print(f"  Features: {len(geojson['features'])}")

if geojson['features']:
    feature = geojson['features'][0]
    props = feature['properties']
    print(f"\n  First feature properties:")
    print(f"    Area: {props.get('area_hectares', 'N/A')} hectares")
    print(f"    Perimeter: {props.get('perimeter_m', 'N/A')} meters")

# %% Save Output
import json
from geosam.boundary_extractor import save_geojson

output_path = config.output_dir / f"field_{LATITUDE}_{LONGITUDE}.geojson"
save_geojson(geojson, str(output_path))

print(f"GeoJSON saved to: {output_path}")

# %% Full Pipeline Example
# The above steps can be simplified using the pipeline:

pipeline = GeoSAMPipeline(config=config, use_mock=True)

result = pipeline.run(
    latitude=LATITUDE,
    longitude=LONGITUDE
)

print("\nPipeline result:")
print(f"  Output: {result['output_path']}")
print(f"  Boundaries: {result['num_boundaries']}")
print(f"  Time: {result['processing_time_seconds']:.2f}s")

# %% Coordinate Conversion Example
# Demonstrate pixel to geo-coordinate conversion

# Center pixel
center_x = image.shape[1] // 2
center_y = image.shape[0] // 2

# Convert to lat/lon
lat, lon = transformer.pixel_to_latlon(center_x, center_y)
print(f"Center pixel ({center_x}, {center_y}) -> ({lat:.6f}, {lon:.6f})")

# Convert back to pixel
px, py = transformer.latlon_to_pixel(lat, lon)
print(f"Lat/lon ({lat:.6f}, {lon:.6f}) -> pixel ({px:.1f}, {py:.1f})")

# %% Summary
print("\n" + "=" * 50)
print("GeoSAM Demo Complete!")
print("=" * 50)
print("""
To use with real data:
1. Get a Google Maps API key from Google Cloud Console
2. Set the GOOGLE_MAPS_API_KEY environment variable
3. Replace MockImageryFetcher with SatelliteImageryFetcher
4. Replace MockSAMSegmenter with SAMSegmenter
5. Or simply use use_mock=False in GeoSAMPipeline
""")
