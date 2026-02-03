#!/usr/bin/env python3
"""
Basic usage example for GeoSAM pipeline.

This script demonstrates how to use the GeoSAM pipeline to detect
agriculture field boundaries from a single lat/lon coordinate.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from geosam import GeoSAMPipeline, Config
from geosam.pipeline import run_pipeline


def example_basic():
    """Basic example using the convenience function."""
    print("Example 1: Basic usage with run_pipeline()")
    print("-" * 50)

    # Replace with your coordinates and API key
    result = run_pipeline(
        latitude=28.6139,  # Example: Near Delhi, India
        longitude=77.2090,
        api_key="YOUR_API_KEY",  # Or set GOOGLE_MAPS_API_KEY env var
        zoom=18,
        use_mock=True  # Set to False when using real API key
    )

    print(f"Output saved to: {result['output_path']}")
    print(f"Number of boundaries detected: {result['num_boundaries']}")
    print(f"Processing time: {result['processing_time_seconds']:.2f} seconds")

    if result['num_boundaries'] > 0:
        for i, feature in enumerate(result['geojson']['features']):
            props = feature['properties']
            print(f"\nField {i + 1}:")
            print(f"  Area: {props.get('area_hectares', 'N/A')} hectares")
            print(f"  Perimeter: {props.get('perimeter_m', 'N/A')} meters")


def example_custom_config():
    """Example with custom configuration."""
    print("\nExample 2: Custom configuration")
    print("-" * 50)

    # Create custom configuration
    config = Config.from_env()

    # Customize imagery settings
    config.imagery.zoom_level = 17  # Wider view
    config.imagery.scale = 2  # Higher resolution

    # Customize boundary extraction
    config.boundary.min_area_sqm = 500  # Minimum field size
    config.boundary.max_area_sqm = 500000  # Maximum field size
    config.boundary.simplify_tolerance = 3.0  # Smoother boundaries

    # Customize SAM settings
    config.sam.model_config = "sam3"  # SAM3 model (uses HF checkpoint by default)

    # Save intermediate files
    config.save_intermediates = True

    # Initialize pipeline with custom config
    pipeline = GeoSAMPipeline(config=config, use_mock=True)

    # Run detection
    result = pipeline.run(
        latitude=28.6139,
        longitude=77.2090
    )

    print(f"Result: {result['num_boundaries']} boundaries detected")


def example_visualization():
    """Example showing how to visualize results."""
    print("\nExample 3: Visualization")
    print("-" * 50)

    config = Config.from_env()
    pipeline = GeoSAMPipeline(config=config, use_mock=True)

    # Run detection
    result = pipeline.run(
        latitude=28.6139,
        longitude=77.2090
    )

    # Get visualization
    visualization = pipeline.visualize(show_mask=True)

    if visualization is not None:
        print(f"Visualization shape: {visualization.shape}")
        print("Intermediate files saved in output directory")

        # You can display with matplotlib:
        # import matplotlib.pyplot as plt
        # plt.imshow(visualization)
        # plt.title("Field Detection Result")
        # plt.show()


def example_batch_processing():
    """Example processing multiple locations."""
    print("\nExample 4: Batch processing")
    print("-" * 50)

    # List of field locations to process
    locations = [
        {"name": "Field A", "lat": 28.6139, "lon": 77.2090},
        {"name": "Field B", "lat": 28.6200, "lon": 77.2150},
        {"name": "Field C", "lat": 28.6050, "lon": 77.2000},
    ]

    config = Config.from_env()
    pipeline = GeoSAMPipeline(config=config, use_mock=True)

    results = []
    for location in locations:
        print(f"Processing {location['name']}...")

        result = pipeline.run(
            latitude=location['lat'],
            longitude=location['lon'],
            output_path=f"output/{location['name'].lower().replace(' ', '_')}.geojson"
        )

        results.append({
            "name": location['name'],
            "boundaries": result['num_boundaries'],
            "output": result['output_path']
        })

    print("\nBatch processing complete:")
    for r in results:
        print(f"  {r['name']}: {r['boundaries']} boundaries -> {r['output']}")


if __name__ == "__main__":
    print("GeoSAM Usage Examples")
    print("=" * 50)

    example_basic()
    example_custom_config()
    example_visualization()
    example_batch_processing()

    print("\n" + "=" * 50)
    print("Examples complete!")
    print("\nTo use with real data:")
    print("1. Get a Google Maps API key")
    print("2. Set GOOGLE_MAPS_API_KEY environment variable")
    print("3. Change use_mock=False in the examples")
