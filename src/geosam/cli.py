"""
Command-line interface for GeoSAM.

Usage:
    geosam detect --lat 40.7128 --lon -74.0060 --api-key YOUR_KEY
    geosam detect --lat 40.7128 --lon -74.0060 --output boundary.geojson
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import click

from .config import Config
from .pipeline import GeoSAMPipeline

# Configure logging
def setup_logging(verbose: bool, debug: bool):
    """Setup logging configuration."""
    if debug:
        level = logging.DEBUG
    elif verbose:
        level = logging.INFO
    else:
        level = logging.WARNING

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )


@click.group()
@click.version_option(version="0.1.0", prog_name="GeoSAM")
def main():
    """
    GeoSAM - Agriculture Field Boundary Detection

    Detect and extract geotagged agriculture field boundaries from
    satellite imagery using SAM (Segment Anything Model).

    Examples:

        # Basic usage with coordinates
        geosam detect --lat 40.7128 --lon -74.0060

        # With custom zoom and output
        geosam detect --lat 40.7128 --lon -74.0060 --zoom 17 -o field.geojson

        # Using mock mode for testing (no API/model required)
        geosam detect --lat 40.7128 --lon -74.0060 --mock
    """
    pass


@main.command()
@click.option(
    "--lat", "--latitude",
    type=float,
    required=True,
    help="Latitude of the field location"
)
@click.option(
    "--lon", "--longitude",
    type=float,
    required=True,
    help="Longitude of the field location"
)
@click.option(
    "--api-key",
    type=str,
    envvar="GOOGLE_MAPS_API_KEY",
    help="Google Maps API key (or set GOOGLE_MAPS_API_KEY env var)"
)
@click.option(
    "-o", "--output",
    type=click.Path(),
    help="Output GeoJSON file path (auto-generated if not specified)"
)
@click.option(
    "--zoom",
    type=int,
    default=18,
    show_default=True,
    help="Zoom level for satellite imagery (15-20)"
)
@click.option(
    "--model",
    type=click.Choice(["tiny", "small", "base", "large"]),
    default="large",
    show_default=True,
    help="SAM model size to use"
)
@click.option(
    "--mock",
    is_flag=True,
    default=False,
    help="Use mock mode for testing (no API/model required)"
)
@click.option(
    "--save-intermediates/--no-save-intermediates",
    default=True,
    show_default=True,
    help="Save intermediate images (satellite, mask, overlay)"
)
@click.option(
    "-v", "--verbose",
    is_flag=True,
    default=False,
    help="Enable verbose output"
)
@click.option(
    "--debug",
    is_flag=True,
    default=False,
    help="Enable debug output"
)
def detect(
    lat: float,
    lon: float,
    api_key: Optional[str],
    output: Optional[str],
    zoom: int,
    model: str,
    mock: bool,
    save_intermediates: bool,
    verbose: bool,
    debug: bool
):
    """
    Detect agriculture field boundaries at the given coordinates.

    This command fetches satellite imagery from Google Maps, runs SAM
    segmentation, and outputs a geotagged GeoJSON file with the field
    boundary polygon(s).

    Examples:

        # Detect field at specific coordinates
        geosam detect --lat 40.7128 --lon -74.0060

        # With higher zoom for smaller fields
        geosam detect --lat 40.7128 --lon -74.0060 --zoom 19

        # Save to specific file
        geosam detect --lat 40.7128 --lon -74.0060 -o my_field.geojson

        # Test mode without API key or model
        geosam detect --lat 40.7128 --lon -74.0060 --mock -v
    """
    setup_logging(verbose, debug)
    logger = logging.getLogger(__name__)

    # Validate inputs
    if not mock and not api_key:
        click.echo(
            "Error: Google Maps API key required. "
            "Provide --api-key or set GOOGLE_MAPS_API_KEY environment variable.",
            err=True
        )
        click.echo("Tip: Use --mock flag for testing without an API key.", err=True)
        sys.exit(1)

    if not -90 <= lat <= 90:
        click.echo(f"Error: Invalid latitude {lat}. Must be between -90 and 90.", err=True)
        sys.exit(1)

    if not -180 <= lon <= 180:
        click.echo(f"Error: Invalid longitude {lon}. Must be between -180 and 180.", err=True)
        sys.exit(1)

    if not 1 <= zoom <= 21:
        click.echo(f"Error: Invalid zoom level {zoom}. Must be between 1 and 21.", err=True)
        sys.exit(1)

    # Configure
    config = Config.from_env()

    if api_key:
        config.imagery.google_api_key = api_key

    config.imagery.zoom_level = zoom
    config.save_intermediates = save_intermediates

    # Map model choice to config
    model_configs = {
        "tiny": "sam2.1_hiera_t",
        "small": "sam2.1_hiera_s",
        "base": "sam2.1_hiera_b+",
        "large": "sam2.1_hiera_l"
    }
    config.sam.model_config = model_configs.get(model, "sam2.1_hiera_l")

    # Run pipeline
    click.echo(f"Detecting field boundaries at ({lat}, {lon})...")

    try:
        pipeline = GeoSAMPipeline(config=config, use_mock=mock)
        result = pipeline.run(
            latitude=lat,
            longitude=lon,
            output_path=output,
            zoom=zoom
        )

        if result["num_boundaries"] > 0:
            click.echo(f"\nSuccess! Detected {result['num_boundaries']} field boundary(ies)")
            click.echo(f"Output saved to: {result['output_path']}")

            # Print summary
            geojson = result["geojson"]
            for i, feature in enumerate(geojson.get("features", [])):
                props = feature.get("properties", {})
                click.echo(f"\n  Field {i + 1}:")
                click.echo(f"    Area: {props.get('area_hectares', 'N/A')} hectares")
                click.echo(f"    Perimeter: {props.get('perimeter_m', 'N/A')} meters")
        else:
            click.echo("\nNo field boundaries detected at this location.")
            click.echo("Try adjusting the zoom level or selecting a different location.")

    except Exception as e:
        logger.exception("Pipeline failed")
        click.echo(f"\nError: {str(e)}", err=True)
        sys.exit(1)


@main.command()
@click.option(
    "--model",
    type=click.Choice(["tiny", "small", "base", "large"]),
    default="large",
    show_default=True,
    help="SAM model size to download"
)
@click.option(
    "--output-dir",
    type=click.Path(),
    default="./models",
    show_default=True,
    help="Directory to save the model"
)
def download_model(model: str, output_dir: str):
    """
    Download SAM model checkpoint.

    Downloads the specified SAM2 model checkpoint for offline use.
    """
    import requests
    from tqdm import tqdm

    model_urls = {
        "tiny": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
        "small": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
        "base": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
        "large": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
    }

    url = model_urls[model]
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    filename = url.split("/")[-1]
    filepath = output_path / filename

    if filepath.exists():
        click.echo(f"Model already exists at {filepath}")
        return

    click.echo(f"Downloading {model} model...")

    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))

    with open(filepath, "wb") as f:
        with tqdm(total=total_size, unit="B", unit_scale=True) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))

    click.echo(f"Model saved to {filepath}")


@main.command()
def info():
    """
    Display GeoSAM configuration and system information.
    """
    import torch

    click.echo("GeoSAM - Agriculture Field Boundary Detection")
    click.echo("=" * 50)

    # System info
    click.echo("\nSystem Information:")
    click.echo(f"  Python: {sys.version.split()[0]}")
    click.echo(f"  PyTorch: {torch.__version__}")
    click.echo(f"  CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        click.echo(f"  CUDA device: {torch.cuda.get_device_name(0)}")
        click.echo(f"  CUDA version: {torch.version.cuda}")

    # Configuration
    config = Config.from_env()

    click.echo("\nConfiguration:")
    click.echo(f"  Google API key: {'Set' if config.imagery.google_api_key else 'Not set'}")
    click.echo(f"  Output directory: {config.output_dir}")
    click.echo(f"  SAM model: {config.sam.model_config}")
    click.echo(f"  Device: {config.sam.device}")

    click.echo("\nImagery Settings:")
    click.echo(f"  Image size: {config.imagery.image_size}")
    click.echo(f"  Zoom level: {config.imagery.zoom_level}")
    click.echo(f"  Scale: {config.imagery.scale}")

    click.echo("\nBoundary Settings:")
    click.echo(f"  Min area: {config.boundary.min_area_sqm} sqm")
    click.echo(f"  Max area: {config.boundary.max_area_sqm} sqm")
    click.echo(f"  Simplify tolerance: {config.boundary.simplify_tolerance}m")


if __name__ == "__main__":
    main()
