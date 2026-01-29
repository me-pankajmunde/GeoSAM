# GeoSAM - Agriculture Field Boundary Detection

A Python pipeline for detecting and extracting geotagged agriculture field boundaries from satellite imagery using Facebook's [Segment Anything Model (SAM2)](https://github.com/facebookresearch/sam2).

## Features

- **Single Coordinate Input**: Just provide a latitude/longitude and get field boundary polygons
- **Google Maps Satellite Imagery**: Automatically fetches high-resolution satellite imagery
- **SAM2 Segmentation**: Uses state-of-the-art segmentation for accurate field detection
- **Geotagged Output**: Exports field boundaries as GeoJSON with accurate geographic coordinates
- **Configurable**: Adjustable zoom levels, model sizes, and boundary processing parameters

## Installation

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended for faster inference)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/me-pankajmunde/GeoSAM.git
cd GeoSAM
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your Google Maps API key
```

5. Download SAM2 model (optional - will auto-download on first use):
```bash
geosam download-model --model large
```

## Usage

### Command Line Interface

Basic usage:
```bash
geosam detect --lat 40.7128 --lon -74.0060 --api-key YOUR_GOOGLE_MAPS_API_KEY
```

With options:
```bash
# Custom zoom level and output file
geosam detect --lat 40.7128 --lon -74.0060 --zoom 17 -o my_field.geojson

# Use smaller model for faster inference
geosam detect --lat 40.7128 --lon -74.0060 --model small

# Test mode (no API key or model required)
geosam detect --lat 40.7128 --lon -74.0060 --mock -v
```

View configuration:
```bash
geosam info
```

### Python API

```python
from geosam import GeoSAMPipeline, Config

# Basic usage
from geosam.pipeline import run_pipeline

result = run_pipeline(
    latitude=40.7128,
    longitude=-74.0060,
    api_key="YOUR_GOOGLE_MAPS_API_KEY",
    zoom=18
)

print(f"Output saved to: {result['output_path']}")
print(f"Detected {result['num_boundaries']} field(s)")
```

Advanced usage with custom configuration:
```python
from geosam import GeoSAMPipeline, Config

# Create custom configuration
config = Config.from_env()
config.imagery.zoom_level = 17
config.boundary.min_area_sqm = 1000  # Minimum 1000 sqm fields
config.sam.model_config = "sam2.1_hiera_l"

# Initialize pipeline
pipeline = GeoSAMPipeline(config=config)

# Run detection
result = pipeline.run(
    latitude=40.7128,
    longitude=-74.0060,
    output_path="my_field_boundary.geojson"
)

# Access results
geojson = result["geojson"]
for feature in geojson["features"]:
    print(f"Field area: {feature['properties']['area_hectares']} ha")
```

## Output Format

The pipeline outputs GeoJSON files with field boundary polygons:

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": {
        "type": "Polygon",
        "coordinates": [[[lon1, lat1], [lon2, lat2], ...]]
      },
      "properties": {
        "field_id": 1,
        "area_hectares": 2.5,
        "area_sqm": 25000,
        "perimeter_m": 650,
        "num_vertices": 24,
        "created_at": "2024-01-15T10:30:00Z"
      }
    }
  ],
  "metadata": {
    "input_coordinates": {"latitude": 40.7128, "longitude": -74.0060},
    "imagery_settings": {"zoom_level": 18, "image_size": [640, 640]},
    "segmentation": {"model": "sam2.1_hiera_l", "confidence_score": 0.95}
  }
}
```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GOOGLE_MAPS_API_KEY` | Google Maps Static API key | Required |
| `SAM_CHECKPOINT` | Path to SAM model checkpoint | `./models/sam2.1_hiera_large.pt` |
| `GEOSAM_OUTPUT_DIR` | Output directory for results | `./output` |
| `GEOSAM_ZOOM_LEVEL` | Default zoom level | `18` |

### Zoom Levels

| Zoom | Approximate Coverage | Best For |
|------|---------------------|----------|
| 15 | ~1 km | Large farms, overview |
| 17 | ~250 m | Medium fields |
| 18 | ~125 m | Standard fields (default) |
| 19 | ~60 m | Small fields |
| 20 | ~30 m | Very small plots |

### SAM Models

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| tiny | 38.9M params | Fastest | Good |
| small | 46M params | Fast | Better |
| base | 80.8M params | Medium | Great |
| large | 224.4M params | Slower | Best |

## Project Structure

```
GeoSAM/
├── src/
│   └── geosam/
│       ├── __init__.py
│       ├── config.py          # Configuration management
│       ├── imagery_fetcher.py # Satellite imagery fetching
│       ├── geo_utils.py       # Geospatial utilities
│       ├── sam_segmenter.py   # SAM model wrapper
│       ├── boundary_extractor.py # Mask to polygon conversion
│       ├── pipeline.py        # Main pipeline orchestrator
│       └── cli.py             # Command-line interface
├── models/                    # SAM model checkpoints
├── output/                    # Output files
├── examples/                  # Example scripts
├── requirements.txt
├── setup.py
└── README.md
```

## How It Works

1. **Fetch Imagery**: Downloads satellite imagery from Google Maps Static API centered on the input coordinates
2. **Segmentation**: Runs SAM2 with the image center as a point prompt to segment the target field
3. **Boundary Extraction**: Extracts polygon contours from the segmentation mask
4. **Geo-referencing**: Converts pixel coordinates to geographic coordinates (WGS84)
5. **Output**: Saves the boundary as a GeoJSON file with metadata

## API Keys

### Google Maps Static API

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project or select existing one
3. Enable "Maps Static API"
4. Create credentials (API key)
5. (Recommended) Restrict the API key to Maps Static API only

## Troubleshooting

### No field detected
- Try adjusting the zoom level (smaller fields need higher zoom)
- Ensure the coordinates are centered on the field
- Check if the satellite imagery clearly shows the field boundaries

### Out of memory
- Use a smaller SAM model (`--model small` or `--model tiny`)
- Reduce image size in configuration
- Use CPU instead of GPU (slower but uses less memory)

### API errors
- Verify your Google Maps API key is valid and has billing enabled
- Check API quotas in Google Cloud Console

## License

This project is licensed under the MIT License. See LICENSE file for details.

SAM2 model weights are subject to Meta's license terms.

## Acknowledgments

- [Facebook Research SAM2](https://github.com/facebookresearch/sam2) - Segment Anything Model
- [Google Maps Platform](https://developers.google.com/maps) - Satellite imagery
