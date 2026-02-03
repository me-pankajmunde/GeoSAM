# GeoSAM AI Agent Instructions

## Project overview
- GeoSAM is a Python pipeline that turns a single lat/lon into field boundary GeoJSON using Google Maps imagery + SAM3 segmentation.
- Core flow: imagery fetch → SAM segmentation → mask-to-polygon → GeoJSON output. See [src/geosam/pipeline.py](src/geosam/pipeline.py) for orchestration.

## Architecture and data flow
- Configuration is centralized in `Config` with nested `ImageryConfig`, `SAMConfig`, and `BoundaryConfig`. Env overrides happen in `Config.from_env()` in [src/geosam/config.py](src/geosam/config.py).
- Imagery fetch + caching lives in `TileImageryFetcher` (Google Maps tile endpoint). Cache keys depend on lat/lon/zoom. See [src/geosam/imagery_fetcher.py](src/geosam/imagery_fetcher.py).
- Segmentation uses SAM3 via `SAMSegmenter`. It downloads from Hugging Face if needed and supports point/box prompts or text prompts. See [src/geosam/sam_segmenter.py](src/geosam/sam_segmenter.py).
- Boundary extraction converts masks to georeferenced polygons, smooths/simplifies, filters by area, then builds GeoJSON. See [src/geosam/boundary_extractor.py](src/geosam/boundary_extractor.py).
- Pixel↔geo conversion uses Web Mercator math in `CoordinateTransformer`. See [src/geosam/geo_utils.py](src/geosam/geo_utils.py).

## Mocks and local testing
- Use mock components to avoid API keys and model downloads: `MockImageryFetcher` and `MockSAMSegmenter`, or pass `use_mock=True` to `GeoSAMPipeline` (see examples in [examples/basic_usage.py](examples/basic_usage.py)).

## Developer workflows
- Install deps: pip install -r requirements.txt (includes SAM3 via git+https://github.com/facebookresearch/sam3.git).
- CLI entrypoint: geosam (registered in [setup.py](setup.py)). Examples and flags are in [src/geosam/cli.py](src/geosam/cli.py).
- Model download (optional): geosam download-model --model large (saves to ./models by default).
- Config via env: GOOGLE_MAPS_API_KEY, SAM_CHECKPOINT, GEOSAM_OUTPUT_DIR, GEOSAM_ZOOM_LEVEL (see [README.md](README.md)).

## Project-specific conventions
- Outputs are GeoJSON FeatureCollections with a top-level metadata block; see `BoundaryExtractor.create_geojson_collection()` and `GeoSAMPipeline._create_metadata()` in [src/geosam/boundary_extractor.py](src/geosam/boundary_extractor.py) and [src/geosam/pipeline.py](src/geosam/pipeline.py).
- Intermediate artifacts (satellite image, mask, overlay) are saved alongside the GeoJSON when `config.save_intermediates` is true.
- Coordinate order in GeoJSON is (lon, lat); conversions are handled in `CoordinateTransformer.polygon_pixels_to_geo()` in [src/geosam/geo_utils.py](src/geosam/geo_utils.py).
