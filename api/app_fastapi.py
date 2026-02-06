import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Ensure local src is importable when running from repo
repo_root = Path(__file__).resolve().parent.parent
src_path = repo_root / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))

from geosam import Config
from geosam.pipeline import GeoSAMPipeline

app = FastAPI(title="GeoSAM Boundary API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class BoundaryRequest(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    zoom: Optional[int] = Field(None, ge=1, le=22)
    text_prompt: Optional[str] = None
    min_area_sqm: Optional[float] = Field(None, ge=0)
    max_area_sqm: Optional[float] = Field(None, ge=0)
    simplify_tolerance: Optional[float] = Field(None, ge=0)
    buffer_distance: Optional[float] = Field(None, ge=0)
    min_vertices: Optional[int] = Field(None, ge=3)
    pred_iou_thresh: Optional[float] = Field(None, ge=0, le=1)
    stability_score_thresh: Optional[float] = Field(None, ge=0, le=1)


class BoundaryResponse(BaseModel):
    filename: Optional[str]
    num_boundaries: int
    processing_time_seconds: float
    geojson: Optional[Dict[str, Any]]


static_dir = repo_root / "api" / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_file = static_dir / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.post("/boundary", response_model=BoundaryResponse)
def detect_boundary(payload: BoundaryRequest) -> BoundaryResponse:
    config = Config.from_env()
    if payload.zoom is not None:
        config.imagery.zoom_level = int(payload.zoom)

    if payload.text_prompt is not None and payload.text_prompt.strip():
        config.sam.text_prompt = payload.text_prompt.strip()

    if payload.pred_iou_thresh is not None:
        config.sam.pred_iou_thresh = float(payload.pred_iou_thresh)

    if payload.stability_score_thresh is not None:
        config.sam.stability_score_thresh = float(payload.stability_score_thresh)

    if payload.min_area_sqm is not None:
        config.boundary.min_area_sqm = float(payload.min_area_sqm)

    if payload.max_area_sqm is not None:
        config.boundary.max_area_sqm = float(payload.max_area_sqm)

    if payload.simplify_tolerance is not None:
        config.boundary.simplify_tolerance = float(payload.simplify_tolerance)

    if payload.buffer_distance is not None:
        config.boundary.buffer_distance = float(payload.buffer_distance)

    if payload.min_vertices is not None:
        config.boundary.min_vertices = int(payload.min_vertices)

    if config.boundary.max_area_sqm < config.boundary.min_area_sqm:
        raise HTTPException(status_code=400, detail="max_area_sqm must be >= min_area_sqm")

    pipeline = GeoSAMPipeline(config=config, use_mock=False)
    result = pipeline.run(
        latitude=payload.latitude,
        longitude=payload.longitude,
        zoom=payload.zoom
    )

    output_path = result.get("output_path")
    filename = Path(output_path).name if output_path else None

    geojson: Optional[Dict[str, Any]] = result.get("geojson")
    if geojson is None and output_path:
        try:
            geojson = json.loads(Path(output_path).read_text(encoding="utf-8"))
        except OSError:
            geojson = None

    return BoundaryResponse(
        filename=filename,
        num_boundaries=int(result.get("num_boundaries", 0)),
        processing_time_seconds=float(result.get("processing_time_seconds", 0.0)),
        geojson=geojson,
    )


@app.get("/download/{filename}")
def download_geojson(filename: str) -> FileResponse:
    config = Config.from_env()
    output_dir = config.output_dir.resolve()
    file_path = (output_dir / filename).resolve()

    if output_dir not in file_path.parents:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    return FileResponse(
        path=str(file_path),
        media_type="application/geo+json",
        filename=file_path.name,
    )
