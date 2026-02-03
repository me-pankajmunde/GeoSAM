"""
GeoSAM - Agriculture Field Boundary Detection using SAM and Satellite Imagery

This package provides a complete pipeline for detecting and extracting
geotagged agriculture field boundaries from satellite imagery using
Facebook's Segment Anything Model (SAM3).
"""

__version__ = "0.1.0"

from .config import Config
from .pipeline import GeoSAMPipeline

__all__ = ["Config", "GeoSAMPipeline", "__version__"]
